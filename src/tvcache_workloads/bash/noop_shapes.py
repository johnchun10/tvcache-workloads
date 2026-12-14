"""Command shapes that contraction has seen leave a sandbox's state unchanged,
so rollouts can skip the snapshot after them.

A rollout snapshots its sandbox after a stateful command once enough
un-checkpointed runtime has built up (tvclient's SnapshotPolicy). Most
commands an agent types only read (`ls -la`, `cat file`, `grep x f`): in the
main20 recording 68% of executed commands left the state unchanged, and 81% of
snapshots stored a state the task already had a snapshot of. Snapshots are
the dearest thing a rollout does (podman commits run one at a time, so each
waits for the others), so a snapshot after a read-only command is wasted.

Contraction already rebuilds sandboxes on its own node by replaying cached
paths. With `contraction serve --learn-noops FILE`, it also probes the state
before and after each replayed command (ShapeObserver) and counts, per
command shape, how often the command changed it. The book is saved to FILE
after each job. Rollouts read FILE (TVCACHE_NOOP_SHAPES, NoopSnapshotFilter)
and skip the snapshot the policy asks for after a command whose shape was
seen unchanged at least MIN_UNCHANGED times and never changed.

Skipping a snapshot never changes a cached value: the cache key, the cached
outputs and what gets replayed are untouched. A shape that turns out to change
state somewhere only means a later restore starts from a shallower snapshot
and replays a little more. The replayed cost stays counted, so the next
stateful command that isn't skipped snapshots instead.

A shape is the command's program names, flags and shell operators, with plain
arguments dropped: `cat /app/a.py` and `cat /app/b.py` share the shape `cat`,
while `cat > f` (a redirect) and `sed -i ...` (a flag) get shapes of their own.
"""

import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

MIN_UNCHANGED = 2  # Observations before a shape counts as read-only
OBSERVE_UNTIL = 20  # Keep probing a shape until it has this many observations
OPERATORS = {"|", "||", "&", "&&", ";", "!", "(", ")", "{", "}"}
REDIRECT = re.compile(r"^\d*(>>?|<<?<?|>&|<&|&>>?)")
METACHARACTERS = set("<>|;&`$(){}")
# Programs whose first plain argument is a subcommand that decides what they do.
SUBCOMMANDS = {"git", "pip", "pip3", "npm", "yarn", "pnpm", "apt", "apt-get", "dpkg", "cargo", "go",
               "docker", "podman", "systemctl", "service", "conda", "poetry", "uv", "make", "gem",
               "bundle", "rustup", "kubectl", "openssl", "sqlite3", "mysql", "psql", "redis-cli"}


def shape(command: str) -> Optional[str]:
    """The command's shape, or None for a command that can't be split.

    Keeps each program name (the first word, and the first word after each
    operator), the subcommand of programs like git, every flag, every
    operator and redirect, and marks any other word holding a shell
    metacharacter; drops plain arguments (a redirect's target included).
    """
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        return None
    if not words:
        return None
    parts: List[str] = []
    expect_program = True
    expect_subcommand = False
    for word in words:
        if word in OPERATORS or set(word) <= set("|&;()!{}"):
            parts.append(word)
            expect_program, expect_subcommand = True, False
        elif set(word) <= set("<>&") or REDIRECT.match(word):
            parts.append(word)
        elif expect_program:
            parts.append(word)
            expect_program = False
            expect_subcommand = os.path.basename(word) in SUBCOMMANDS
        elif word.startswith("-"):
            parts.append(word)
        elif expect_subcommand:
            parts.append(word)
            expect_subcommand = False
        elif any(char in METACHARACTERS for char in word):
            parts.append("<meta>")
    return " ".join(parts)


def command_of(serialized: str) -> Optional[str]:
    """The bash command in a serialized BashToolCall, or None for any other call."""
    try:
        data = json.loads(serialized)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("tool") != "bash":
        return None
    command = data.get("command")
    return command if isinstance(command, str) else None


class ShapeBook:
    """Per shape: how many observed runs left the state unchanged and how many changed it."""

    def __init__(self, counts: Optional[Dict[str, List[int]]] = None):
        self.counts: Dict[str, List[int]] = {key: list(value) for key, value in (counts or {}).items()}

    def record(self, shape_: str, unchanged: bool) -> None:
        entry = self.counts.setdefault(shape_, [0, 0])
        entry[0 if unchanged else 1] += 1

    def wants(self, shape_: str) -> bool:
        unchanged, changed = self.counts.get(shape_, (0, 0))
        return changed == 0 and unchanged + changed < OBSERVE_UNTIL

    def read_only(self, shape_: str) -> bool:
        unchanged, changed = self.counts.get(shape_, (0, 0))
        return changed == 0 and unchanged >= MIN_UNCHANGED

    def to_json(self) -> dict:
        return {
            "min_unchanged": MIN_UNCHANGED,
            "counts": self.counts,
            "read_only": sorted(key for key in self.counts if self.read_only(key)),
        }

    def save(self, path: Path) -> None:
        """Writes the book atomically, so a reader never sees half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.to_json(), indent=1, sort_keys=True))
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path) -> "ShapeBook":
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return cls()
        return cls(data.get("counts") or {})


def make_observer(book: ShapeBook):
    """A tvclient ReplayObserver that records into book. Needs a tvclient with
    ReplayObserver; the probe is the same one contraction's equals() uses."""
    from tvclient import ReplayObserver

    from tvcache_workloads.bash.state import strict_hashes

    class ShapeObserver(ReplayObserver):
        def __init__(self):
            self.probes = 0
            self.recorded = 0

        def wants(self, call: str) -> bool:
            command = command_of(call)
            shape_ = shape(command) if command is not None else None
            return shape_ is not None and book.wants(shape_)

        async def state_key(self, sandbox) -> Optional[Any]:
            self.probes += 1
            hashes = strict_hashes(await sandbox.state_digest(manifest=False))
            return None if hashes is None else json.dumps(hashes, sort_keys=True)

        def record(self, call: str, unchanged: bool) -> None:
            command = command_of(call)
            shape_ = shape(command) if command is not None else None
            if shape_ is not None:
                self.recorded += 1
                book.record(shape_, unchanged)

    return ShapeObserver()


class NoopSnapshotFilter:
    """tvclient's snapshot_filter for rollouts: False (skip the snapshot) after
    a command whose shape the book file lists as read-only. Rereads the file
    when it changes, at most every `recheck` seconds; a missing or unreadable
    file skips nothing."""

    def __init__(self, path: Path, recheck: float = 10.0, clock=time.monotonic):
        self.path = Path(path)
        self.recheck = recheck
        self.clock = clock
        self._checked = -float("inf")
        self._mtime: Optional[float] = None
        self._read_only: frozenset = frozenset()

    def _refresh(self) -> None:
        now = self.clock()
        if now - self._checked < self.recheck:
            return
        self._checked = now
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime == self._mtime:
            return
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        self._mtime = mtime
        self._read_only = frozenset(data.get("read_only") or ())

    def read_only_shapes(self) -> frozenset:
        self._refresh()
        return self._read_only

    def __call__(self, tool_call) -> bool:
        command = getattr(tool_call, "command", None)
        if not isinstance(command, str):
            return True
        shape_ = shape(command)
        return shape_ is None or shape_ not in self.read_only_shapes()


_filters: Dict[str, NoopSnapshotFilter] = {}


def snapshot_filter(path: str) -> NoopSnapshotFilter:
    """One filter per file per process, shared by its rollouts."""
    if path not in _filters:
        _filters[path] = NoopSnapshotFilter(Path(path))
    return _filters[path]
