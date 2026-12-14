"""TerminalBenchSandbox: tvclient's Sandbox over container-manager-public.

Snapshot handling
-----------------
tvclient stores only *cold, immutable, reusable* snapshot handles in the cache
and restores them with env_class(task, env_id=handle).start(). Two ways to
provide that, chosen with SandboxConfig.snapshot_mode:

"cold" (default; needs the manager's /snapshot, /restore, /delete_snapshot,
added on main of our container-manager-public fork):

  fork()            /snapshot(live) -> committed images, nothing running;
                    handle "tb-snap:<snapshot id>"
  start() on handle /restore(snapshot) -> a new, independent live terminal
  stop() on handle  /delete_snapshot

"parked" (works with the stock manager, which only has /fork):

  fork()            /fork(live) -> a running child that is *parked*: nothing
                    ever executes in it. Handle "tb-parked:<child id>"
  start() on handle /fork(parked) -> a new, independent live child
  stop() on handle  /stop

The handle prefix, not the current mode, decides how a handle is restored or
deleted, so a cache holding either kind is handled correctly. execute()
refuses handles, and start() refuses to "restore" a plain live id.

equals() and state_digest() compare two live sandboxes by hashing their state
inside the container (state.py); graph contraction and tvverify use them.

Both modes preserve the same state (see bash/docs/snapshot-design.md): each
container's filesystem plus, with the manager's ENABLE_CACHING=1, cwd and
*exported* variables. Processes, unexported variables, functions, aliases,
and shell options are lost. "parked" additionally costs a running container
per snapshot and a commit on every restore.
"""

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Callable, ClassVar, Optional

from tvclient import Sandbox, TestToolCall, ToolCall

from tvcache_workloads.bash.manager_client import (
    ManagerClient,
    ManagerError,
    ManagerTimeouts,
    ManagerUnavailable,
)
from tvcache_workloads.bash.observation import Markers, ObservationError, extract_output
from tvcache_workloads.bash.state import (
    ProbeError,
    WatchPolicy,
    digest_dict,
    parse_probe,
    probe_command,
    strict_hashes,
)
from tvcache_workloads.bash.tool_call import BashToolCall

COLD_PREFIX = "tb-snap:"
PARKED_PREFIX = "tb-parked:"
SNAPSHOT_MODES = ("cold", "parked")
# Separates a Terminal-Bench task name from an optional cache namespace, e.g.
# "hello-world::exp1" runs task hello-world under its own cache tree.
NAMESPACE_SEPARATOR = "::"
DEFAULT_MANAGER_URL = "http://127.0.0.1:9901"


def shell_line(command: str) -> str:
    """The one line typed into the terminal to run `command`.

    The manager types `<line>; tmux wait -S done` and waits for that signal,
    after joining a multi-line command with `&&`. Typed as it is, a command
    can keep the signal from ever running, and the call then waits out its
    whole timeout: a syntax error (the shell runs none of the line), an
    unclosed quote or here-document, a trailing comment or backslash. So the
    command travels as base64 and is run by `eval` in the terminal's own
    shell, where the working directory and variables it sets persist as
    before. Whatever the command is, the typed line is well formed: a syntax
    error is printed like any other output and the signal still follows.
    Standard input is /dev/null, so a command that reads it (`cat`, `read`, a
    bare `python`) sees end of file instead of waiting for a keyboard. A
    multi-line command now runs as written, line by line, here-documents
    included, where the manager's `&&` joining used to break it.

    A program that opens the terminal itself (a password prompt) can still
    wait; the command timeout remains the backstop."""
    payload = base64.b64encode(command.encode()).decode()
    return f"eval \"$(printf %s '{payload}' | base64 -d)\" < /dev/null"


class SnapshotContractError(Exception):
    """A live id was used where a snapshot handle is required, or vice versa."""


@dataclass(frozen=True)
class SandboxConfig:
    manager_url: str = DEFAULT_MANAGER_URL
    command_timeout_sec: float = 120.0
    snapshot_mode: str = "cold"
    timeouts: ManagerTimeouts = ManagerTimeouts()
    # Receives {"op", "seconds", ...} for start/restore/snapshot/stop/execute/
    # test, so runners can report snapshot and restore costs.
    on_event: Optional[Callable[[dict], None]] = None
    transport: object = field(default=None, repr=False)  # httpx transport for tests
    # Contraction sets the next two; the defaults keep training's sandboxes as
    # they always were.
    # nice: 1-19 asks the manager to run this sandbox's processes at that
    # niceness, so they yield the CPU to rollouts' sandboxes (0: unchanged).
    nice: int = 0
    # stop_retry_seconds: when /stop does not answer in time, wait this long and
    # ask again until the manager confirms, so stop() returns only once the
    # sandbox is gone; give up after stop_give_up_seconds. None: one attempt.
    stop_retry_seconds: Optional[float] = None
    stop_give_up_seconds: float = 3600.0

    def __post_init__(self):
        if self.snapshot_mode not in SNAPSHOT_MODES:
            raise ValueError(f"snapshot_mode must be one of {SNAPSHOT_MODES}, got {self.snapshot_mode!r}")
        if not 0 <= self.nice <= 19:
            raise ValueError(f"nice must be from 0 to 19, got {self.nice!r}")
        if self.stop_retry_seconds is not None and self.stop_retry_seconds < 0:
            raise ValueError(f"stop_retry_seconds must be at least 0, got {self.stop_retry_seconds!r}")


def tb_task_name(task_name: str) -> str:
    """The Terminal-Bench task for a (possibly namespaced) cache task id."""
    return task_name.split(NAMESPACE_SEPARATOR, 1)[0]


def is_parked_handle(env_id: Optional[str]) -> bool:
    return env_id is not None and env_id.startswith(PARKED_PREFIX)


def is_cold_handle(env_id: Optional[str]) -> bool:
    return env_id is not None and env_id.startswith(COLD_PREFIX)


def is_snapshot_handle(env_id: Optional[str]) -> bool:
    return is_cold_handle(env_id) or is_parked_handle(env_id)


class TerminalBenchSandbox(Sandbox):
    """One Terminal-Bench environment managed by container-manager-public.

    tvclient constructs sandboxes as env_class(task_name=..., env_id=...), so
    configuration is a class attribute; bind it with with_config().
    """

    config: ClassVar[SandboxConfig] = SandboxConfig()

    @classmethod
    def with_config(cls, config: SandboxConfig) -> type:
        return type(cls.__name__, (cls,), {"config": config})

    def _client(self) -> ManagerClient:
        return ManagerClient(
            self.config.manager_url, self.config.timeouts, self.config.transport
        )

    def _emit(self, op: str, started: float, **details: object) -> None:
        if self.config.on_event is not None:
            self.config.on_event(
                {"op": op, "seconds": time.perf_counter() - started, **details}
            )

    def _require_live(self, action: str) -> str:
        if self.env_id is None:
            raise SnapshotContractError(f"cannot {action}: sandbox not started")
        if is_snapshot_handle(self.env_id):
            raise SnapshotContractError(
                f"cannot {action} in snapshot {self.env_id}; restore it with start()"
            )
        return self.env_id

    async def start(self) -> None:
        started = time.perf_counter()
        client = self._client()
        handle = self.env_id
        if handle is None:
            self.env_id = await client.start(tb_task_name(self.task_name), nice=self.config.nice)
            self._emit("start", started, env_id=self.env_id)
        elif is_cold_handle(handle):
            self.env_id = await client.restore(handle[len(COLD_PREFIX) :], nice=self.config.nice)
            self._emit("restore", started, handle=handle, env_id=self.env_id, mode="cold")
        elif is_parked_handle(handle):
            self.env_id = await client.fork(handle[len(PARKED_PREFIX) :])
            self._emit("restore", started, handle=handle, env_id=self.env_id, mode="parked")
        else:
            raise SnapshotContractError(
                f"start() with env_id={handle!r}: only snapshot handles ({COLD_PREFIX}... "
                f"or {PARKED_PREFIX}...) can be restored; a live id is already running"
            )

    async def fork(self) -> "TerminalBenchSandbox":
        live_id = self._require_live("fork")
        started = time.perf_counter()
        if self.config.snapshot_mode == "cold":
            try:
                handle_id = COLD_PREFIX + await self._client().snapshot(live_id)
            except ManagerError as error:
                if error.status == 404 and "Terminal not found" not in error.body:
                    raise ManagerError(
                        error.endpoint, error.status,
                        "manager has no /snapshot endpoint; run main of our container-manager-public "
                        "fork or use snapshot_mode='parked'",
                    ) from error
                raise
        else:
            handle_id = PARKED_PREFIX + await self._client().fork(live_id)
        handle = type(self)(task_name=self.task_name, env_id=handle_id)
        self._emit("snapshot", started, parent=live_id, handle=handle_id, mode=self.config.snapshot_mode)
        return handle

    async def execute(self, tool_call: ToolCall) -> str:
        live_id = self._require_live("execute")
        if isinstance(tool_call, TestToolCall):
            return await self._run_test(live_id)
        if not isinstance(tool_call, BashToolCall):
            raise TypeError(f"TerminalBenchSandbox cannot execute {type(tool_call).__name__}")

        started = time.perf_counter()
        client = self._client()
        markers = Markers.new()
        timeout = self.config.command_timeout_sec
        # A CommandTimeout or transport error propagates: the shell may still
        # be running the command, so tvclient must discard this sandbox.
        await client.execute(live_id, markers.begin_command, timeout)
        await client.execute(live_id, shell_line(tool_call.command), timeout)
        await client.execute(live_id, markers.end_command, timeout)
        pane_log = await client.get_pane_logs(live_id)
        self._emit("execute", started, env_id=live_id)
        try:
            return extract_output(pane_log, markers)
        except ObservationError as error:
            # The command ran, so the shell is usable, but this output must
            # never be cached ("Failed to execute" results are not inserted).
            return f"Failed to execute: could not extract command output ({error})"

    async def _run_test(self, live_id: str) -> str:
        started = time.perf_counter()
        try:
            passed = await self._client().test(live_id)
        except ManagerError as error:
            # The manager reports a broken test run (as opposed to a failing
            # one) with an error status. Not the agent's result; don't cache it.
            return f"Failed to execute tests: {error}"
        self._emit("test", started, env_id=live_id, passed=passed)
        return json.dumps({"passed": passed}, sort_keys=True)

    def watch_policy(self) -> WatchPolicy:
        """Which state counts for this task (see state.py)."""
        return WatchPolicy.for_task(tb_task_name(self.task_name))

    async def state_digest(self, manifest: bool = True) -> Optional[dict]:
        """Hashes this live sandbox's state with one read-only probe command.
        manifest=False skips the per-entry listing, which only explains diffs."""
        policy = self.watch_policy()
        output = await self.execute(BashToolCall(probe_command(policy, manifest=manifest)))
        if output.startswith("Failed to execute"):
            raise ProbeError(output)
        hashes, manifests = parse_probe(output, required=policy.strict)
        return digest_dict(hashes, manifests, policy, root_image_id=tb_task_name(self.task_name))

    async def equals(self, other: "Sandbox") -> bool:
        """Whether this live sandbox and `other` (also live) hold the same
        state. Graph contraction merges two cached commands when this is true."""
        mine = strict_hashes(await self.state_digest(manifest=False))
        theirs = strict_hashes(await other.state_digest(manifest=False))
        return mine is not None and mine == theirs

    async def stop(self) -> None:
        if self.env_id is None:
            return
        started = time.perf_counter()
        client = self._client()
        attempts = 1
        if is_cold_handle(self.env_id):
            await client.delete_snapshot(self.env_id[len(COLD_PREFIX) :])
        elif is_parked_handle(self.env_id):
            attempts = await self._stop_terminal(client, self.env_id[len(PARKED_PREFIX) :])
        else:
            attempts = await self._stop_terminal(client, self.env_id)
        self._emit("stop", started, env_id=self.env_id, attempts=attempts)

    async def _stop_terminal(self, client: ManagerClient, terminal_id: str) -> int:
        """Stops a running terminal and returns how many /stop requests it took.

        With stop_retry_seconds set, a /stop that times out is asked again
        until the manager answers. The manager finishes a stop even after the
        client gave up, so after a timeout its 500 for an unknown id means an
        earlier request already stopped the terminal.
        """
        retry = self.config.stop_retry_seconds
        deadline = time.monotonic() + self.config.stop_give_up_seconds
        attempts, timed_out = 0, False
        while True:
            attempts += 1
            try:
                await client.stop(terminal_id)
                return attempts
            except ManagerUnavailable:
                if retry is None or time.monotonic() + retry >= deadline:
                    raise
                timed_out = True
                await asyncio.sleep(retry)
            except ManagerError as error:
                if timed_out and error.status == 500:
                    return attempts
                raise
