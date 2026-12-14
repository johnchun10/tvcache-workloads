"""Replays a recorded TVCache run against a fresh cache, with or without
graph contraction, so cache configurations are compared on the same calls.

Rollouts make different calls from run to run, so two training runs differ in
how many lookups they make, not only in how well their caches do. A replay
takes the lookups one recorded run made and sends them, in their recorded
order, through tvclient's real executor and Contractor against a real
tvcache-rust server. Only the sandbox is replaced: RecordedSandbox answers
each command with the output and state the recording saw, so a replay needs
no containers, GPU or model and takes minutes.

    # record (Perlmutter): a TVCache run with a state digest after every command
    bash submit_hetjob.sh main20-easy-med --record
    # replay it as recorded, then with contraction
    python -m tvcache_workloads.bash.replay run $RUN --out $RUN/replay/exact --exact
    python -m tvcache_workloads.bash.replay run $RUN --out $RUN/replay/minilm-0.9 --embedder minilm --threshold 0.9
    python -m tvcache_workloads.bash.replay compare $RUN/replay/*

How the sandbox is rebuilt from the trace (trace/v1, written by tvverify's
TraceRecorder): every `executed` event says which call ran in which state and
what it returned. A state is named by the strict hashes of the digest taken
after the call (CACHE_STATE policy and the run's state.json), so two paths
that reach the same state share a name, as sandbox.equals() would find.
Contraction's comparisons then come out as they would have on the recorded
containers. A recording without digests names each state by its path: a
replay then reproduces the run but nothing ever compares equal.

What a replay assumes: the same call in the same state returns the same
output and reaches the same state (contraction assumes this too); a call
the recording never ran in a state raises, as a command that timed out in the
recording did (`missing` in the summary). Time
is virtual: a command takes its recorded runtime, so snapshot decisions
(TVCACHE_SNAPSHOT_THRESHOLD) and the time-saved numbers follow the
recording. Contraction runs after each recorded step, to the bottom of each
task's graph (no idle-time limit), on the tasks that step trained.

Each replay directory looks like a run directory (trace/, control.jsonl,
contraction/events.jsonl, dumps/), so stats.py reads it, and replay.json adds
what only a replay knows: how often a hit returned a different output than
the recording got for that exact call (wrong_hits).
"""

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import heapq
import itertools
import json
import os
import socket
import subprocess
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Dict, List, Optional, Tuple

from tvclient import InsertResult, Sandbox, TestToolCall, ToolCall, TVCacheClient, TvcacheToolExecutor

from tvcache_workloads.bash.state import strict_hashes
from tvcache_workloads.bash.tool_call import BashToolCall

ROOT = "root"
TEST_KEY = TestToolCall().serialize()
MISSING = "replay: the recording never ran this command in this state"


class MissingTransition(RuntimeError):
    """The recording never ran this command in this state. Mostly a command
    that raised in the recording (a timeout: no `executed` event), which then
    raises here too, as it did there."""


def state_name(digest: Optional[dict]) -> Optional[str]:
    hashes = strict_hashes(digest)
    if hashes is None:
        return None
    return "d:" + hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:24]


def path_name(path) -> str:
    return "p:" + hashlib.sha256(json.dumps(list(path)).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Transition:
    value_sha: Optional[str]
    state: str
    runtime_s: float


@dataclass
class Recording:
    """What one recorded run did, indexed for replay."""

    run: Path
    lookups: List[dict]  # lookup events, in time order
    steps: List[dict]  # {"step", "epoch", "begin", "end", "tasks"} in order
    control: List[dict]
    transitions: Dict[Tuple[str, str, str], Transition] = field(default_factory=dict)  # (task, state, key)
    path_transitions: Dict[Tuple[str, tuple], Transition] = field(default_factory=dict)  # (task, exact path)
    path_values: Dict[Tuple[str, tuple], Optional[str]] = field(default_factory=dict)  # recorded value per exact path
    comparable: Dict[str, bool] = field(default_factory=dict)  # task -> contraction may compare it
    digests: int = 0
    executed: int = 0
    conflicts: int = 0  # same call, same state, different output or state

    def value(self, sha: Optional[str]) -> Optional[str]:
        if sha is None:
            return None
        blob = self.run / "trace" / "blobs" / sha[:2] / sha
        return blob.read_text() if blob.exists() else None

    def transition(self, task: str, state: str, key: str, path: tuple = ()) -> Optional[Transition]:
        """What `key` did in `state`; failing that, what it did at the end of
        this exact call path (the same calls can reach slightly different
        states from run to run, and the recording saw only one of them)."""
        return self.transitions.get((task, state, key)) or self.path_transitions.get((task, path + (key,)))


def read_jsonl(paths) -> List[dict]:
    events = []
    for path in paths:
        with open(path) as handle:
            events.extend(json.loads(line) for line in handle if line.strip())
    return events


def load_recording(run: Path) -> Recording:
    run = Path(run)
    trace = read_jsonl(sorted((run / "trace").glob("trace-*.jsonl")))
    if not trace:
        raise SystemExit(f"{run}/trace has no trace-*.jsonl: record with tracing on (VERIFY=1, or run.sh --record)")
    control = read_jsonl([run / "control.jsonl"]) if (run / "control.jsonl").exists() else []
    recording = Recording(run, [], steps_of(control), control)
    state_file = run / "state.json"
    if state_file.exists():
        for task, learned in json.loads(state_file.read_text()).get("tasks", {}).items():
            recording.comparable[task] = learned.get("comparable", True)

    lookup_of: Dict[tuple, dict] = {}
    path_state: Dict[Tuple[str, tuple], str] = {}  # first state seen at the end of a path
    rollout_state: Dict[Tuple[str, str, tuple], str] = {}  # the state a rollout itself reached there
    for event in sorted(trace, key=lambda e: e["t"]):
        key = (event["task"], event["rollout"], event["idx"])
        if event["type"] == "lookup":
            lookup_of[key] = event
            recording.lookups.append(event)
        elif event["type"] == "return":
            if key in lookup_of:
                lookup_of[key]["returned"] = event["t"]
        elif event["type"] == "executed":
            lookup = lookup_of.get(key)
            if lookup is None:
                continue
            task, depth = event["task"], event["depth"]
            path = tuple(lookup["path"][:depth])
            # The rollout's own state before this call; if it resumed from
            # another rollout's snapshot, the first state seen on that path.
            parent = rollout_state.get((task, event["rollout"], path[:-1])) or path_state.get(
                (task, path[:-1]), ROOT if depth == 1 else path_name(path[:-1]))
            recording.executed += 1
            if event["key"] == TEST_KEY:
                state = parent  # the tests change nothing a later call sees
            else:
                state = state_name(event.get("digest"))
                recording.digests += state is not None
                state = state or path_name(path)
            path_state.setdefault((task, path), state)
            rollout_state[(task, event["rollout"], path)] = state
            if not event.get("failed"):
                recording.path_values.setdefault((task, path), event["value_sha"])
            transition = Transition(event["value_sha"], state, event["runtime_s"])
            recording.path_transitions.setdefault((task, path), transition)
            known = recording.transitions.setdefault((task, parent, event["key"]), transition)
            recording.conflicts += (known.value_sha, known.state) != (transition.value_sha, transition.state)
    return recording


def steps_of(control: List[dict]) -> List[dict]:
    """The recorded training steps, from the sidecar's begin and end events."""
    steps, open_steps = [], {}
    for event in sorted(control, key=lambda e: e["t"]):
        if event["event"] == "begin":
            open_steps[(event["epoch"], event["step"])] = {
                "step": event["step"], "epoch": event["epoch"], "begin": event["t"], "end": None,
                "tasks": event.get("tasks", []),
            }
            steps.append(open_steps[(event["epoch"], event["step"])])
        elif event["event"] == "end" and (event["epoch"], event["step"]) in open_steps:
            open_steps.pop((event["epoch"], event["step"]))["end"] = event["t"]
    return steps


class VirtualClock:
    """Stands in for the `time` module inside tvclient.executor: perf_counter()
    advances only when a recorded command "runs", by its recorded runtime."""

    def __init__(self):
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def time(self) -> float:
        return time.time()

    def advance(self, seconds: float) -> None:
        self.now += max(seconds, 0.0)


class RecordedSandbox(Sandbox):
    """A sandbox whose commands return what the recording saw them return.

    Its state is a name (see the module docstring); a snapshot keeps the name.
    Configure the class with `configured(recording, clock)`."""

    recording: ClassVar[Recording]
    clock: ClassVar[VirtualClock]
    live: ClassVar[Dict[str, str]]
    snapshots: ClassVar[Dict[str, str]]
    paths: ClassVar[Dict[str, tuple]]  # env id -> the stateful calls that led to it
    counts: ClassVar[Dict[str, int]]

    @classmethod
    def configured(cls, recording: Recording, clock: VirtualClock) -> type:
        return type(cls.__name__, (cls,), {
            "recording": recording, "clock": clock, "live": {}, "snapshots": {}, "paths": {},
            "counts": defaultdict(int),
        })

    def _state(self) -> str:
        return type(self).live[self.env_id]

    async def start(self) -> None:
        if self.env_id is None:
            state, path = ROOT, ()
        else:
            state, path = type(self).snapshots[self.env_id], type(self).paths[self.env_id]
        self.env_id = f"rec-live:{uuid.uuid4().hex}"
        type(self).live[self.env_id] = state
        type(self).paths[self.env_id] = path
        self.counts["starts"] += 1

    async def fork(self) -> "RecordedSandbox":
        handle = f"rec-snap:{uuid.uuid4().hex}"
        type(self).snapshots[handle] = self._state()
        type(self).paths[handle] = type(self).paths[self.env_id]
        self.counts["snapshots"] += 1
        return type(self)(task_name=self.task_name, env_id=handle)

    async def execute(self, tool_call: ToolCall) -> str:
        key = tool_call.serialize()
        path = type(self).paths[self.env_id]
        transition = self.recording.transition(self.task_name, self._state(), key, path)
        self.counts["executed"] += 1
        if tool_call.will_mutate_state():
            type(self).paths[self.env_id] = path + (key,)
        if transition is None:
            self.counts["missing"] += 1
            # Unknown from here on: equal to nothing (the executor drops it anyway).
            type(self).live[self.env_id] = f"unknown:{uuid.uuid4().hex}"
            raise MissingTransition(MISSING)
        self.clock.advance(transition.runtime_s)
        type(self).live[self.env_id] = transition.state
        value = self.recording.value(transition.value_sha)
        return value if value is not None else f"<recorded value {transition.value_sha}>"

    async def stop(self) -> None:
        if self.env_id is not None:
            type(self).live.pop(self.env_id, None)
            type(self).snapshots.pop(self.env_id, None)
            type(self).paths.pop(self.env_id, None)
            self.env_id = None

    async def equals(self, other: "RecordedSandbox") -> bool:
        mine, theirs = self._state(), other._state()
        return mine == theirs and not mine.startswith("unknown:")

    async def state_digest(self) -> Optional[dict]:
        return None


class CachedEmbedder:
    """Embeds each distinct command once."""

    def __init__(self, embedder):
        self.embedder, self.vectors = embedder, {}

    def encode(self, text: str):
        if text not in self.vectors:
            self.vectors[text] = self.embedder.encode(text)
        return self.vectors[text]


@dataclass
class Config:
    embedder: str = ""  # "" = no contraction
    threshold: float = 0.9
    budget: int = 32
    snapshot_threshold: Optional[float] = 1.0  # None = tvclient's adaptive policy

    @property
    def contraction(self) -> bool:
        return bool(self.embedder)

    def label(self) -> str:
        return f"{self.embedder}-t{self.threshold}" if self.contraction else "exact"


def calls_of(path: List[str]) -> List[ToolCall]:
    return [BashToolCall.from_dict(json.loads(key)) for key in path]


async def replay(recording: Recording, out: Path, port: int, config: Config, host: str = "127.0.0.1",
                 embedder=None, log=print) -> dict:
    """Replays the recording into `out` against the server at host:port (one
    fresh server per replay: task ids are the recorded ones)."""
    import tvclient.executor
    from tvverify.trace.recorder import TraceRecorder

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clock = VirtualClock()
    sandbox_class = RecordedSandbox.configured(recording, clock)
    now = {"t": 0.0}  # the recorded time of the event being replayed
    recorder = TraceRecorder(out / "trace" / "trace-replay.jsonl", None, clock=lambda: now["t"])
    real_time = tvclient.executor.time
    tvclient.executor.time = clock

    events = None
    contractor = None
    if config.contraction:
        from tvclient import Contractor, set_embedder

        from tvcache_workloads.bash.contraction import EventLog

        if embedder is None:
            from tvcache_workloads.bash.embedding import CommandEmbedder

            embedder = CommandEmbedder(config.embedder)
        set_embedder(CachedEmbedder(embedder))
        events = EventLog(out / "contraction" / "events.jsonl", clock=lambda: now["t"])

        def on_summary(task, summary):
            events.write("round", task, **dataclasses.asdict(summary))

        contractor = Contractor(sandbox_class, BashToolCall, config.threshold, config.budget,
                                host=host, port=port, timeout=120, on_summary=on_summary)

    extra = {}
    if config.snapshot_threshold is not None:
        extra.update(adaptive=False, fixed_threshold_seconds=config.snapshot_threshold)
    if config.contraction:
        extra["embed_tool_calls"] = True

    last_lookup: Dict[str, int] = {}
    for i, lookup in enumerate(recording.lookups):
        last_lookup[lookup["rollout"]] = i

    # Lookups run one at a time, but in the recording a call's result reached
    # the cache only when it returned: a sibling that looked the same call up
    # while it ran missed. So a lookup's inserts are held until the replay
    # passes the recorded time of its return, and sent on one shared client
    # (a rollout's own client closes after its last lookup). The executor is
    # told they went in; a refused one shows only on the server.
    flusher = TVCacheClient(host, port)
    await flusher.connect()
    held: List[tuple] = []  # heap of (visible at, order, args, kwargs)
    order = itertools.count()
    visible = {"at": None}  # the replayed lookup's recorded return time

    async def flush(until: float) -> None:
        while held and held[0][0] <= until:
            _, _, args, kwargs = heapq.heappop(held)
            await flusher.insert(*args, **kwargs)

    def holding(insert):
        async def insert_when_returned(*args, **kwargs):
            if visible["at"] is None or visible["at"] <= now["t"]:
                return await insert(*args, **kwargs)
            heapq.heappush(held, (visible["at"], next(order), args, kwargs))
            counts["held_inserts"] += 1
            return InsertResult(value_inserted=True, sandbox_inserted=True)
        return insert_when_returned

    counts = {"held_inserts": 0}
    executors: Dict[str, TvcacheToolExecutor] = {}
    control: List[dict] = []
    wrong, hits, missing_before = 0, 0, 0
    steps = recording.steps or [{"step": 0, "epoch": 0, "begin": float("-inf"), "end": None, "tasks": []}]
    bounds = [s["begin"] for s in steps[1:]] + [float("inf")]
    position = 0
    started = time.time()
    try:
        for number, (step, until) in enumerate(zip(steps, bounds)):
            if step["begin"] != float("-inf"):
                control.append({"t": step["begin"], "event": "begin", "step": step["step"], "epoch": step["epoch"],
                                "tasks": step["tasks"]})
            tasks_seen = set()
            while position < len(recording.lookups) and recording.lookups[position]["t"] < until:
                lookup = recording.lookups[position]
                now["t"] = lookup["t"]
                await flush(lookup["t"])
                visible["at"] = lookup.get("returned")
                task, rollout = lookup["task"], lookup["rollout"]
                tasks_seen.add(task)
                executor = executors.get(rollout)
                if executor is None:
                    executor = TvcacheToolExecutor(sandbox_class, BashToolCall, task, host=host, port=port,
                                                   observer=recorder, **extra)
                    executor.rollout_id = rollout
                    await executor.client.connect()
                    executor.client.insert = holding(executor.client.insert)
                    executors[rollout] = executor
                executor.total_calls = lookup["idx"] - 1  # the recorded lookup index
                try:
                    await executor.lookup_or_execute(calls_of(lookup["path"]))
                except MissingTransition:
                    pass  # the session tells the model the command failed, and the rollout goes on
                returned = recorder.events[-1]
                if returned["type"] == "return" and returned["source"] == "hit":
                    hits += 1
                    expected = recording.path_values.get((task, tuple(lookup["path"])))
                    if expected is not None and returned["value_sha"] != expected:
                        wrong += 1
                if last_lookup[rollout] == position:
                    await executors.pop(rollout).close()
                position += 1
            end = step["end"] if step["end"] is not None else now["t"]
            now["t"] = end
            visible["at"] = None
            await flush(float("inf"))  # every rollout of the step has returned by its end
            control.append({"t": end, "event": "end", "step": step["step"], "epoch": step["epoch"],
                            "tasks": step["tasks"], "last": number == len(steps) - 1})
            if contractor is not None:
                for task in sorted(tasks_seen):
                    if recording.comparable.get(task.split("::")[0], True):
                        contractor.start(task)
                jobs = [job for job, _ in contractor._jobs.values()]  # no public wait
                if jobs:
                    await asyncio.gather(*jobs, return_exceptions=True)
            async with TVCacheClient(host, port) as client:
                dump = await client.dump_all()
            for task in sorted(tasks_seen):
                control.append({"t": end, "event": "graph", "task": task, "step": step["step"],
                                "epoch": step["epoch"], "ended": end, "graph_depth": graph_depth(dump.get(task)),
                                "graph_nodes": (dump.get(task) or {}).get("number_of_nodes")})
            next_epoch = steps[number + 1]["epoch"] if number + 1 < len(steps) else None
            if next_epoch != step["epoch"]:
                (out / "dumps").mkdir(exist_ok=True)
                (out / "dumps" / f"epoch_{step['epoch']:03d}.json").write_text(json.dumps(dump))
            log(f"step {step['step']} (epoch {step['epoch']}): {position}/{len(recording.lookups)} lookups, "
                f"{hits} hits, {sandbox_class.counts['missing'] - missing_before} missing")
            missing_before = sandbox_class.counts["missing"]
        # idle windows: copied, they are the recording's
        control += [e for e in recording.control if e["event"] == "idle"]
    finally:
        for executor in executors.values():
            await executor.close()
        if contractor is not None:
            await contractor.close()
        await flusher.close()
        tvclient.executor.time = real_time

    with (out / "control.jsonl").open("w") as handle:
        for event in sorted(control, key=lambda e: e["t"]):
            handle.write(json.dumps(event) + "\n")
    summary = {
        "schema": "tvcache-replay/v1", "recording": str(recording.run), "config": dataclasses.asdict(config),
        "label": config.label(), "lookups": len(recording.lookups), "hits": hits, "wrong_hits": wrong,
        "commands_run": sandbox_class.counts["executed"], "missing": sandbox_class.counts["missing"],
        "snapshots": sandbox_class.counts["snapshots"], "recording_digests": recording.digests,
        "recording_executed": recording.executed, "recording_conflicts": recording.conflicts,
        "held_inserts": counts["held_inserts"], "seconds": round(time.time() - started, 1),
    }
    (out / "replay.json").write_text(json.dumps(summary, indent=2))
    return summary


def graph_depth(task_dump: Optional[dict]) -> int:
    def depth(node: dict) -> int:
        children = node.get("children") or []
        if isinstance(children, dict):
            children = list(children.values())
        return 1 + max((depth(child) for child in children), default=0)

    if not task_dump or "root" not in task_dump:
        return 0
    return depth(task_dump["root"]) - 1


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_port(port: int, process: subprocess.Popen, what: str, seconds: float) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"{what} exited with {process.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.5)
    process.terminate()
    raise SystemExit(f"{what} is not listening on {port} after {seconds:.0f} s")


class EmbeddingService:
    """embedding.py's service in its own Python (the models need a newer
    transformers than veRL's environment has), as a training run starts it."""

    def __init__(self, python: Path, name: str, log: Path):
        self.python, self.name, self.log, self.port = Path(python), name, Path(log), free_port()
        self.process: Optional[subprocess.Popen] = None

    def __enter__(self) -> "EmbeddingService":
        script = Path(__file__).resolve().parent / "embedding.py"
        self.log.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
        self.process = subprocess.Popen([str(self.python), str(script), "serve", self.name, "--port", str(self.port)],
                                        stdout=self.log.open("w"), stderr=subprocess.STDOUT, env=env)
        wait_for_port(self.port, self.process, f"the embedding service (see {self.log})", 900)
        return self

    def __exit__(self, *exc) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)


class Server:
    """A fresh tvcache-rust server on a free port, for one replay."""

    def __init__(self, binary: Path, eviction_policy: str = "none"):
        self.binary, self.eviction_policy = Path(binary), eviction_policy
        self.process: Optional[subprocess.Popen] = None
        self.port = free_port()

    def __enter__(self) -> "Server":
        self.process = subprocess.Popen(
            [str(self.binary), f"--port={self.port}", f"--eviction-policy={self.eviction_policy}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        wait_for_port(self.port, self.process, str(self.binary), 30)
        return self

    def __exit__(self, *exc) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)


def default_binary() -> Path:
    """The newest tvcache-rust build in TVCACHE_RUST_DIR or a tvcache-rust next to this checkout."""
    here = Path(__file__).resolve()
    for root in [os.environ.get("TVCACHE_RUST_DIR", "")] + [str(p / "tvcache-rust") for p in here.parents]:
        builds = [Path(root) / "target" / b / "tvcache" for b in ("release", "debug")] if root else []
        builds = [b for b in builds if b.exists()]
        if builds:
            return max(builds, key=lambda b: b.stat().st_mtime)
    raise SystemExit("no tvcache-rust build found: pass --server-binary or set TVCACHE_RUST_DIR")


def compare(directories: List[Path]) -> str:
    """One row per replay: replay.json plus stats.py's run totals."""
    from tvcache_workloads.bash.verl import stats

    def pct(value):
        return "–" if value is None else f"{100 * value:.1f}%"

    lines = ["| replay | lookups | hit rate | merged-node hits / hits | LPM hit rate | time saved by LPM | "
             "median exec s | nodes | merged nodes | wrong hits | missing |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for directory in directories:
        summary = json.loads((Path(directory) / "replay.json").read_text())
        metrics = stats.run_metrics(Path(directory))
        totals = stats.totals(metrics)
        merged = sum(r.get("merged_nodes") or 0 for r in metrics.get("rounds", []))
        hit_rate, new_seq = totals.get("cache_hit_rate"), totals.get("new_seq_hit_rate")
        share = None if not hit_rate else (new_seq or 0) / hit_rate
        saved = totals.get("lpm_time_saved_pct")
        lines.append(" | ".join([
            f"| {summary['label']}", str(summary["lookups"]), pct(hit_rate), pct(share),
            pct(totals.get("lpm_hit_rate")), "–" if saved is None else f"{saved:.1f}%",
            "–" if totals.get("median_exec_s") is None else f"{totals['median_exec_s']:.2f}",
            str(totals.get("nodes", "–")), str(merged),
            f"{summary['wrong_hits']} ({pct(summary['wrong_hits'] / summary['hits'] if summary['hits'] else None)})",
            str(summary["missing"]),
        ]) + " |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tvcache_workloads.bash.replay", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="replay a recorded run")
    run.add_argument("recording", type=Path, help="the recorded run directory")
    run.add_argument("--out", type=Path, required=True)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exact", action="store_true", help="no contraction: reproduces the recorded run")
    mode.add_argument("--embedder", help="contraction with this embedder (minilm, embeddinggemma2, or a model name)")
    run.add_argument("--threshold", type=float, default=0.9)
    run.add_argument("--budget", type=int, default=32, help="live sandboxes contraction may hold")
    run.add_argument("--snapshot-threshold", default="1.0", help="seconds, or 'adaptive' (the run's SNAPSHOT_THRESHOLD)")
    run.add_argument("--server-binary", type=Path, default=None)
    run.add_argument("--eviction-policy", default="none")
    run.add_argument("--embed-python", type=Path, default=os.environ.get("EMBED_PY") or None,
                     help="a Python with sentence-transformers to run the embedding service in "
                          "(default $EMBED_PY; unset = load the model in this process)")
    cmp = sub.add_parser("compare", help="a table of replays")
    cmp.add_argument("replays", nargs="+", type=Path)
    args = parser.parse_args(argv)

    if args.command == "compare":
        print(compare(args.replays))
        return 0
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    config = Config(embedder=args.embedder or "", threshold=args.threshold, budget=args.budget,
                    snapshot_threshold=None if args.snapshot_threshold == "adaptive" else float(args.snapshot_threshold))
    recording = load_recording(args.recording)
    print(f"{args.recording}: {len(recording.lookups)} lookups in {len(recording.steps)} steps, "
          f"{recording.executed} executed commands ({recording.digests} with a digest)")
    if config.contraction and not recording.digests:
        print("warning: the recording has no digests, so contraction will never find two states equal")
    with contextlib.ExitStack() as stack:
        embedder = None
        if config.contraction and args.embed_python:
            from tvcache_workloads.bash.embedding import RemoteEmbedder

            service = stack.enter_context(EmbeddingService(args.embed_python, config.embedder, args.out / "embed.log"))
            embedder = RemoteEmbedder(service.port)
        server = stack.enter_context(Server(args.server_binary or default_binary(), args.eviction_policy))
        summary = asyncio.run(replay(recording, args.out, server.port, config, embedder=embedder))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
