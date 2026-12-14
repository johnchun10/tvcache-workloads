"""A small recorded run for the replay tests.

Step 1: rollout r1 runs A (echo hi > f) then X (cat f); r2 runs B (echo hi > /app/f),
which ends in the same state as A. Step 2: r3 looks up B (a hit) and then B, X,
which the recording had to run (B's node had no X child).
"""

import json
from pathlib import Path

from tvcache_workloads.bash import BashToolCall

A = BashToolCall("echo hi > f").serialize()
B = BashToolCall("echo hi > /app/f").serialize()
X = BashToolCall("cat f").serialize()
TASK = "hello::rec"


def digest(name):
    return {"version": "1", "components": {"files": {"hash": name, "strict": True}}}


def write_recording(run: Path, digests: bool = True) -> Path:
    blobs = run / "trace" / "blobs"
    events = []

    def value(text):
        import hashlib
        sha = hashlib.sha256(text.encode()).hexdigest()
        (blobs / sha[:2]).mkdir(parents=True, exist_ok=True)
        (blobs / sha[:2] / sha).write_text(text)
        return sha

    def ev(t, kind, rollout, idx, **fields):
        events.append({"v": "trace/v1", "type": kind, "t": t, "task": TASK, "rollout": rollout, "idx": idx, **fields})

    def executed(t, rollout, idx, depth, key, text, state):
        ev(t, "executed", rollout, idx, depth=depth, key=key, value_sha=value(text), runtime_s=2.0, failed=False,
           digest=digest(state) if digests else None)

    ev(110, "lookup", "r1", 1, path=[A], hit=False, lpm_depth=None, sandbox_id=None)
    executed(111, "r1", 1, 1, A, "", "S1")
    ev(112, "lookup", "r1", 2, path=[A, X], hit=False, lpm_depth=None, sandbox_id=None)
    executed(113, "r1", 2, 2, X, "hi", "S1")
    ev(120, "lookup", "r2", 1, path=[B], hit=False, lpm_depth=None, sandbox_id=None)
    executed(121, "r2", 1, 1, B, "", "S1")
    ev(210, "lookup", "r3", 1, path=[B], hit=True, lpm_depth=None, sandbox_id=None)
    ev(211, "lookup", "r3", 2, path=[B, X], hit=False, lpm_depth=1, sandbox_id="snap")
    executed(212, "r3", 2, 2, X, "hi", "S1")

    (run / "trace").mkdir(parents=True, exist_ok=True)
    (run / "trace" / "trace-1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    control = [
        {"t": 100, "event": "begin", "step": 1, "epoch": 0, "tasks": ["hello"]},
        {"t": 150, "event": "end", "step": 1, "epoch": 0, "tasks": ["hello"], "last": False},
        {"t": 200, "event": "idle", "task": TASK, "step": 2, "epoch": 1, "idle_s": 50},
        {"t": 200, "event": "begin", "step": 2, "epoch": 1, "tasks": ["hello"]},
        {"t": 250, "event": "end", "step": 2, "epoch": 1, "tasks": ["hello"], "last": True},
    ]
    (run / "control.jsonl").write_text("".join(json.dumps(e) + "\n" for e in control))
    return run


class KeywordEmbedder:
    """Commands that write "hi" are similar to each other and to nothing else."""

    def encode(self, text):
        return [1.0, 0.0] if "hi" in text else [0.0, 1.0]
