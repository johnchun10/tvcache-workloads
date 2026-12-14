"""replay.py end to end: a real tvcache-rust server (started per replay) and
tvclient's real executor and Contractor, on a small recording.

Run: uv run pytest -m cache_integration tests/bash/cache_integration/test_replay_server.py
(needs a tvcache-rust build, found next to this checkout or in TVCACHE_RUST_DIR)
"""

import asyncio
import json

import pytest
from replay_fixture import KeywordEmbedder, write_recording

pytest.importorskip("tvclient.contraction")
pytest.importorskip("tvverify")

from tvcache_workloads.bash import replay  # noqa: E402
from tvcache_workloads.bash.verl import stats  # noqa: E402

pytestmark = pytest.mark.cache_integration


def run_replay(recording_dir, out, config):
    recording = replay.load_recording(recording_dir)
    with replay.Server(replay.default_binary()) as server:
        return asyncio.run(replay.replay(recording, out, server.port, config, embedder=KeywordEmbedder(),
                                         log=lambda *_: None))


def test_exact_replay_reproduces_the_recorded_hits(tmp_path):
    summary = run_replay(write_recording(tmp_path / "run"), tmp_path / "exact", replay.Config())
    assert (summary["lookups"], summary["hits"], summary["wrong_hits"], summary["missing"]) == (5, 1, 0, 0)
    metrics = stats.run_metrics(tmp_path / "exact")
    epochs = metrics["tasks"]["hello"]
    assert (epochs[0]["lookups"], epochs[0]["cache_hit_rate"]) == (3, 0.0)
    assert (epochs[1]["lookups"], epochs[1]["cache_hit_rate"]) == (2, 0.5)


def test_contraction_turns_a_recorded_miss_into_a_hit(tmp_path):
    out = tmp_path / "contraction"
    summary = run_replay(write_recording(tmp_path / "run"), out, replay.Config(embedder="keyword", threshold=0.9))
    # B was merged with A after step 1, so B, X finds A's X
    assert (summary["hits"], summary["wrong_hits"], summary["missing"]) == (2, 0, 0)
    metrics = stats.run_metrics(out)
    (round_,) = [r for r in metrics["rounds"] if r["equal_comparisons"]]
    assert (round_["step"], round_["merged_nodes"]) == (1, 1)
    assert metrics["tasks"]["hello"][1]["new_seq_hit_rate"] == 0.5
    table = replay.compare([out])
    assert "| keyword-t0.9 | 5 |" in table


def test_without_digests_contraction_merges_nothing(tmp_path):
    out = tmp_path / "contraction"
    summary = run_replay(write_recording(tmp_path / "run", digests=False), out,
                         replay.Config(embedder="keyword", threshold=0.9))
    assert summary["hits"] == 1
    rounds = [json.loads(line) for line in (out / "contraction" / "events.jsonl").read_text().splitlines()]
    assert all(r["equal_comparisons"] == 0 for r in rounds if r["event"] == "round")


def write_overlapping_recording(run):
    """r1 and r2 run A at the same time (r2 starts while r1's A runs) and
    reach different states; r2 then runs X from its own state. r3 runs A
    after both returned."""
    from replay_fixture import TASK, A, X, digest

    events = []

    def ev(t, kind, rollout, idx, **fields):
        events.append({"v": "trace/v1", "type": kind, "t": t, "task": TASK, "rollout": rollout, "idx": idx, **fields})

    def call(t, rollout, idx, path, state, hit=False):
        ev(t, "lookup", rollout, idx, path=path, hit=hit, lpm_depth=None, sandbox_id=None)
        if not hit:
            ev(t + 1, "executed", rollout, idx, depth=len(path), key=path[-1], value_sha="0" * 64, runtime_s=4.0,
               failed=False, digest=digest(state))
        ev(t + 5, "return", rollout, idx, source="hit" if hit else "exec", value_sha="0" * 64)

    call(110, "r1", 1, [A], "S1")
    call(112, "r2", 1, [A], "S2")  # r1's A has not returned yet: a miss
    call(120, "r2", 2, [A, X], "S2")
    call(130, "r3", 1, [A], None, hit=True)
    (run / "trace").mkdir(parents=True)
    (run / "trace" / "trace-1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (run / "control.jsonl").write_text(
        json.dumps({"t": 100, "event": "begin", "step": 1, "epoch": 0, "tasks": ["hello"]}) + "\n"
        + json.dumps({"t": 150, "event": "end", "step": 1, "epoch": 0, "tasks": ["hello"], "last": True}) + "\n")
    return run


def test_exact_replay_keeps_in_flight_misses_and_divergent_states(tmp_path):
    summary = run_replay(write_overlapping_recording(tmp_path / "run"), tmp_path / "exact", replay.Config())
    # r2's A misses as recorded (r1's result was not in yet); r3's A hits.
    # r2's X ran from S2, not from r1's S1, and the replay still finds it.
    assert (summary["lookups"], summary["hits"], summary["missing"]) == (4, 1, 0)
    assert summary["recording_conflicts"] == 1
