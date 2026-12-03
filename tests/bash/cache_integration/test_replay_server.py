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
