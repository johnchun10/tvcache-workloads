"""Cache-integration tier for graph contraction: a REAL tvcache-rust server and
tvclient's real Contractor, with the FakeManager TEST DOUBLE in place of
Docker. Skipped on a tvclient without contraction.

Checks the whole chain a contraction run depends on: commands are embedded on
insert, the server pairs the similar ones, the coordinator's job rebuilds both
sandboxes from cache keys and compares their state, the equivalent pair is
merged, and the dump of the merged tree still reads (tvverify, snapshot
cleanup). Says nothing about real container state (see state_check.py, which
runs against real containers at the start of every contraction run).

Run: uv run pytest -m cache_integration   (needs the server from the
main of our tvcache-rust fork)
"""

import asyncio
import json

import pytest
from fake_manager import FakeManager

pytest.importorskip("tvclient.contraction")

from tvclient import Contractor, TVCacheClient, TvcacheToolExecutor, set_embedder  # noqa: E402

from tvcache_workloads.bash import BashToolCall, SandboxConfig, TerminalBenchSandbox  # noqa: E402
from tvcache_workloads.bash.cache_admin import node_children, release_task_snapshots  # noqa: E402
from tvcache_workloads.bash.contraction import Coordinator, EventLog, instrument, summarize  # noqa: E402

pytestmark = pytest.mark.cache_integration


class KeywordEmbedder:
    """Commands that write "hi" are similar to each other and to nothing else."""

    def encode(self, text):
        return [1.0, 0.0] if "hi" in text else [0.0, 1.0]


def test_equivalent_commands_are_merged_and_the_merged_tree_still_reads(cache_server, cache_task_id, tmp_path):
    host, port = cache_server
    fake = FakeManager()
    Sandbox = TerminalBenchSandbox.with_config(
        SandboxConfig(manager_url="http://fake", command_timeout_sec=5, transport=fake.transport())
    )
    set_embedder(KeywordEmbedder())
    events = EventLog(tmp_path / "events.jsonl")

    async def rollout(commands):
        executor = TvcacheToolExecutor(
            Sandbox, BashToolCall, cache_task_id, host=host, port=port,
            adaptive=False, fixed_threshold_seconds=1e-6, embed_tool_calls=True,
        )
        history, outputs = [], []
        async with executor:
            for command in commands:
                history.append(BashToolCall(command))
                outputs.append(await executor.lookup_or_execute(history))
        return outputs, executor.total_executions

    async def dump():
        async with TVCacheClient(host, port) as client:
            return (await client.dump_all())[cache_task_id]

    async def go():
        await rollout(["echo hi > f", "cat f"])
        await rollout(["echo hi > /app/f", "cat f"])  # another command, the same state
        await rollout(["echo other > g"])
        before = await dump()

        undo = instrument(events)
        coordinator = Coordinator(
            Contractor(Sandbox, BashToolCall, 0.9, 4, host=host, port=port, timeout=10), events, grace_seconds=0
        )
        try:
            hold = await coordinator.acquire(cache_task_id)  # as a rollout would
            await coordinator.release(cache_task_id, hold)
            for _ in range(200):  # the job ends on its own once no deeper nodes are left
                if '"job_end"' in (events.path.read_text() if events.path.exists() else ""):
                    break
                await asyncio.sleep(0.1)
        finally:
            await coordinator.close()
            undo()
        after = await dump()
        again, executions = await rollout(["echo hi > /app/f", "cat f"])
        released = await release_task_snapshots(cache_task_id, Sandbox, host=host, port=port)
        return before, after, again, executions, released

    before, after, again, executions, released = asyncio.run(go())

    def call_sets(task):
        return sorted(sorted(calls) for calls, _ in node_children(task["root"]))

    hi, hi_abs, other = (BashToolCall(c).serialize() for c in ("echo hi > f", "echo hi > /app/f", "echo other > g"))
    assert call_sets(before) == sorted([[hi], [hi_abs], [other]])
    assert call_sets(after) == sorted([sorted([hi, hi_abs]), [other]])  # the equivalent pair is one node now
    assert after["number_of_nodes"] < before["number_of_nodes"]
    for calls, _ in node_children(after["root"]):
        assert all(entry["embedding"] for entry in calls.values())  # stored on insert

    totals = summarize(events.path)["totals"]
    assert totals["similar_pairs_listed"] >= 1 and totals["comparisons"] >= 1
    assert totals["merged_classes"] == 1 and totals["jobs"] == 1

    assert again == ["", "hi"] and executions == 0  # served through the merged node
    assert fake.terminals == {}  # contraction stopped every sandbox it started
    assert released and fake.snapshots == {}  # and cleanup finds every snapshot in the merged tree

    tvverify = pytest.importorskip("tvverify.model.graph")
    from tvverify.validators.structural import check_structure

    graph = tvverify.from_dumpall({cache_task_id: json.loads(json.dumps(after))})[cache_task_id]
    assert [n.key for n in graph.nodes.values() if n.alias_of] == [max(hi, hi_abs)]
    assert check_structure(graph) == []


def test_contraction_on_its_own_manager_replays_from_a_fresh_start(cache_server, cache_task_id, tmp_path):
    """With restore_snapshots=False, contraction runs on a second manager (as on
    a separate node) that has none of the rollouts' snapshots: it starts every
    sandbox fresh, replays the path, and still merges the equivalent pair,
    without one request to the rollouts' manager."""
    host, port = cache_server
    rollouts, contraction = FakeManager(), FakeManager()
    RolloutSandbox = TerminalBenchSandbox.with_config(
        SandboxConfig(manager_url="http://rollouts", command_timeout_sec=5, transport=rollouts.transport())
    )
    ContractionSandbox = TerminalBenchSandbox.with_config(
        SandboxConfig(manager_url="http://contraction", command_timeout_sec=5, transport=contraction.transport())
    )
    set_embedder(KeywordEmbedder())
    events = EventLog(tmp_path / "events.jsonl")

    async def rollout(commands):
        executor = TvcacheToolExecutor(
            RolloutSandbox, BashToolCall, cache_task_id, host=host, port=port,
            adaptive=False, fixed_threshold_seconds=1e-6, embed_tool_calls=True,
        )
        history = []
        async with executor:
            for command in commands:
                history.append(BashToolCall(command))
                await executor.lookup_or_execute(history)

    async def go():
        await rollout(["echo hi > f", "cat f"])
        await rollout(["echo hi > /app/f", "cat f"])
        await rollout(["echo other > g"])
        before_contraction = len(rollouts.requests)
        undo = instrument(events)
        coordinator = Coordinator(
            Contractor(ContractionSandbox, BashToolCall, 0.9, 4, host=host, port=port, timeout=10,
                       restore_snapshots=False),
            events, grace_seconds=0,
        )
        try:
            hold = await coordinator.acquire(cache_task_id)
            await coordinator.release(cache_task_id, hold)
            for _ in range(200):
                if '"job_end"' in (events.path.read_text() if events.path.exists() else ""):
                    break
                await asyncio.sleep(0.1)
        finally:
            await coordinator.close()
            undo()
        contraction_requests = rollouts.requests[before_contraction:]
        async with TVCacheClient(host, port) as client:
            after = (await client.dump_all())[cache_task_id]
        await release_task_snapshots(cache_task_id, RolloutSandbox, host=host, port=port)
        return contraction_requests, after

    contraction_requests, after = asyncio.run(go())

    hi, hi_abs, other = (BashToolCall(c).serialize() for c in ("echo hi > f", "echo hi > /app/f", "echo other > g"))
    assert sorted(sorted(calls) for calls, _ in node_children(after["root"])) == sorted([sorted([hi, hi_abs]), [other]])
    assert contraction_requests == []  # the rollouts' manager never heard from contraction
    assert contraction.calls("/restore") == [] and len(contraction.calls("/start")) >= 2
    totals = summarize(events.path)["totals"]
    assert totals["merged_classes"] == 1
    assert contraction.terminals == {}  # every sandbox it started is stopped


def test_a_job_applies_and_ends_before_its_sandboxes_are_stopped(cache_server, cache_task_id, tmp_path):
    """Rollouts wait for a task's job to end, so the job hands its sandbox
    cleanup off after the apply; the cleanup keeps the budget until it's done."""
    host, port = cache_server
    fake = FakeManager()
    config = SandboxConfig(manager_url="http://fake", command_timeout_sec=5, transport=fake.transport())
    Sandbox = TerminalBenchSandbox.with_config(config)
    set_embedder(KeywordEmbedder())
    events = EventLog(tmp_path / "events.jsonl")
    gate = asyncio.Event()

    class SlowToStop(TerminalBenchSandbox):
        """Contraction's sandboxes: a live one stops only once the gate opens."""

        async def stop(self):
            if self.env_id is not None and self.env_id.startswith("term_"):
                await gate.wait()
            await super().stop()

    SlowToStop.config = config

    async def rollout(commands):
        executor = TvcacheToolExecutor(
            Sandbox, BashToolCall, cache_task_id, host=host, port=port,
            adaptive=False, fixed_threshold_seconds=1e-6, embed_tool_calls=True,
        )
        history = []
        async with executor:
            for command in commands:
                history.append(BashToolCall(command))
                await executor.lookup_or_execute(history)

    async def go():
        await rollout(["echo hi > f", "cat f"])
        await rollout(["echo hi > /app/f", "cat f"])
        live_before = set(fake.terminals)
        undo = instrument(events)
        contractor = Contractor(SlowToStop, BashToolCall, 0.9, 4, host=host, port=port, timeout=10)
        try:
            contractor.start(cache_task_id)
            for _ in range(200):
                if '"job_end"' in (events.path.read_text() if events.path.exists() else ""):
                    break
                await asyncio.sleep(0.1)
            await contractor.stop(cache_task_id)  # returns although no sandbox has stopped
            ended = {
                "applied": '"apply"' in events.path.read_text(),
                "still_live": len(set(fake.terminals) - live_before),
                "free_tokens": contractor._budget._free,
            }
            gate.set()
            await contractor.close()
            closed = {"still_live": len(set(fake.terminals) - live_before), "free_tokens": contractor._budget._free}
        finally:
            gate.set()
            undo()
            await release_task_snapshots(cache_task_id, Sandbox, host=host, port=port)
        return ended, closed

    ended, closed = asyncio.run(go())
    assert ended["applied"] and ended["still_live"] == 2 and ended["free_tokens"] == 1
    assert closed == {"still_live": 0, "free_tokens": 2}


def test_contraction_learns_read_only_shapes_and_rollouts_skip_their_snapshots(cache_server, cache_task_id, tmp_path):
    """--learn-noops end to end with a REAL server and the FakeManager: the
    contraction job probes the state around each command it replays and books
    `ls` (unchanged) apart from `echo >` (changed); a rollout reading that book
    skips the snapshot after `ls` but still snapshots after `echo`, and gets
    the same outputs as without the book."""
    from tvcache_workloads.bash.noop_shapes import ShapeBook, make_observer, snapshot_filter

    host, port = cache_server
    fake = FakeManager()
    Sandbox = TerminalBenchSandbox.with_config(
        SandboxConfig(manager_url="http://fake", command_timeout_sec=5, transport=fake.transport())
    )
    set_embedder(KeywordEmbedder())
    events = EventLog(tmp_path / "events.jsonl")
    book_path = tmp_path / "noop_shapes.json"
    book = ShapeBook()
    observer = make_observer(book)

    async def rollout(task, commands, **extra):
        executor = TvcacheToolExecutor(
            Sandbox, BashToolCall, task, host=host, port=port,
            adaptive=False, fixed_threshold_seconds=1e-6, embed_tool_calls=True, **extra,
        )
        history, outputs = [], []
        async with executor:
            for command in commands:
                history.append(BashToolCall(command))
                outputs.append(await executor.lookup_or_execute(history))
        return outputs, executor

    async def go():
        await rollout(cache_task_id, ["ls", "echo hi > f"])
        await rollout(cache_task_id, ["ls", "echo hi > /app/f"])  # a similar sibling under ["ls"]
        coordinator = Coordinator(
            Contractor(Sandbox, BashToolCall, 0.9, 4, host=host, port=port, timeout=10,
                       restore_snapshots=False, observer=observer,
                       on_summary=lambda task, summary: book.save(book_path)),
            events, grace_seconds=0,
        )
        try:
            hold = await coordinator.acquire(cache_task_id)
            await coordinator.release(cache_task_id, hold)
            for _ in range(200):
                if book_path.exists():
                    break
                await asyncio.sleep(0.1)
        finally:
            await coordinator.close()
        await release_task_snapshots(cache_task_id, Sandbox, host=host, port=port)

        commands = ["ls", "cat f", "echo x > g", "ls"]
        before = len(fake.calls("/snapshot"))
        plain, _ = await rollout(cache_task_id + "-plain", commands)
        plain_snapshots = len(fake.calls("/snapshot")) - before
        before = len(fake.calls("/snapshot"))
        skipping, executor = await rollout(cache_task_id + "-skip", commands,
                                           snapshot_filter=snapshot_filter(str(book_path)))
        skip_snapshots = len(fake.calls("/snapshot")) - before
        for task in (cache_task_id + "-plain", cache_task_id + "-skip"):
            await release_task_snapshots(task, Sandbox, host=host, port=port)
        return plain, plain_snapshots, skipping, skip_snapshots, executor.skipped_snapshots

    plain, plain_snapshots, skipping, skip_snapshots, skipped = asyncio.run(go())

    assert book.counts["ls"][0] >= 1 and book.counts["ls"][1] == 0
    assert book.counts["echo >"][1] >= 1
    assert observer.probes >= 2 and observer.recorded >= 2
    assert skipping == plain  # skipping a snapshot never changes an output
    # `ls` needs MIN_UNCHANGED observations: two replays of ["ls", ...] give them
    assert "ls" in book.to_json()["read_only"]
    assert skipped == 2 and skip_snapshots == plain_snapshots - 2  # both `ls`, and nothing else
    assert fake.terminals == {}
