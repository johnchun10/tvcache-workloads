"""replay.py's reading of a recording and its sandbox; no server needed."""

import asyncio

import pytest
from replay_fixture import A, B, TASK, X, write_recording

pytest.importorskip("tvverify")

from tvcache_workloads.bash import BashToolCall  # noqa: E402
from tvcache_workloads.bash.replay import (  # noqa: E402
    ROOT,
    MissingTransition,
    RecordedSandbox,
    VirtualClock,
    load_recording,
)


def test_states_come_from_digests(tmp_path):
    recording = load_recording(write_recording(tmp_path / "run"))
    assert len(recording.lookups) == 5 and [s["step"] for s in recording.steps] == [1, 2]
    a, b = recording.transition(TASK, ROOT, A), recording.transition(TASK, ROOT, B)
    assert a.state == b.state  # same digest: the same state
    assert recording.transition(TASK, a.state, X).runtime_s == 2.0
    assert (recording.digests, recording.executed, recording.conflicts) == (4, 4, 0)


def test_without_digests_states_are_paths(tmp_path):
    recording = load_recording(write_recording(tmp_path / "run", digests=False))
    assert recording.transition(TASK, ROOT, A).state != recording.transition(TASK, ROOT, B).state
    assert recording.digests == 0


def test_the_sandbox_answers_from_the_recording(tmp_path):
    recording = load_recording(write_recording(tmp_path / "run"))
    clock = VirtualClock()
    Sandbox = RecordedSandbox.configured(recording, clock)

    async def go():
        a, b = Sandbox(task_name=TASK), Sandbox(task_name=TASK)
        await a.start()
        await b.start()
        assert await a.execute(BashToolCall("echo hi > f")) == ""
        assert not await a.equals(b)
        await b.execute(BashToolCall("echo hi > /app/f"))
        assert await a.equals(b)
        snapshot = await b.fork()
        assert await b.execute(BashToolCall("cat f")) == "hi"
        restored = Sandbox(task_name=TASK, env_id=snapshot.env_id)
        await restored.start()
        assert await restored.equals(a)
        with pytest.raises(MissingTransition):
            await a.execute(BashToolCall("rm -rf /"))
        assert not await a.equals(a)  # unknown from here on
        assert clock.now == 6.0

    asyncio.run(go())
