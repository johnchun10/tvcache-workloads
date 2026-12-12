"""Unit tests (no services) for noop_shapes.py: command shapes, the book, and
the rollouts' snapshot filter."""

import json
import os

from tvcache_workloads.bash import BashToolCall
from tvcache_workloads.bash.noop_shapes import (
    MIN_UNCHANGED,
    OBSERVE_UNTIL,
    NoopSnapshotFilter,
    ShapeBook,
    command_of,
    shape,
)


def test_shapes_drop_plain_arguments_but_keep_flags_operators_and_subcommands():
    assert shape("cat /app/a.py") == shape("cat /app/b.py") == "cat"
    assert shape("ls -la /app") == "ls -la"
    assert shape("grep -rn foo /app | head -20") == "grep -rn | head -20"
    assert shape("git log --oneline") == "git log --oneline"
    assert shape("git status") != shape("git commit -m x")
    assert shape("sed -i s/a/b/ f") != shape("sed s/a/b/ f")


def test_writes_get_a_shape_of_their_own():
    assert shape("cat f") != shape("cat > f") and shape("cat f") != shape("cat >> f")
    assert shape("echo hi > /tmp/x") == shape("echo bye > /app/y") == "echo >"
    assert shape("echo $HOME") != shape("echo hi")
    assert shape("python3 -c 'open(\"f\", \"w\")'") == "python3 -c <meta>"


def test_an_unsplittable_command_has_no_shape():
    assert shape('echo "unterminated') is None
    assert shape("   ") is None


def test_command_of_reads_only_bash_calls():
    assert command_of(BashToolCall("ls").serialize()) == "ls"
    assert command_of(json.dumps({"TV_CACHE_TOOL_TYPE": "TESTING TOOL"})) is None
    assert command_of("not json") is None


def test_a_shape_is_read_only_after_enough_unchanged_runs_and_never_after_a_change():
    book = ShapeBook()
    for _ in range(MIN_UNCHANGED - 1):
        book.record("ls", True)
    assert not book.read_only("ls") and book.wants("ls")
    book.record("ls", True)
    assert book.read_only("ls")
    book.record("ls", False)
    assert not book.read_only("ls") and not book.wants("ls")  # settled: changes state somewhere


def test_a_shape_stops_being_probed_after_enough_observations():
    book = ShapeBook()
    for _ in range(OBSERVE_UNTIL):
        book.record("pwd", True)
    assert book.read_only("pwd") and not book.wants("pwd")


def test_the_book_round_trips_through_its_file(tmp_path):
    book = ShapeBook()
    book.record("ls", True)
    book.record("ls", True)
    book.record("echo >", False)
    path = tmp_path / "book.json"
    book.save(path)
    assert ShapeBook.load(path).counts == book.counts
    assert json.loads(path.read_text())["read_only"] == ["ls"]
    assert ShapeBook.load(tmp_path / "missing.json").counts == {}


def test_the_filter_skips_snapshots_only_after_read_only_shapes(tmp_path):
    path = tmp_path / "book.json"
    now = [0.0]
    allow = NoopSnapshotFilter(path, recheck=10, clock=lambda: now[0])
    assert allow(BashToolCall("ls"))  # no file yet: skip nothing
    book = ShapeBook({"ls": [5, 0], "cat": [1, 0], "echo >": [0, 3]})
    book.save(path)
    assert allow(BashToolCall("ls"))  # not rechecked yet
    now[0] = 11
    assert not allow(BashToolCall("ls -l /app".replace(" -l", ""))) and not allow(BashToolCall("ls"))
    assert allow(BashToolCall("cat f"))  # one observation is not enough
    assert allow(BashToolCall("echo hi > f"))
    assert allow(BashToolCall('echo "broken'))  # no shape: snapshot as usual


def test_the_filter_rereads_a_changed_file(tmp_path):
    path = tmp_path / "book.json"
    now = [0.0]
    allow = NoopSnapshotFilter(path, recheck=1, clock=lambda: now[0])
    ShapeBook({"ls": [5, 0]}).save(path)
    assert not allow(BashToolCall("ls"))
    ShapeBook({"ls": [5, 1]}).save(path)
    os.utime(path, (1e9, 1e9))  # a new mtime even on a coarse clock
    now[0] = 2
    assert allow(BashToolCall("ls"))
