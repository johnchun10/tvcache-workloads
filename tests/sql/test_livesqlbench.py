import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from tvclient import TvcacheToolExecutor
from tvclient.tool_call import TestToolCall as CacheTestToolCall

from tvcache_workloads.sql.livesqlbench import (
    LiveSQLBenchDataError,
    load_livesqlbench,
    task_prompt,
)
from tvcache_workloads.sql.environment import (
    LiveSQLEnvironment,
    clear_metrics,
    configure_livesql_sandbox,
    metrics_snapshot,
    set_current_epoch,
)
from tvcache_workloads.sql.sandbox import LiveSQLSandbox, LiveSQLSandboxConfig
from tvcache_workloads.sql.tool_call import LiveSQLToolCall


def _write_task_files(tmp_path: Path, *, include_gold: bool = True) -> tuple[Path, Path, dict]:
    data_root = tmp_path / "database"
    database_dir = data_root / "fixture"
    database_dir.mkdir(parents=True)
    database_path = database_dir / "fixture_template.sqlite"
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("CREATE TABLE inventory (item TEXT, quantity INTEGER)")
        connection.execute("INSERT INTO inventory VALUES ('widget', 2)")
        connection.commit()
    finally:
        connection.close()
    (database_dir / "fixture_schema.txt").write_text(
        "CREATE TABLE inventory (item TEXT, quantity INTEGER);", encoding="utf-8"
    )
    (database_dir / "fixture_column_meaning_base.json").write_text(
        json.dumps({"quantity": "Available units"}), encoding="utf-8"
    )
    (database_dir / "fixture_kb.jsonl").write_text(
        '{"id":1,"knowledge":"Inventory quantities are unit counts."}\n'
        '{"id":2,"knowledge":"Unrelated private knowledge."}\n',
        encoding="utf-8",
    )
    row = {
        "instance_id": "fixture-1",
        "selected_database": "fixture",
        "category": "Management",
        "query": "Set widget stock to 7, then report the new quantity.",
        "preprocess_sql": [],
        "clean_up_sqls": [],
        "external_knowledge": [1],
    }
    if include_gold:
        row.update(
            sol_sql=["UPDATE inventory SET quantity = 7 WHERE item = 'widget'"],
            test_cases=[],
        )
    jsonl_path = tmp_path / "tasks.jsonl"
    jsonl_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return jsonl_path, data_root, row


def test_loader_rejects_public_rows_without_gold_tests(tmp_path):
    jsonl_path, database_root, _ = _write_task_files(tmp_path, include_gold=False)

    with pytest.raises(LiveSQLBenchDataError, match="official GT JSONL"):
        load_livesqlbench(jsonl_path, database_root, categories={"Management"})


def test_loader_merges_private_gold_by_instance_id_without_changing_query(tmp_path):
    public_path, database_root, row = _write_task_files(tmp_path, include_gold=False)
    public_row = dict(row, sol_sql=[], test_cases=[], external_knowledge=[])
    public_path.write_text(json.dumps(public_row) + "\n", encoding="utf-8")
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(
        json.dumps(
            {
                "instance_id": "fixture-1",
                "sol_sql": ["UPDATE inventory SET quantity = 7 WHERE item = 'widget'"],
                "test_cases": [],
                "external_knowledge": [1],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    task = load_livesqlbench(
        public_path,
        database_root,
        gold_jsonl_path=gold_path,
    )[0]

    assert task["query"] == row["query"]
    assert task["sol_sql"] == [
        "UPDATE inventory SET quantity = 7 WHERE item = 'widget'"
    ]
    assert task["external_knowledge"] == [1]


def test_loader_keeps_authored_query_and_normalizes_cleanup_field(tmp_path):
    jsonl_path, database_root, original = _write_task_files(tmp_path)

    task = load_livesqlbench(jsonl_path, database_root)[0]

    assert task["query"] == original["query"]
    assert task["clean_up_sql"] == []
    assert task["database_path"].endswith("fixture_template.sqlite")
    assert task_prompt(task["query"])[1]["content"] == original["query"]


def test_loader_limits_selected_tasks_before_requiring_other_databases(tmp_path):
    jsonl_path, database_root, _ = _write_task_files(tmp_path)
    with jsonl_path.open("a", encoding="utf-8") as destination:
        destination.write(
            json.dumps(
                {
                    "instance_id": "unselected",
                    "selected_database": "missing_database",
                    "query": "Unselected task",
                    "preprocess_sql": [],
                    "clean_up_sqls": [],
                    "category": "Management",
                    "sol_sql": ["SELECT 1"],
                    "test_cases": [],
                    "external_knowledge": [],
                }
            )
            + "\n"
        )

    tasks = load_livesqlbench(
        jsonl_path,
        database_root,
        categories={"Management"},
        limit=1,
    )

    assert [task["instance_id"] for task in tasks] == ["fixture-1"]


def test_loader_selects_requested_task_ids(tmp_path):
    jsonl_path, database_root, _ = _write_task_files(tmp_path)

    tasks = load_livesqlbench(
        jsonl_path,
        database_root,
        categories={"Management"},
        task_ids={"fixture-1"},
    )

    assert [task["instance_id"] for task in tasks] == ["fixture-1"]


def test_sql_calls_are_stateful_even_when_read_only():
    assert LiveSQLToolCall("execute_sql", "SELECT 1").will_mutate_state()
    assert not LiveSQLToolCall("get_schema").will_mutate_state()
    assert not LiveSQLToolCall("get_knowledge").will_mutate_state()


def test_livesql_tool_calls_round_trip_for_trace_replay():
    call = LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7")

    restored = LiveSQLToolCall.from_dict(call.to_dict())

    assert restored.serialize() == call.serialize()
    with pytest.raises(ValueError, match="Expected a LiveSQL"):
        LiveSQLToolCall.from_dict({"tool": "other", "operation": "execute_sql"})


def test_snapshot_restores_database_and_sql_transcript(tmp_path):
    _, database_root, row = _write_task_files(tmp_path)
    row = dict(row)
    row.update(
        database_path=str(database_root / "fixture" / "fixture_template.sqlite"),
        database_root=str(database_root),
    )
    sandbox_class = LiveSQLSandbox.with_config(
        LiveSQLSandboxConfig(
            tasks={"fixture-1": row},
            runtime_dir=tmp_path / "runtime",
            snapshot_dir=tmp_path / "snapshots",
            evaluation_script=tmp_path / "not-installed.py",
        )
    )

    async def exercise():
        sandbox = sandbox_class("livesqlbench::test::fixture-1")
        await sandbox.start()
        await sandbox.execute(LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7"))
        snapshot = await sandbox.fork()
        await sandbox.execute(LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 9"))

        restored = sandbox_class(
            "livesqlbench::test::fixture-1",
            env_id=snapshot.get_id(),
        )
        await restored.start()
        observation = await restored.execute(
            LiveSQLToolCall("execute_sql", "SELECT quantity FROM inventory")
        )
        metadata = restored._read_metadata()
        await restored.stop()
        await snapshot.stop()
        await sandbox.stop()
        return observation, metadata["sql_calls"]

    observation, sql_calls = asyncio.run(exercise())

    assert json.loads(observation)["rows"] == [[7]]
    assert sql_calls == [
        "UPDATE inventory SET quantity = 7",
        "SELECT quantity FROM inventory",
    ]


def test_sandbox_equality_includes_database_state_and_sql_transcript(tmp_path):
    _, database_root, row = _write_task_files(tmp_path)
    row.update(
        database_path=str(database_root / "fixture" / "fixture_template.sqlite"),
        database_root=str(database_root),
    )
    sandbox_class = LiveSQLSandbox.with_config(
        LiveSQLSandboxConfig(
            tasks={"fixture-1": row},
            runtime_dir=tmp_path / "runtime",
            snapshot_dir=tmp_path / "snapshots",
            evaluation_script=tmp_path / "not-installed.py",
        )
    )

    async def exercise():
        left, same, equivalent_transcript, different_database = (
            sandbox_class("livesqlbench::test::fixture-1")
            for _ in range(4)
        )
        await left.start()
        await same.start()
        await equivalent_transcript.start()
        await different_database.start()
        await left.execute(
            LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7")
        )
        await same.execute(
            LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7")
        )
        await equivalent_transcript.execute(
            LiveSQLToolCall(
                "execute_sql",
                "UPDATE inventory SET quantity=7 WHERE item='widget'",
            )
        )
        await different_database.execute(
            LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 9")
        )
        same_state = await left.equals(same)
        equivalent_state = await left.equals(equivalent_transcript)
        different_database_state = await left.equals(different_database)
        await left.stop()
        await same.stop()
        await equivalent_transcript.stop()
        await different_database.stop()
        return same_state, equivalent_state, different_database_state

    assert asyncio.run(exercise()) == (True, False, False)


def test_evaluator_uses_snapshot_transcript_after_restore(tmp_path):
    _, database_root, row = _write_task_files(tmp_path)
    row.update(
        database_path=str(database_root / "fixture" / "fixture_template.sqlite"),
        database_root=str(database_root),
        clean_up_sql=[],
    )
    expected_sql = "UPDATE inventory SET quantity = 7"
    evaluation_script = tmp_path / "evaluator.py"
    evaluation_script.write_text(
        """import argparse, json
parser = argparse.ArgumentParser()
parser.add_argument('--jsonl_file'); parser.add_argument('--output_file')
parser.add_argument('--mode'); parser.add_argument('--logging')
args = parser.parse_args()
row = json.loads(open(args.jsonl_file).readline())
assert row['pred_sqls'] == [\"UPDATE inventory SET quantity = 7\"]
json.dump({'status':'success','passed_test_cases':1,'total_test_cases':1},
          open(args.output_file,'w'))
""",
        encoding="utf-8",
    )
    sandbox_class = LiveSQLSandbox.with_config(
        LiveSQLSandboxConfig(
            tasks={"fixture-1": row},
            runtime_dir=tmp_path / "runtime",
            snapshot_dir=tmp_path / "snapshots",
            evaluation_script=evaluation_script,
        )
    )

    async def exercise():
        original = sandbox_class("livesqlbench::test::fixture-1")
        await original.start()
        await original.execute(
            LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7")
        )
        snapshot = await original.fork()
        restored = sandbox_class(
            "livesqlbench::test::fixture-1",
            env_id=snapshot.get_id(),
        )
        await restored.start()
        result = await restored.execute(CacheTestToolCall(""))
        await restored.stop()
        await snapshot.stop()
        await original.stop()
        return json.loads(result)

    assert asyncio.run(exercise())["passed"] is True


def test_get_knowledge_exposes_only_ids_listed_for_task(tmp_path):
    _, database_root, row = _write_task_files(tmp_path)
    row = dict(row)
    row.update(
        database_path=str(database_root / "fixture" / "fixture_template.sqlite"),
        database_root=str(database_root),
    )
    sandbox_class = LiveSQLSandbox.with_config(
        LiveSQLSandboxConfig(
            tasks={"fixture-1": row},
            runtime_dir=tmp_path / "runtime",
            snapshot_dir=tmp_path / "snapshots",
            evaluation_script=tmp_path / "not-installed.py",
        )
    )

    async def exercise():
        sandbox = sandbox_class("livesqlbench::test::fixture-1")
        await sandbox.start()
        result = await sandbox.execute(LiveSQLToolCall("get_knowledge"))
        await sandbox.stop()
        return json.loads(result)

    result = asyncio.run(exercise())

    assert [entry["id"] for entry in result["knowledge"]] == [1]


def test_environment_records_sql_arguments_and_call_duration(tmp_path, monkeypatch):
    jsonl_path, database_root, _ = _write_task_files(tmp_path)
    task = load_livesqlbench(jsonl_path, database_root)[0]
    configure_livesql_sandbox(
        {task["instance_id"]: task},
        runtime_dir=tmp_path / "runtime",
        snapshot_dir=tmp_path / "snapshots",
        evaluation_script=tmp_path / "not-installed.py",
    )
    monkeypatch.setenv("LIVESQL_CACHE_MODE", "off")
    clear_metrics()
    environment = LiveSQLEnvironment()
    environment.reset(task_json=json.dumps(task))

    async def exercise():
        try:
            await environment.execute_sql("SELECT quantity FROM inventory")
        finally:
            await environment.sandbox.stop()
            environment.started = False

    asyncio.run(exercise())
    call = metrics_snapshot()["calls"][0]

    assert call["tool_call"]["argument"] == "SELECT quantity FROM inventory"
    assert call["observation"] == (
        '{"ok": true, "columns": ["quantity"], "rows": [[2]], "truncated": false}'
    )
    assert call["seconds"] >= 0


def test_cached_evaluation_uses_standard_test_call(tmp_path, monkeypatch):
    jsonl_path, database_root, _ = _write_task_files(tmp_path)
    task = load_livesqlbench(jsonl_path, database_root)[0]
    configure_livesql_sandbox(
        {task["instance_id"]: task},
        runtime_dir=tmp_path / "runtime",
        snapshot_dir=tmp_path / "snapshots",
        evaluation_script=tmp_path / "not-installed.py",
    )
    monkeypatch.setenv("LIVESQL_CACHE_MODE", "on")
    environment = LiveSQLEnvironment()
    environment.reset(task_json=json.dumps(task))
    environment.history = [
        LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7"),
        LiveSQLToolCall("get_schema"),
    ]
    captured = {}

    class FakeExecutor:
        async def test(self, history):
            captured["history"] = history
            return json.dumps({"passed": True, "score": 1.0})

        async def close(self):
            return None

    environment.executor = FakeExecutor()
    environment.started = True

    assert asyncio.run(environment.get_reward()) == 1.0
    assert captured["history"] == environment.history


def test_environment_persists_rollout_traces_with_epoch_and_accuracy(tmp_path, monkeypatch):
    jsonl_path, database_root, _ = _write_task_files(tmp_path)
    task = load_livesqlbench(jsonl_path, database_root)[0]
    evaluation_script = tmp_path / "evaluator.py"
    evaluation_script.write_text(
        """import argparse, json
parser = argparse.ArgumentParser()
parser.add_argument('--jsonl_file'); parser.add_argument('--output_file')
parser.add_argument('--mode'); parser.add_argument('--logging')
args = parser.parse_args()
row = json.loads(open(args.jsonl_file).readline())
assert row['pred_sqls'] == ['UPDATE inventory SET quantity = 7']
json.dump({'status':'success','passed_test_cases':1,'total_test_cases':1},
          open(args.output_file,'w'))
""",
        encoding="utf-8",
    )
    trace_path = tmp_path / "rollouts.jsonl"
    configure_livesql_sandbox(
        {task["instance_id"]: task},
        runtime_dir=tmp_path / "runtime",
        snapshot_dir=tmp_path / "snapshots",
        evaluation_script=evaluation_script,
        trace_path=trace_path,
        seed=2026,
        max_tool_calls=2,
    )
    monkeypatch.setenv("LIVESQL_CACHE_MODE", "off")
    clear_metrics()
    set_current_epoch(3)
    environment = LiveSQLEnvironment()
    environment.reset(task_json=json.dumps(task), task_order=4)

    async def exercise():
        await environment.execute_sql("UPDATE inventory SET quantity = 7")
        return await environment.get_reward()

    assert asyncio.run(exercise()) == 1
    rollout = json.loads(trace_path.read_text(encoding="utf-8").strip())
    metrics = metrics_snapshot()

    assert rollout["rollout_id"] == "epoch-003:fixture-1:000"
    assert rollout["epoch"] == 3
    assert rollout["task_order"] == 4
    assert rollout["seed"] == 2026
    assert rollout["passed"] is True
    assert rollout["calls"][0]["tool_call"]["argument"] == (
        "UPDATE inventory SET quantity = 7"
    )
    assert metrics["resources"]


def test_missing_sql_is_not_reported_as_evaluator_failure(tmp_path, monkeypatch):
    jsonl_path, database_root, _ = _write_task_files(tmp_path)
    task = load_livesqlbench(jsonl_path, database_root)[0]
    configure_livesql_sandbox(
        {task["instance_id"]: task},
        runtime_dir=tmp_path / "runtime",
        snapshot_dir=tmp_path / "snapshots",
        evaluation_script=tmp_path / "not-installed.py",
    )
    monkeypatch.setenv("LIVESQL_CACHE_MODE", "off")
    clear_metrics()
    environment = LiveSQLEnvironment()
    environment.reset(task_json=json.dumps(task))

    reward = asyncio.run(environment.get_reward())
    rollout = metrics_snapshot()["rollouts"][0]

    assert reward == 0
    assert rollout["no_sql_submission"] is True
    assert rollout["no_tool_calls"] is True
    assert rollout["evaluation_failed"] is False


def test_official_evaluator_receives_sql_history_and_isolated_database(tmp_path, monkeypatch):
    jsonl_path, database_root, row = _write_task_files(tmp_path)
    task = load_livesqlbench(jsonl_path, database_root)[0]
    monkeypatch.setenv("LIVESQL_TEST_SECRET", "must-not-reach-evaluator")
    script = tmp_path / "fake_evaluator.py"
    script.write_text(
        """import argparse, json, os, sqlite3
parser = argparse.ArgumentParser()
parser.add_argument('--jsonl_file'); parser.add_argument('--output_file')
parser.add_argument('--mode'); parser.add_argument('--logging')
args = parser.parse_args()
row = json.loads(open(args.jsonl_file).readline())
assert row['pred_sqls'] == ["UPDATE inventory SET quantity = 7"]
assert 'LIVESQL_TEST_SECRET' not in os.environ
db = sqlite3.connect(os.environ['EPHEMERAL_DB_PATH'])
assert db.execute('select quantity from inventory').fetchone()[0] == 2
json.dump({'status':'success','passed_test_cases':1,'total_test_cases':1},
          open(args.output_file,'w'))
""",
        encoding="utf-8",
    )
    sandbox_class = LiveSQLSandbox.with_config(
        LiveSQLSandboxConfig(
            tasks={task["instance_id"]: task},
            runtime_dir=tmp_path / "runtime",
            snapshot_dir=tmp_path / "snapshots",
            evaluation_script=script,
        )
    )

    async def exercise():
        sandbox = sandbox_class("livesqlbench::test::fixture-1")
        await sandbox.start()
        await sandbox.execute(
            LiveSQLToolCall("execute_sql", "UPDATE inventory SET quantity = 7")
        )
        await sandbox.execute(
            LiveSQLToolCall("execute_sql", "UPDATE inventory SET missing_column = 7")
        )
        result = await sandbox.execute(CacheTestToolCall(""))
        await sandbox.stop()
        return json.loads(result)

    result = asyncio.run(exercise())

    assert result["passed"] is True
    assert result["score"] == 1
