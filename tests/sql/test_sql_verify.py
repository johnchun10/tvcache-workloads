"""The SQL tvverify adapter and SQLiteSandbox.equals(); no cache server needed."""

import asyncio
import json

import pytest

pytest.importorskip("tvverify")

from tvcache_workloads.sql import SQLSandboxConfig, SQLiteSandbox, balance_call, send_payment_call
from tvcache_workloads.sql.verify import SmallBankAdapter, parse_sql_output


def run(coroutine):
    return asyncio.run(coroutine)


@pytest.fixture
def Sandbox(tmp_path):
    return SQLiteSandbox.with_config(
        SQLSandboxConfig(database_dir=tmp_path, simulated_sql_latency_seconds=0)
    )


def test_equals_follows_the_rows(Sandbox):
    async def go():
        a, b = Sandbox(task_name="t"), Sandbox(task_name="t")
        await a.start()
        await b.start()
        try:
            assert await a.equals(b)
            await a.execute(balance_call(1))
            assert await a.equals(b), "a read leaves the state unchanged"
            await a.execute(send_payment_call(1, 2, 100))
            assert not await a.equals(b)
            await b.execute(send_payment_call(1, 2, 100))
            assert await a.equals(b)
        finally:
            await a.stop()
            await b.stop()

    run(go())


def test_adapter_loads_the_smallbank_trace():
    adapter = SmallBankAdapter()
    [task] = adapter.tasks()
    paths = adapter.scripted_paths(task.task_id)
    assert paths and all(paths)
    key = paths[0][0].serialize()
    assert adapter.tool_call_from_key(key).serialize() == key
    assert adapter.tool_class(key) in ("sql:read", "sql:write")


def test_select_results_compare_as_result_sets():
    adapter = SmallBankAdapter()
    key = json.dumps({"tool": "sql", "query": "SELECT a, b FROM t", "params": [], "mode": "read",
                      "expected_rowcount": None})
    compare = adapter.comparator_for(key).compare

    def out(columns, rows):
        return json.dumps({"columns": columns, "rows": rows}, sort_keys=True)

    assert compare(out(["a", "b"], [[1, 2], [3, 4]]), out(["a", "b"], [[3, 4], [1, 2]]), key=key).equal
    assert not compare(out(["a", "b"], [[1, 2]]), out(["a", "c"], [[1, 2]]), key=key).equal
    assert not compare(out(["a", "b"], [[1, 2]]), out(["a", "b"], [[1, 2], [1, 2]]), key=key).equal
    assert parse_sql_output('{"rowcount": 2}')[0] == "raw"
