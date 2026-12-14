"""Plugs the SQL workload into tvverify, TVCache's correctness framework.

    uv sync --group verify
    uv run python -m tvverify check --adapter tvcache_workloads.sql.verify:SmallBankAdapter

Needs nothing else running: the sandbox is a local SQLite file and tvverify
starts its own cache server. Databases go to TVCACHE_SQL_DATABASE_DIR (default:
a per-user directory under the system temp dir).

Rollouts are the saved traces in sql/traces/ (one task per trace file). State
comparison is SQLiteSandbox.equals(): same rows in every table. Outputs are
compared as SQL result sets, so row order matters only under a top-level
ORDER BY and floats are rounded.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from tvclient import TestToolCall, ToolCall
from tvverify.adapters.base import TaskSpec, WorkloadAdapter
from tvverify.compare.base import Comparator
from tvverify.compare.semantic import SqlResultSetComparator

from tvcache_workloads.sql.runner import load_trace_file
from tvcache_workloads.sql.sandbox import SQLiteSandbox
from tvcache_workloads.sql.tool_call import SQLToolCall

TRACES_DIR = Path(__file__).resolve().parents[3] / "sql" / "traces"
COLUMNS = "__columns__"


def parse_sql_output(output: str) -> Tuple[str, Any]:
    """SQLiteSandbox output -> (kind, payload) for SqlResultSetComparator.

    A SELECT's {"columns": [...], "rows": [...]} becomes its rows plus one
    header row naming the columns, so a renamed or reordered column still
    differs. Write results ({"rowcount": n}) and errors compare exactly."""
    try:
        data = json.loads(output)
    except (ValueError, TypeError):
        return ("raw", output)
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        header = (COLUMNS, *data.get("columns", []))
        return ("rows", [header] + [tuple(row) for row in data["rows"]])
    return ("raw", output)


class SmallBankAdapter(WorkloadAdapter):
    name = "sql"
    sandbox_class = SQLiteSandbox
    tool_call_class = SQLToolCall

    def __init__(self, traces_dir: Path = TRACES_DIR):
        self._paths: Dict[str, List[List[SQLToolCall]]] = {}
        for path in sorted(Path(traces_dir).glob("*.json")):
            trace = load_trace_file(path)
            self._paths[trace["task"]] = [
                [SQLToolCall.from_dict(call) for call in rollout["calls"]]
                for rollout in trace["rollouts"]
            ]

    def tool_call_from_key(self, key: str) -> ToolCall:
        if self.is_test_key(key):
            return TestToolCall("")
        return SQLToolCall.from_dict(json.loads(key))

    def tasks(self) -> Sequence[TaskSpec]:
        return [TaskSpec(task_id) for task_id in self._paths]

    def scripted_paths(self, task_id: str) -> List[List[ToolCall]]:
        return [list(path) for path in self._paths.get(task_id, [])]

    def tool_class(self, key: str) -> str:
        if self.is_test_key(key):
            return "test"
        return "sql:" + self.tool_call_from_key(key).mode

    def comparator_for(self, key: str) -> Comparator:
        if self.is_test_key(key):
            return super().comparator_for(key)
        return SqlResultSetComparator(
            parse=parse_sql_output, query_of_key=lambda k: json.loads(k)["query"]
        )
