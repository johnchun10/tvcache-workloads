"""Loading and validation for LiveSQLBench-Base-Lite-SQLite tasks."""

import json
from pathlib import Path
from typing import Any


class LiveSQLBenchDataError(ValueError):
    """The supplied benchmark data is incomplete or malformed."""


def _sql_list(row: dict[str, Any], field: str, *, aliases: tuple[str, ...] = ()) -> list[str]:
    value = row.get(field)
    if value is None:
        for alias in aliases:
            if row.get(alias) is not None:
                value = row[alias]
                break
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise LiveSQLBenchDataError(f"{field} must be a SQL string or a list of SQL strings")


def _database_file(database_root: Path, database: str) -> Path:
    database_dir = database_root / database
    candidates = (
        database_dir / f"{database}_template.sqlite",
        database_dir / f"{database}.sqlite",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise LiveSQLBenchDataError(
        f"SQLite database for {database!r} not found; expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise LiveSQLBenchDataError(
                    f"Invalid JSON on line {line_number} of {path}: {error}"
                ) from error
            if not isinstance(row, dict):
                raise LiveSQLBenchDataError(f"Line {line_number} of {path} must be a JSON object")
            rows.append(row)
    return rows


def load_livesqlbench(
    jsonl_path: str | Path,
    database_root: str | Path,
    *,
    gold_jsonl_path: str | Path | None = None,
    categories: set[str] | None = None,
    task_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load prompt rows and optionally merge the separately shared GT file.

    The public HF JSONL contains prompts and task metadata. The separate GT
    package contains `sol_sql`, `test_cases`, and task-specific knowledge IDs.
    Their rows are joined by `instance_id`; the authored `query` is never changed.
    """
    jsonl_path = Path(jsonl_path)
    database_root = Path(database_root)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if task_ids is not None and not task_ids:
        raise ValueError("task_ids must not be empty")
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"LiveSQLBench JSONL file not found: {jsonl_path}")
    if not database_root.is_dir():
        raise FileNotFoundError(f"LiveSQLBench database directory not found: {database_root}")

    base_rows = _read_jsonl(jsonl_path)
    gold_rows = None
    if gold_jsonl_path is not None:
        gold_path = Path(gold_jsonl_path)
        if not gold_path.is_file():
            raise FileNotFoundError(f"LiveSQLBench GT JSONL file not found: {gold_path}")
        gold_rows = _read_jsonl(gold_path)
        gold_by_id = {}
        for gold_row in gold_rows:
            instance_id = gold_row.get("instance_id")
            if not instance_id:
                raise LiveSQLBenchDataError(f"GT row in {gold_path} is missing instance_id")
            if instance_id in gold_by_id:
                raise LiveSQLBenchDataError(f"Duplicate GT instance_id: {instance_id}")
            gold_by_id[instance_id] = gold_row

        base_ids = [row.get("instance_id") for row in base_rows]
        if len(set(base_ids)) != len(base_ids):
            raise LiveSQLBenchDataError(f"Duplicate instance_id in public dataset: {jsonl_path}")
        missing_gold = sorted(set(base_ids) - set(gold_by_id))
        extra_gold = sorted(set(gold_by_id) - set(base_ids))
        if missing_gold or extra_gold:
            raise LiveSQLBenchDataError(
                f"GT file {gold_path} does not match the public dataset: "
                f"{len(missing_gold)} missing task(s) {missing_gold[:5]}, "
                f"{len(extra_gold)} extra task(s) {extra_gold[:5]}"
            )

    rows = []
    seen_ids = set()
    matched_task_ids = set()
    for row in base_rows:
        instance_id = row.get("instance_id")
        database = row.get("selected_database")
        query = row.get("query")
        category = row.get("category")
        if not instance_id or not database or not isinstance(query, str) or not query.strip():
            raise LiveSQLBenchDataError(
                f"Task row must include instance_id, selected_database, and query: {instance_id!r}"
            )
        if not isinstance(category, str):
            raise LiveSQLBenchDataError(f"Task {instance_id!r} is missing a string category")
        if instance_id in seen_ids:
            raise LiveSQLBenchDataError(f"Duplicate instance_id: {instance_id}")
        seen_ids.add(instance_id)
        if categories is not None and category not in categories:
            continue
        if task_ids is not None and str(instance_id) not in task_ids:
            continue
        if limit is not None and len(rows) >= limit:
            continue
        matched_task_ids.add(str(instance_id))

        if gold_rows is not None:
            gold_row = gold_by_id[instance_id]
            row = {
                **row,
                **{
                    key: gold_row[key]
                    for key in ("sol_sql", "test_cases", "external_knowledge")
                    if key in gold_row
                },
            }

        solutions = _sql_list(row, "sol_sql")
        if not solutions:
            raise LiveSQLBenchDataError(
                f"Task {instance_id!r} has no sol_sql. Public data does not contain gold "
                "answers; provide the official GT JSONL with --gold-dataset."
            )
        test_cases = row.get("test_cases")
        if not isinstance(test_cases, list) or not all(
            isinstance(test_case, str) for test_case in test_cases
        ):
            raise LiveSQLBenchDataError(
                f"Task {instance_id!r} test_cases must be a list of strings"
            )
        external_knowledge = row.get("external_knowledge", [])
        if not isinstance(external_knowledge, list) or not all(
            isinstance(knowledge_id, int) for knowledge_id in external_knowledge
        ):
            raise LiveSQLBenchDataError(
                f"Task {instance_id!r} external_knowledge must be a list of IDs"
            )
        if not isinstance(row.get("preprocess_sql", []), (str, list)):
            raise LiveSQLBenchDataError(
                f"Task {instance_id!r} preprocess_sql must be a SQL string or list"
            )

        task = dict(row)
        task["instance_id"] = str(instance_id)
        task["selected_database"] = str(database)
        task["preprocess_sql"] = _sql_list(row, "preprocess_sql")
        task["clean_up_sql"] = _sql_list(
            row, "clean_up_sql", aliases=("clean_up_sqls",)
        )
        task["sol_sql"] = solutions
        task["test_cases"] = test_cases
        task["external_knowledge"] = external_knowledge
        task["database_path"] = str(_database_file(database_root, str(database)))
        task["database_root"] = str(database_root)
        rows.append(task)

    if not rows:
        category_text = f" in categories {sorted(categories)}" if categories else ""
        raise LiveSQLBenchDataError(f"No valid LiveSQLBench tasks found{category_text}")
    if task_ids is not None:
        missing_task_ids = sorted(task_ids - matched_task_ids)
        if missing_task_ids:
            raise LiveSQLBenchDataError(
                f"Requested task IDs are missing or outside the selected categories: "
                f"{missing_task_ids[:5]}"
            )
    return rows


def task_prompt(query: str) -> list[dict[str, str]]:
    """Build the agent messages while preserving the benchmark's query verbatim."""
    return [
        {
            "role": "system",
            "content": (
                "You are a database assistant working with a private SQLite database. "
                "Use get_schema to inspect its schema and column meanings, and "
                "get_knowledge to inspect the benchmark's external knowledge when useful. "
                "Use execute_sql to answer the user's request. For management tasks, "
                "perform the requested state changes and verify them with SQL. "
                "Do not claim a change succeeded unless SQLite confirms it. "
                "Finish with a concise response; do not reveal hidden evaluation data."
            ),
        },
        {"role": "user", "content": query},
    ]
