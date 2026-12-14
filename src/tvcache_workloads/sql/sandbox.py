"""Isolated SQLite execution and official LiveSQLBench evaluation."""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tvclient.sandbox import Sandbox
from tvclient.tool_call import TestToolCall, ToolCall

from .tool_call import LiveSQLToolCall

SNAPSHOT_PREFIX = "lsb-snap:"
_LIVE_SANDBOX_LOCK = threading.Lock()
_LIVE_SANDBOX_PATHS: set[Path] = set()
_PEAK_LIVE_SANDBOXES = 0


def live_sandbox_resources() -> dict[str, int]:
    with _LIVE_SANDBOX_LOCK:
        live_bytes = sum(
            path.stat().st_size for path in _LIVE_SANDBOX_PATHS if path.is_file()
        )
        return {
            "active_live_sandboxes": len(_LIVE_SANDBOX_PATHS),
            "peak_live_sandboxes": _PEAK_LIVE_SANDBOXES,
            "live_sandbox_database_bytes": live_bytes,
        }


@dataclass(frozen=True)
class LiveSQLSandboxConfig:
    tasks: dict[str, dict[str, Any]]
    runtime_dir: Path
    snapshot_dir: Path
    evaluation_script: Path
    evaluation_timeout_seconds: float = 120.0
    query_timeout_seconds: float = 30.0
    max_result_rows: int = 500


class LiveSQLSandbox(Sandbox):
    """Local, per-rollout SQLite sandbox for LiveSQLBench tasks."""

    _config: LiveSQLSandboxConfig

    @classmethod
    def with_config(cls, config: LiveSQLSandboxConfig):
        return type(f"Configured{cls.__name__}", (cls,), {"_config": config})

    def __init__(self, task_name: str, env_id: str | None = None):
        super().__init__(task_name, env_id)
        if not hasattr(type(self), "_config"):
            raise RuntimeError("Configure LiveSQLSandbox with with_config() first")
        self.config = type(self)._config
        self.task_id = task_name.rsplit("::", 1)[-1]
        try:
            self.task = self.config.tasks[self.task_id]
        except KeyError as error:
            raise KeyError(f"No LiveSQLBench task configured for {self.task_id!r}") from error
        self.connection: sqlite3.Connection | None = None
        self.database_path: Path | None = None
        self.metadata_path: Path | None = None
        self._registered_live = False

    async def start(self) -> None:
        if self.connection is not None:
            raise RuntimeError("LiveSQL sandbox is already running")
        self.config.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.config.snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_handle = self.env_id
        if snapshot_handle is not None:
            source_snapshot = self._snapshot_path(snapshot_handle)
            if not source_snapshot.is_file():
                raise FileNotFoundError(f"LiveSQL snapshot not found: {snapshot_handle}")
            self.database_path = self.config.runtime_dir / f"{uuid.uuid4().hex}.sqlite"
            shutil.copy2(source_snapshot, self.database_path)
            source_metadata = self._metadata_path(snapshot_handle)
            if not source_metadata.is_file():
                raise FileNotFoundError(f"LiveSQL snapshot metadata not found: {snapshot_handle}")
            self.metadata_path = self._live_metadata_path(self.database_path)
            shutil.copy2(source_metadata, self.metadata_path)
        else:
            self.database_path = self.config.runtime_dir / f"{uuid.uuid4().hex}.sqlite"
            shutil.copy2(self.task["database_path"], self.database_path)
            self.metadata_path = self._live_metadata_path(self.database_path)
            self._write_metadata({"sql_calls": []})

        self.connection = sqlite3.connect(
            self.database_path,
            timeout=self.config.query_timeout_seconds,
        )
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode = DELETE")
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute(
            f"PRAGMA busy_timeout = {int(self.config.query_timeout_seconds * 1000)}"
        )
        if snapshot_handle is None:
            for statement in self.task["preprocess_sql"]:
                self._run_sql(statement, record=False)
        self.env_id = f"lsb-live:{uuid.uuid4().hex}"
        global _PEAK_LIVE_SANDBOXES
        with _LIVE_SANDBOX_LOCK:
            _LIVE_SANDBOX_PATHS.add(self.database_path)
            _PEAK_LIVE_SANDBOXES = max(
                _PEAK_LIVE_SANDBOXES, len(_LIVE_SANDBOX_PATHS)
            )
            self._registered_live = True

    async def fork(self) -> "LiveSQLSandbox":
        if self.connection is None or self.database_path is None:
            raise RuntimeError("Cannot snapshot a LiveSQL sandbox that is not running")
        snapshot_id = uuid.uuid4().hex
        snapshot_path = self._snapshot_path(f"{SNAPSHOT_PREFIX}{snapshot_id}")
        target = sqlite3.connect(snapshot_path)
        try:
            self.connection.backup(target)
        finally:
            target.close()
        shutil.copy2(self.metadata_path, self._metadata_path(f"{SNAPSHOT_PREFIX}{snapshot_id}"))
        return type(self)(task_name=self.task_name, env_id=f"{SNAPSHOT_PREFIX}{snapshot_id}")

    async def execute(self, tool_call: ToolCall) -> str:
        if self.connection is None:
            raise RuntimeError("LiveSQL sandbox is not running")
        if isinstance(tool_call, TestToolCall):
            return self._run_official_evaluator()
        if not isinstance(tool_call, LiveSQLToolCall):
            raise TypeError(f"Unsupported LiveSQL tool call: {type(tool_call).__name__}")

        try:
            if tool_call.operation == "execute_sql":
                return self._run_sql(tool_call.argument, record=True)
            if tool_call.operation == "get_schema":
                return self._get_schema()
            return self._get_knowledge()
        except (OSError, sqlite3.Error, ValueError, json.JSONDecodeError) as error:
            return f"Failed to execute LiveSQL {tool_call.operation}: {error}"

    async def stop(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self._registered_live and self.database_path is not None:
            with _LIVE_SANDBOX_LOCK:
                _LIVE_SANDBOX_PATHS.discard(self.database_path)
                self._registered_live = False
        if self.env_id and self.env_id.startswith(SNAPSHOT_PREFIX):
            self._snapshot_path(self.env_id).unlink(missing_ok=True)
            self._metadata_path(self.env_id).unlink(missing_ok=True)
        if self.database_path is not None:
            self.database_path.unlink(missing_ok=True)
            self._live_metadata_path(self.database_path).unlink(missing_ok=True)
            self.database_path = None

    async def state_digest(self) -> dict:
        if self.connection is None:
            raise RuntimeError("Cannot digest a LiveSQL sandbox that is not running")
        state = self._logical_database_state()
        return {
            "components": {
                "sqlite_database": {
                    "hash": hashlib.sha256(
                        json.dumps(
                            state, sort_keys=True, ensure_ascii=False
                        ).encode("utf-8")
                    ).hexdigest(),
                    "strict": True,
                },
                "sql_transcript": {
                    "hash": hashlib.sha256(
                        json.dumps(
                            self._read_metadata()["sql_calls"],
                            ensure_ascii=False,
                        ).encode("utf-8")
                    ).hexdigest(),
                    "strict": True,
                },
            }
        }

    def _logical_database_state(self) -> dict[str, Any]:
        objects = self.connection.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        tables = self.connection.execute("PRAGMA table_list").fetchall()
        table_states = []
        for table_info in tables:
            schema, name, table_type, _, without_rowid, _ = table_info
            if schema != "main" or table_type != "table":
                continue
            quoted_name = '"' + name.replace('"', '""') + '"'
            columns = [
                row[1]
                for row in self.connection.execute(
                    f"PRAGMA table_xinfo({quoted_name})"
                )
            ]
            rowid_column = next(
                (
                    candidate
                    for candidate in ("_rowid_", "rowid", "oid")
                    if candidate not in columns
                ),
                None,
            )
            projection = (
                f"{rowid_column}, *" if not without_rowid and rowid_column else "*"
            )
            rows = [
                [self._json_value(value) for value in row]
                for row in self.connection.execute(
                    f"SELECT {projection} FROM {quoted_name}"
                )
            ]
            rows.sort(
                key=lambda row: json.dumps(row, sort_keys=True, ensure_ascii=False)
            )
            table_states.append({"name": name, "columns": columns, "rows": rows})
        return {
            "schema": [tuple(row) for row in objects],
            "tables": sorted(table_states, key=lambda table: table["name"]),
        }

    def _snapshot_path(self, handle: str) -> Path:
        if not handle.startswith(SNAPSHOT_PREFIX):
            raise ValueError(f"Expected a LiveSQL snapshot handle, got {handle!r}")
        snapshot_id = handle.removeprefix(SNAPSHOT_PREFIX)
        if not snapshot_id.isalnum():
            raise ValueError(f"Invalid LiveSQL snapshot handle: {handle!r}")
        return self.config.snapshot_dir / f"{snapshot_id}.sqlite"

    def _metadata_path(self, handle: str) -> Path:
        return self._snapshot_path(handle).with_suffix(".json")

    @staticmethod
    def _live_metadata_path(database_path: Path) -> Path:
        return database_path.with_suffix(".json")

    def _write_metadata(self, metadata: dict[str, Any]) -> None:
        temporary_path = self.metadata_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(metadata), encoding="utf-8")
        temporary_path.replace(self.metadata_path)

    def _read_metadata(self) -> dict[str, Any]:
        if self.metadata_path is None:
            raise RuntimeError("LiveSQL sandbox metadata is unavailable")
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _run_sql(self, sql: str, *, record: bool) -> str:
        if not sql.strip():
            raise ValueError("SQL query must not be empty")
        statements = self._split_statements(sql)
        if not statements:
            raise ValueError("SQL query contains no statements")
        result: dict[str, Any] = {"ok": True, "statements_executed": len(statements)}
        for statement in statements:
            cursor = self.connection.execute(statement)
            if cursor.description:
                columns = [column[0] for column in cursor.description]
                rows = cursor.fetchmany(self.config.max_result_rows + 1)
                truncated = len(rows) > self.config.max_result_rows
                rows = rows[: self.config.max_result_rows]
                result = {
                    "ok": True,
                    "columns": columns,
                    "rows": [[self._json_value(value) for value in row] for row in rows],
                    "truncated": truncated,
                }
            else:
                self.connection.commit()
                result = {
                    "ok": True,
                    "rows_affected": max(cursor.rowcount, 0),
                    "statements_executed": len(statements),
                }
            cursor.close()
        if record:
            metadata = self._read_metadata()
            metadata["sql_calls"].append(sql)
            self._write_metadata(metadata)
        return json.dumps(result, ensure_ascii=False)

    @staticmethod
    def _split_statements(sql: str) -> list[str]:
        statements = []
        current = ""
        for character in sql:
            current += character
            if character == ";" and sqlite3.complete_statement(current):
                if current.strip(" ;\n\r\t"):
                    statements.append(current.strip())
                current = ""
        if current.strip():
            if not sqlite3.complete_statement(current + ";"):
                raise ValueError("SQL input contains an unterminated statement")
            statements.append(current.strip())
        return statements

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, bytes):
            return {"bytes_hex": value.hex()}
        return value

    def _get_schema(self) -> str:
        database = self.task["selected_database"]
        database_dir = Path(self.task["database_root"]) / database
        schema_path = database_dir / f"{database}_schema.txt"
        meanings_path = database_dir / f"{database}_column_meaning_base.json"
        schema = schema_path.read_text(encoding="utf-8")
        meanings = json.loads(meanings_path.read_text(encoding="utf-8"))
        return json.dumps(
            {"schema": schema, "column_meanings": meanings},
            ensure_ascii=False,
        )

    def _get_knowledge(self) -> str:
        database = self.task["selected_database"]
        knowledge_path = (
            Path(self.task["database_root"]) / database / f"{database}_kb.jsonl"
        )
        requested_ids = set(self.task["external_knowledge"])
        if not requested_ids:
            return json.dumps({"knowledge": []})
        if not knowledge_path.is_file():
            raise FileNotFoundError(f"Task knowledge file not found: {knowledge_path}")
        knowledge_by_id = {}
        with knowledge_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if line.strip():
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid knowledge JSON on line {line_number}: {error}"
                        ) from error
                    if entry.get("id") in requested_ids:
                        knowledge_by_id[entry["id"]] = entry
        missing_ids = requested_ids - knowledge_by_id.keys()
        if missing_ids:
            raise ValueError(f"Knowledge IDs not found for task: {sorted(missing_ids)}")
        return json.dumps(
            {
                "knowledge": [
                    knowledge_by_id[knowledge_id]
                    for knowledge_id in self.task["external_knowledge"]
                ]
            },
            ensure_ascii=False,
        )

    def _run_official_evaluator(self) -> str:
        script = self.config.evaluation_script.resolve()
        if not script.is_file():
            raise FileNotFoundError(
                f"Official LiveSQLBench evaluator not found: {script}. "
                "Set the mini_dev evaluation script path."
            )
        database = self.task["selected_database"]
        with tempfile.TemporaryDirectory(prefix="livesqlbench-eval-") as temporary_dir:
            database_dir = Path(temporary_dir) / database
            database_dir.mkdir()
            template_path = database_dir / f"{database}_template.sqlite"
            ephemeral_path = database_dir / f"{database}_ephemeral_tvcache.sqlite"
            shutil.copy2(self.task["database_path"], template_path)
            shutil.copy2(self.task["database_path"], ephemeral_path)
            row = dict(self.task)
            row["clean_up_sql"] = self.task["clean_up_sql"]
            row["pred_sqls"] = self._read_metadata()["sql_calls"]
            input_path = Path(temporary_dir) / "task.jsonl"
            output_path = Path(temporary_dir) / "result.json"
            input_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            environment = {
                "PATH": os.environ.get("PATH", ""),
                "TMPDIR": os.environ.get("TMPDIR", temporary_dir),
                "EPHEMERAL_DB_PATH": str(ephemeral_path),
            }
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--jsonl_file",
                    str(input_path),
                    "--output_file",
                    str(output_path),
                    "--mode",
                    "pred",
                    "--logging",
                    "false",
                ],
                cwd=script.parent,
                env=environment,
                capture_output=True,
                text=True,
                timeout=self.config.evaluation_timeout_seconds,
                check=False,
            )
            if completed.returncode != 0 or not output_path.is_file():
                detail = (completed.stderr or completed.stdout).strip()
                raise RuntimeError(
                    f"Official evaluator failed (exit {completed.returncode}): {detail[-2000:]}"
                )
            result = json.loads(output_path.read_text(encoding="utf-8"))
            total = result.get("total_test_cases", 0)
            passed = result.get("passed_test_cases", 0)
            score = (
                passed / total
                if total
                else float(result.get("status") == "success")
            )
            return json.dumps(
                {
                    "passed": result.get("status") == "success",
                    "score": score,
                    "passed_test_cases": passed,
                    "total_test_cases": total,
                    "error_message": result.get("error_message", ""),
                },
                ensure_ascii=False,
            )
