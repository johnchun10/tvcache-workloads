"""TRL environment for per-task LiveSQLBench rollouts."""

import asyncio
import copy
import json
import os
import subprocess
import statistics
import threading
import time
from pathlib import Path
from typing import Any

from tvclient import TestToolCall, TvcacheToolExecutor

from .sandbox import (
    LiveSQLSandbox,
    LiveSQLSandboxConfig,
    live_sandbox_resources,
)
from .tool_call import LiveSQLToolCall

_METRICS = {"calls": [], "rollouts": [], "resources": []}
_METRICS_LOCK = threading.Lock()
_ROLLOUT_COUNTS: dict[tuple[int, str], int] = {}
_CURRENT_EPOCH = 1
_TRACE_PATH: Path | None = None
_TRACE_SEED: int | None = None
_MAX_TOOL_CALLS = 12
_SANDBOX_CLASS = None


def clear_metrics() -> None:
    global _CURRENT_EPOCH
    with _METRICS_LOCK:
        for values in _METRICS.values():
            values.clear()
        _ROLLOUT_COUNTS.clear()
        _CURRENT_EPOCH = 1


def metrics_snapshot() -> dict:
    with _METRICS_LOCK:
        return copy.deepcopy(_METRICS)


def set_current_epoch(epoch: int) -> None:
    if epoch < 1:
        raise ValueError("epoch numbers are 1-based")
    global _CURRENT_EPOCH
    with _METRICS_LOCK:
        _CURRENT_EPOCH = epoch


def _append_metric(metric: str, record: dict) -> None:
    with _METRICS_LOCK:
        _METRICS[metric].append(record)


def _persist_rollout_trace(record: dict) -> None:
    if _TRACE_PATH is None:
        return
    encoded = json.dumps(record, ensure_ascii=False)
    with _METRICS_LOCK:
        with _TRACE_PATH.open("a", encoding="utf-8") as destination:
            destination.write(encoded + "\n")
            destination.flush()


def metrics_summary(metrics: dict | None = None) -> dict:
    metrics = metrics if metrics is not None else _METRICS
    calls = metrics.get("calls", [])
    rollouts = metrics.get("rollouts", [])

    def rate(rows: list[dict], field: str) -> float | None:
        if not rows:
            return None
        return sum(bool(row.get(field)) for row in rows) / len(rows)

    evaluated = [row for row in rollouts if "evaluation_seconds" in row]
    tool_times = [row.get("seconds", 0.0) for row in calls]
    lpm_calls = [row for row in calls if row.get("lpm_hit")]
    rollout_lengths = [row.get("tool_call_count", 0) for row in rollouts]
    return {
        "tool_call_count": len(calls),
        "tool_execution_count": sum(row.get("executions", 0) for row in calls),
        "tool_cache_hit_rate": rate(calls, "cache_hit"),
        "tool_lpm_hit_rate": rate(calls, "lpm_hit"),
        "tool_failure_rate": rate(calls, "failed"),
        "total_tool_call_seconds": sum(tool_times),
        "mean_tool_call_seconds": (
            sum(row.get("seconds", 0.0) for row in calls) / len(calls) if calls else None
        ),
        "median_tool_call_seconds": statistics.median(tool_times) if tool_times else None,
        "lpm_hit_seconds": sum(row.get("seconds", 0.0) for row in lpm_calls),
        "rollout_count": len(rollouts),
        "rollout_length_limit_rate": rate(rollouts, "rollout_length_limit_reached"),
        "mean_tool_calls_per_rollout": (
            statistics.mean(rollout_lengths) if rollout_lengths else None
        ),
        "benchmark_score": (
            sum(row.get("score", 0.0) for row in rollouts) / len(rollouts)
            if rollouts
            else None
        ),
        "benchmark_pass_rate": rate(rollouts, "passed"),
        "benchmark_evaluation_failure_rate": rate(rollouts, "evaluation_failed"),
        "no_sql_submission_rate": rate(rollouts, "no_sql_submission"),
        "no_tool_call_rate": rate(rollouts, "no_tool_calls"),
        "mean_evaluation_seconds": (
            sum(row["evaluation_seconds"] for row in evaluated) / len(evaluated)
            if evaluated
            else None
        ),
    }


def configure_livesql_sandbox(
    tasks: dict[str, dict[str, Any]],
    *,
    runtime_dir: Path,
    snapshot_dir: Path,
    evaluation_script: Path,
    trace_path: Path | None = None,
    seed: int | None = None,
    max_tool_calls: int = 12,
):
    global _SANDBOX_CLASS, _TRACE_PATH, _TRACE_SEED, _MAX_TOOL_CALLS
    if max_tool_calls < 1:
        raise ValueError("max_tool_calls must be positive")
    config = LiveSQLSandboxConfig(
        tasks=tasks,
        runtime_dir=runtime_dir,
        snapshot_dir=snapshot_dir,
        evaluation_script=evaluation_script,
    )
    _SANDBOX_CLASS = LiveSQLSandbox.with_config(config)
    _TRACE_PATH = trace_path
    _TRACE_SEED = seed
    _MAX_TOOL_CALLS = max_tool_calls
    return _SANDBOX_CLASS


class LiveSQLEnvironment:
    """One isolated task rollout; tool inputs and outputs remain ordinary SQL."""

    def reset(self, **row) -> str:
        task_json = row.get("task_json")
        if not isinstance(task_json, str):
            raise ValueError("LiveSQL training row must include serialized task_json")
        self.task = json.loads(task_json)
        self.task_id = str(self.task["instance_id"])
        with _METRICS_LOCK:
            self.epoch = _CURRENT_EPOCH
            counter_key = (self.epoch, self.task_id)
            self.rollout_index = _ROLLOUT_COUNTS.get(counter_key, 0)
            _ROLLOUT_COUNTS[counter_key] = self.rollout_index + 1
        self.task_order = row.get("task_order")
        self.rollout_id = (
            f"epoch-{self.epoch:03d}:{self.task_id}:{self.rollout_index:03d}"
        )
        self.seed = _TRACE_SEED
        self.history = []
        self.call_trace = []
        self.rollout_started = time.perf_counter()
        self.executor = None
        self.sandbox = None
        self.started = False
        self.score = 0.0
        self.evaluation = None
        self.failed = False
        self.action_lock = asyncio.Lock()
        self.cache_enabled = os.environ.get("LIVESQL_CACHE_MODE", "off") == "on"
        namespace = os.environ.get("LIVESQL_CACHE_NAMESPACE", "default")
        self.cache_task_id = f"livesqlbench::{namespace}::{self.task_id}"
        self.host = os.environ.get("TVCACHE_HOST", "127.0.0.1")
        self.port = int(os.environ.get("TVCACHE_PORT", "7878"))
        if _SANDBOX_CLASS is None:
            raise RuntimeError("Call configure_livesql_sandbox() before creating environments")
        self.sandbox_class = _SANDBOX_CLASS
        return ""

    async def _start(self) -> None:
        if self.started:
            return
        if self.cache_enabled:
            threshold = float(os.environ.get("LIVESQL_SNAPSHOT_THRESHOLD", "0.000001"))
            self.executor = TvcacheToolExecutor(
                self.sandbox_class,
                LiveSQLToolCall,
                self.cache_task_id,
                host=self.host,
                port=self.port,
                adaptive=False,
                fixed_threshold_seconds=threshold,
            )
            await self.executor.__aenter__()
        else:
            self.sandbox = self.sandbox_class(task_name=self.cache_task_id)
            await self.sandbox.start()
        self.started = True
        self._record_resource_sample("rollout-start")

    async def _execute(self, call: LiveSQLToolCall) -> str:
        await self._start()
        self.history.append(call)
        started = time.perf_counter()
        if self.cache_enabled:
            before = self.executor.total_executions
            observation = await self.executor.lookup_or_execute(self.history)
            executions = self.executor.total_executions - before
        else:
            observation = await self.sandbox.execute(call)
            executions = 1
        call_record = {
            "task_id": self.task_id,
            "rollout_id": self.rollout_id,
            "epoch": self.epoch,
            "task_order": self.task_order,
            "call_index": len(self.call_trace),
            "operation": call.operation,
            "tool_call": call.to_dict(),
            "observation": observation,
            "cache_hit": executions == 0,
            "lpm_hit": False,
            "executions": executions,
            "failed": observation.startswith("Failed to execute"),
            "seconds": time.perf_counter() - started,
        }
        self.call_trace.append(call_record)
        _append_metric("calls", call_record)
        self.failed |= observation.startswith("Failed to execute")
        self._record_resource_sample(f"call-{len(self.call_trace) - 1}")
        return observation

    async def execute_sql(self, sql: str) -> str:
        """Execute one or more SQLite statements against the task's isolated database.

        Args:
            sql: A SQL statement or a semicolon-separated sequence of statements.
        """
        async with self.action_lock:
            return await self._execute(LiveSQLToolCall("execute_sql", sql))

    async def get_schema(self) -> str:
        """Return the database schema and benchmark-provided column meanings."""
        async with self.action_lock:
            return await self._execute(LiveSQLToolCall("get_schema"))

    async def get_knowledge(self) -> str:
        """Return the external knowledge associated with this task's database."""
        async with self.action_lock:
            return await self._execute(LiveSQLToolCall("get_knowledge"))

    async def get_reward(self) -> float:
        evaluation_started = time.perf_counter()
        evaluation_failed = False
        no_sql_submission = not any(
            call.operation == "execute_sql" for call in self.history
        )
        no_tool_calls = not self.history
        try:
            if no_sql_submission:
                self.evaluation = {
                    "passed": False,
                    "score": 0.0,
                    "passed_test_cases": 0,
                    "total_test_cases": 0,
                    "error_message": "No SQL tool calls were submitted.",
                }
            else:
                if self.cache_enabled:
                    result = await self.executor.test(self.history)
                else:
                    result = await self.sandbox.execute(TestToolCall(""))
                self.evaluation = json.loads(result)
                self.score = float(self.evaluation["score"])
        except (
            OSError,
            RuntimeError,
            ValueError,
            json.JSONDecodeError,
            subprocess.SubprocessError,
        ) as error:
            evaluation_failed = True
            self.evaluation = {
                "passed": False,
                "score": 0.0,
                "passed_test_cases": 0,
                "total_test_cases": 0,
                "error_message": f"{type(error).__name__}: {error}",
            }
        finally:
            if self.started:
                if self.cache_enabled and self.executor is not None:
                    await self.executor.close()
                elif self.sandbox is not None:
                    await self.sandbox.stop()
                self.started = False

        passed = bool(self.evaluation and self.evaluation.get("passed"))
        rollout_record = {
            "task_id": self.task_id,
            "rollout_id": self.rollout_id,
            "epoch": self.epoch,
            "task_order": self.task_order,
            "rollout_index": self.rollout_index,
            "seed": self.seed,
            "score": self.score,
            "passed": passed,
            "evaluation_failed": evaluation_failed,
            "no_sql_submission": no_sql_submission,
            "no_tool_calls": no_tool_calls,
            "tool_call_count": len(self.history),
            "sql_call_count": sum(
                call.operation == "execute_sql" for call in self.history
            ),
            "rollout_length_limit_reached": len(self.history) >= _MAX_TOOL_CALLS,
            "evaluation_seconds": time.perf_counter() - evaluation_started,
            "rollout_seconds": time.perf_counter() - self.rollout_started,
            "failed": self.failed,
            "evaluation": self.evaluation,
        }
        _append_metric("rollouts", rollout_record)
        _persist_rollout_trace(
            {
                **rollout_record,
                "calls": copy.deepcopy(self.call_trace),
            }
        )
        self._record_resource_sample("rollout-end")
        return self.score

    def _record_resource_sample(self, event: str) -> None:
        sample = {
            "task_id": self.task_id,
            "rollout_id": self.rollout_id,
            "epoch": self.epoch,
            "event": event,
            **live_sandbox_resources(),
        }
        statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
        sample["process_rss_bytes"] = int(statm[1]) * os.sysconf("SC_PAGE_SIZE")
        _append_metric("resources", sample)


def livesql_correctness_reward(completions, environments, **kwargs) -> list[float]:
    """Use official test-case results as the GRPO reward."""
    del completions, kwargs
    return [environment.score for environment in environments]
