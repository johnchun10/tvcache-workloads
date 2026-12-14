"""Replay cache-off LiveSQL tool traces through cache conditions."""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from tvclient import (
    Contractor,
    ExecutionObserver,
    SentenceTransformerEmbedder,
    TestToolCall,
    TVCacheClient,
    TvcacheToolExecutor,
    set_embedder,
)

from tvcache_workloads.sql.livesqlbench import load_livesqlbench
from tvcache_workloads.sql.sandbox import (
    LiveSQLSandbox,
    LiveSQLSandboxConfig,
    live_sandbox_resources,
)
from tvcache_workloads.sql.tool_call import LiveSQLToolCall

REPO_ROOT = Path(__file__).resolve().parents[2]


class ReplayObserver(ExecutionObserver):
    def __init__(self) -> None:
        self.lookups: dict[int, dict] = {}

    async def on_lookup(self, ctx, found) -> None:
        self.lookups[ctx.call_index] = {
            "cache_hit": found.value is not None,
            "lpm_hit": found.sandbox_id is not None,
            "lpm_depth": len(found.sandbox_path or []),
        }

    async def on_resume(
        self, ctx, source, depth, env_id, from_bank: bool = False
    ) -> None:
        del env_id
        self.lookups.setdefault(ctx.call_index, {}).update(
            resume_source=source,
            resume_depth=depth,
            resumed_from_bank=from_bank,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--gold-dataset",
        type=Path,
        default=REPO_ROOT / "sql" / "livesqlbench_sqlite_gt_kg_testcases_20260601.jsonl",
    )
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--evaluation-script", type=Path, required=True)
    parser.add_argument("--cache-mode", choices=("off", "exact", "contract"), required=True)
    parser.add_argument("--model", default=None, help="Local embedding model or Hub ID")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--sandbox-budget", type=int, default=32)
    parser.add_argument("--snapshot-threshold", type=float, default=0.000001)
    parser.add_argument("--cache-host", default="127.0.0.1")
    parser.add_argument("--cache-port", type=int, default=7878)
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline-metrics", type=Path, default=None)
    args = parser.parse_args()
    if not args.traces.is_file():
        parser.error(f"trace file not found: {args.traces}")
    if not -1 <= args.threshold <= 1:
        parser.error("threshold must be between -1 and 1")
    if args.sandbox_budget < 2:
        parser.error("sandbox-budget must be at least 2")
    if args.cache_mode == "contract" and not args.model:
        parser.error("--model is required for contract replay")
    if args.cache_mode != "off" and args.baseline_metrics is None:
        parser.error("--baseline-metrics is required for cache replay speedups")
    if args.baseline_metrics is not None and not args.baseline_metrics.is_file():
        parser.error(f"baseline metrics not found: {args.baseline_metrics}")
    return args


def _read_traces(path: Path) -> list[dict]:
    records = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict) or not isinstance(record.get("calls"), list):
                raise ValueError(f"Trace line {line_number} is not a rollout record")
            rollout_id = record.get("rollout_id")
            if not isinstance(rollout_id, str) or rollout_id in seen:
                raise ValueError(f"Missing or duplicate rollout_id on line {line_number}")
            seen.add(rollout_id)
            calls = record["calls"]
            if [call.get("call_index") for call in calls] != list(range(len(calls))):
                raise ValueError(f"Non-contiguous call indexes in rollout {rollout_id}")
            if not all(
                isinstance(call.get("tool_call"), dict)
                and isinstance(call.get("observation"), str)
                for call in calls
            ):
                raise ValueError(f"Incomplete tool-call trace in rollout {rollout_id}")
            records.append(record)
    if not records:
        raise ValueError(f"No rollout traces found in {path}")
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rss_bytes() -> int:
    statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
    return int(statm[1]) * os.sysconf("SC_PAGE_SIZE")


def _snapshot_usage(snapshot_dir: Path) -> tuple[int, int]:
    files = [path for path in snapshot_dir.rglob("*.sqlite") if path.is_file()]
    return len(files), sum(path.stat().st_size for path in files)


def _record_resources(samples: list[dict], epoch: int, event: str) -> None:
    samples.append(
        {
            "epoch": epoch,
            "event": event,
            **live_sandbox_resources(),
            "process_rss_bytes": _rss_bytes(),
        }
    )


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def _append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as destination:
        destination.write(json.dumps(value, ensure_ascii=False) + "\n")
        destination.flush()


def _rate(rows: list[dict], field: str) -> float | None:
    if not rows:
        return None
    return sum(bool(row.get(field)) for row in rows) / len(rows)


def _contraction_summary(
    task_ids: list[str],
    sandbox_class,
    threshold: float,
    budget: int,
    host: str,
    port: int,
) -> list[dict]:
    async def run() -> list[dict]:
        summaries = {}

        def record(task_id: str, summary) -> None:
            summaries[task_id] = asdict(summary)

        contractor = Contractor(
            sandbox_class,
            LiveSQLToolCall,
            threshold,
            budget,
            host=host,
            port=port,
            timeout=300,
            on_summary=record,
        )
        for task_id in task_ids:
            contractor.start(task_id)
        while len(summaries) < len(task_ids):
            await asyncio.sleep(0.05)
        await contractor.close()
        incomplete = [
            task_id
            for task_id, summary in summaries.items()
            if not summary["completed"] and not summary["preempted"]
        ]
        if incomplete:
            raise RuntimeError(
                f"Contraction did not complete for task(s): {incomplete}"
            )
        return [{"task_id": task_id, **summaries[task_id]} for task_id in task_ids]

    return asyncio.run(run())


async def _dump_cache(host: str, port: int) -> dict:
    client = TVCacheClient(host, port)
    await client.connect()
    try:
        return await client.dump_all()
    finally:
        await client.close()


async def _replay_rollout(
    trace: dict,
    task: dict,
    *,
    cache_mode: str,
    namespace: str,
    sandbox_class,
    host: str,
    port: int,
    snapshot_threshold: float,
) -> dict:
    if task["instance_id"] != trace["task_id"]:
        raise ValueError(f"Trace task mismatch for rollout {trace['rollout_id']}")
    observer = ReplayObserver()
    task_cache_id = f"livesqlbench::{namespace}::{trace['task_id']}"
    calls = []
    history = []
    evaluation_started = 0.0
    evaluation = None

    if cache_mode == "off":
        sandbox = sandbox_class(task_name=task_cache_id)
        await sandbox.start()
        try:
            for index, call_row in enumerate(trace["calls"]):
                call = LiveSQLToolCall.from_dict(call_row["tool_call"])
                history.append(call)
                started = time.perf_counter()
                observation = await sandbox.execute(call)
                seconds = time.perf_counter() - started
                calls.append(
                    _call_result(index, call_row, observation, seconds, 1, {}, trace)
                )
            evaluation_started = time.perf_counter()
            if any(call.operation == "execute_sql" for call in history):
                evaluation = json.loads(
                    await sandbox.execute(TestToolCall(""))
                )
            else:
                evaluation = {
                    "passed": False,
                    "score": 0.0,
                    "passed_test_cases": 0,
                    "total_test_cases": 0,
                    "error_message": "No SQL tool calls were submitted.",
                }
        finally:
            await sandbox.stop()
    else:
        executor = TvcacheToolExecutor(
            sandbox_class,
            LiveSQLToolCall,
            task_cache_id,
            host=host,
            port=port,
            adaptive=False,
            fixed_threshold_seconds=snapshot_threshold,
            embed_tool_calls=cache_mode == "contract",
            observer=observer,
        )
        await executor.__aenter__()
        try:
            for index, call_row in enumerate(trace["calls"]):
                call = LiveSQLToolCall.from_dict(call_row["tool_call"])
                history.append(call)
                executions_before = executor.total_executions
                started = time.perf_counter()
                observation = await executor.lookup_or_execute(history)
                seconds = time.perf_counter() - started
                executions = executor.total_executions - executions_before
                lookup = observer.lookups.get(index + 1, {})
                calls.append(
                    _call_result(
                        index,
                        call_row,
                        observation,
                        seconds,
                        executions,
                        lookup,
                        trace,
                    )
                )
            evaluation_started = time.perf_counter()
            if any(call.operation == "execute_sql" for call in history):
                evaluation = json.loads(
                    await executor.test(history)
                )
            else:
                evaluation = {
                    "passed": False,
                    "score": 0.0,
                    "passed_test_cases": 0,
                    "total_test_cases": 0,
                    "error_message": "No SQL tool calls were submitted.",
                }
        finally:
            await executor.close()

    evaluation_seconds = time.perf_counter() - evaluation_started
    return {
        "rollout_id": trace["rollout_id"],
        "epoch": trace["epoch"],
        "task_id": trace["task_id"],
        "task_order": trace.get("task_order"),
        "seed": trace.get("seed"),
        "reference_score": trace.get("score"),
        "reference_passed": trace.get("passed"),
        "score": float(evaluation["score"]),
        "passed": bool(evaluation["passed"]),
        "evaluation": evaluation,
        "evaluation_seconds": evaluation_seconds,
        "tool_call_count": len(calls),
        "cache_hit_count": sum(row["cache_hit"] for row in calls),
        "lpm_hit_count": sum(row["lpm_hit"] for row in calls),
        "observation_match_count": sum(row["observation_match"] for row in calls),
        "calls": calls,
    }


def _call_result(
    index: int,
    reference: dict,
    observation: str,
    seconds: float,
    executions: int,
    lookup: dict,
    trace: dict,
) -> dict:
    cache_hit = bool(lookup.get("cache_hit", executions == 0))
    lpm_hit = bool(lookup.get("lpm_hit", False))
    return {
        "rollout_id": trace["rollout_id"],
        "epoch": trace["epoch"],
        "task_id": trace["task_id"],
        "call_index": index,
        "operation": reference["tool_call"]["operation"],
        "tool_call": reference["tool_call"],
        "observation": observation,
        "reference_observation": reference["observation"],
        "observation_match": observation == reference["observation"],
        "cache_hit": cache_hit,
        "lpm_hit": lpm_hit,
        "lpm_depth": lookup.get("lpm_depth", 0),
        "resume_source": lookup.get("resume_source"),
        "resume_depth": lookup.get("resume_depth"),
        "executions": executions,
        "failed": observation.startswith("Failed to execute"),
        "reference_seconds": reference.get("seconds"),
        "seconds": seconds,
    }


def main() -> None:
    args = parse_args()
    traces = _read_traces(args.traces)
    task_ids = list(dict.fromkeys(trace["task_id"] for trace in traces))
    tasks = load_livesqlbench(
        args.dataset,
        args.database_root,
        gold_jsonl_path=args.gold_dataset,
        task_ids=set(task_ids),
    )
    task_map = {task["instance_id"]: task for task in tasks}
    missing = sorted(set(task_ids) - task_map.keys())
    if missing:
        raise ValueError(f"Tasks missing from loaded benchmark data: {missing}")

    scratch = Path(os.environ.get("SCRATCH", Path.home() / "scratch"))
    namespace = args.namespace or uuid.uuid4().hex[:8]
    output_dir = args.output_dir or (
        scratch / "tvcache-livesql-replay" / f"{args.cache_mode}-{namespace}"
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite replay output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_path = output_dir / "replay_rollouts.jsonl"
    resources = []
    epoch_metrics = []
    all_rollouts = []
    all_calls = []
    start_time = time.perf_counter()
    run_status = "running"
    run_error = None
    cache_task_ids = [
        f"livesqlbench::{namespace}::{task_id}" for task_id in task_ids
    ]

    runtime_root = Path(os.environ.get("TMPDIR", "/tmp")) / f"livesql-replay-{namespace}"
    runtime_dir = runtime_root / "runtime"
    snapshot_dir = runtime_root / "snapshots"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    sandbox_class = LiveSQLSandbox.with_config(
        LiveSQLSandboxConfig(
            tasks=task_map,
            runtime_dir=runtime_dir,
            snapshot_dir=snapshot_dir,
            evaluation_script=args.evaluation_script,
        )
    )
    if args.cache_mode == "contract":
        set_embedder(SentenceTransformerEmbedder(args.model))

    try:
        if args.cache_mode != "off":
            asyncio.run(_check_cache(args.cache_host, args.cache_port))

        epochs = sorted({int(trace["epoch"]) for trace in traces})
        for epoch in epochs:
            epoch_started = time.perf_counter()
            epoch_traces = [trace for trace in traces if int(trace["epoch"]) == epoch]
            for trace in epoch_traces:
                result = asyncio.run(
                    _replay_rollout(
                        trace,
                        task_map[trace["task_id"]],
                        cache_mode=args.cache_mode,
                        namespace=namespace,
                        sandbox_class=sandbox_class,
                        host=args.cache_host,
                        port=args.cache_port,
                        snapshot_threshold=args.snapshot_threshold,
                    )
                )
                all_rollouts.append(result)
                all_calls.extend(result["calls"])
                _append_jsonl(replay_path, result)
            _record_resources(resources, epoch, "before-contraction")
            contraction = []
            if args.cache_mode == "contract":
                contraction = _contraction_summary(
                    cache_task_ids,
                    sandbox_class,
                    args.threshold,
                    args.sandbox_budget,
                    args.cache_host,
                    args.cache_port,
                )
            dump = {}
            graph_metrics = {
                "number_of_nodes": 0,
                "number_of_sandboxes": 0,
                "graph_size_in_bytes": 0,
            }
            if args.cache_mode != "off":
                full_dump = asyncio.run(_dump_cache(args.cache_host, args.cache_port))
                dump = {
                    task_id: full_dump[task_id]
                    for task_id in cache_task_ids
                    if task_id in full_dump
                }
                _write_json(output_dir / "dumps" / f"epoch_{epoch:03d}.json", dump)
                graph_metrics = {
                    "number_of_nodes": sum(
                        graph.get("number_of_nodes", 0) for graph in dump.values()
                    ),
                    "number_of_sandboxes": sum(
                        graph.get("number_of_sandboxes", 0) for graph in dump.values()
                    ),
                    "graph_size_in_bytes": sum(
                        graph.get("size_in_bytes", 0) for graph in dump.values()
                    ),
                }
            snapshot_count, snapshot_bytes = _snapshot_usage(snapshot_dir)
            epoch_metrics.append(
                {
                    "epoch": epoch,
                    "rollout_count": len(epoch_traces),
                    "elapsed_seconds": time.perf_counter() - epoch_started,
                    **graph_metrics,
                    "snapshot_count": snapshot_count,
                    "snapshot_bytes": snapshot_bytes,
                    "contraction_rounds": contraction,
                }
            )
            _record_resources(resources, epoch, "after-contraction")
        run_status = "completed"
    except BaseException as error:
        run_status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        run_error = f"{type(error).__name__}: {error}"
        raise
    finally:
        cleanup_error = None
        if args.cache_mode != "off":
            try:
                asyncio.run(
                    _release_snapshots(
                        cache_task_ids, sandbox_class, args.cache_host, args.cache_port
                    )
                )
            except Exception as error:
                cleanup_error = f"{type(error).__name__}: {error}"
        tool_times = [row["seconds"] for row in all_calls]
        metrics = {
            "status": run_status,
            "error": run_error,
            "cache_cleanup_error": cleanup_error,
            "cache_mode": args.cache_mode,
            "namespace": namespace,
            "embedding_model": args.model if args.cache_mode == "contract" else None,
            "similarity_threshold": args.threshold if args.cache_mode == "contract" else None,
            "sandbox_budget": args.sandbox_budget if args.cache_mode == "contract" else None,
            "seed": traces[0].get("seed"),
            "task_ids": task_ids,
            "source_traces": str(args.traces),
            "source_traces_sha256": _sha256(args.traces),
            "rollout_count": len(all_rollouts),
            "tool_call_count": len(all_calls),
            "tool_execution_count": sum(row["executions"] for row in all_calls),
            "tool_cache_hit_rate": _rate(all_calls, "cache_hit"),
            "tool_lpm_hit_rate": _rate(all_calls, "lpm_hit"),
            "tool_failure_rate": _rate(all_calls, "failed"),
            "trace_observation_match_rate": _rate(all_calls, "observation_match"),
            "benchmark_score": (
                statistics.mean(row["score"] for row in all_rollouts)
                if all_rollouts
                else None
            ),
            "benchmark_pass_rate": _rate(all_rollouts, "passed"),
            "mean_tool_call_seconds": statistics.mean(tool_times) if tool_times else None,
            "median_tool_call_seconds": statistics.median(tool_times) if tool_times else None,
            "total_tool_call_seconds": sum(tool_times),
            "mean_evaluation_seconds": (
                statistics.mean(row["evaluation_seconds"] for row in all_rollouts)
                if all_rollouts
                else None
            ),
            "estimated_lpm_saved_seconds": sum(
                max(0.0, reference["seconds"] - replay["seconds"])
                for trace, replay_rollout in zip(traces, all_rollouts)
                for reference, replay in zip(trace["calls"], replay_rollout.get("calls", []))
                if replay.get("lpm_hit")
                and isinstance(reference.get("seconds"), (int, float))
            ),
            "epoch_metrics": epoch_metrics,
            "resource_samples": resources,
            "elapsed_seconds": time.perf_counter() - start_time,
            "replay_rollouts_file": str(replay_path),
        }
        if args.baseline_metrics is not None and args.baseline_metrics.is_file():
            baseline = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
            baseline_total = baseline.get("total_tool_call_seconds")
            baseline_median = baseline.get("median_tool_call_seconds")
            metrics["tool_time_speedup"] = (
                baseline_total / sum(tool_times)
                if baseline_total and sum(tool_times) > 0
                else None
            )
            metrics["median_tool_time_speedup"] = (
                baseline_median / statistics.median(tool_times)
                if baseline_median and tool_times
                else None
            )
            metrics["baseline_metrics"] = str(args.baseline_metrics)
        else:
            metrics["tool_time_speedup"] = None
            metrics["median_tool_time_speedup"] = None
        _write_json(output_dir / "metrics.json", metrics)
        if cleanup_error is not None and run_status == "completed":
            raise RuntimeError(f"Cache snapshot cleanup failed: {cleanup_error}")
    print(f"Replay metrics saved under {output_dir}")


async def _release_snapshots(task_ids: list[str], sandbox_class, host: str, port: int):
    from tvcache_workloads.bash.cache_admin import release_task_snapshots

    for task_id in task_ids:
        await release_task_snapshots(task_id, sandbox_class, host, port)


async def _check_cache(host: str, port: int) -> None:
    client = TVCacheClient(host, port)
    await client.connect()
    await client.close()


if __name__ == "__main__":
    main()
