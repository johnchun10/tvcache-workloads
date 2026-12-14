"""Run LiveSQLBench-Base-Lite-SQLite GRPO with TVCache on or off."""

import argparse
import asyncio
import hashlib
import json
import os
import signal
import time
import uuid
from pathlib import Path

from tvcache_workloads.sql.environment import (
    LiveSQLEnvironment,
    clear_metrics,
    configure_livesql_sandbox,
    livesql_correctness_reward,
    metrics_snapshot,
    metrics_summary,
    set_current_epoch,
)
from tvcache_workloads.sql.livesqlbench import load_livesqlbench, task_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_tasks(tasks: list[dict], task_count: int | None = None) -> list[dict]:
    selected = tasks if task_count is None else tasks[:task_count]
    return [
        {
            "task_key": task["instance_id"],
            "task_json": json.dumps(task, ensure_ascii=False),
            "prompt": task_prompt(task["query"]),
            "task_order": index,
        }
        for index, task in enumerate(selected)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", choices=("on", "off"), required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="Public task prompts JSONL")
    parser.add_argument(
        "--gold-dataset",
        type=Path,
        default=REPO_ROOT / "sql" / "livesqlbench_sqlite_gt_kg_testcases_20260601.jsonl",
        help="Official GT&Test Cases JSONL",
    )
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--evaluation-script", type=Path, required=True)
    parser.add_argument("--category", choices=("Management", "Query", "all"), default="Management")
    parser.add_argument("--task-count", type=int, default=20)
    parser.add_argument(
        "--task-ids",
        type=Path,
        default=None,
        help="JSON array fixing the selected task IDs and order",
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--max-tool-call-iterations", type=int, default=12)
    parser.add_argument("--cache-host", default="127.0.0.1")
    parser.add_argument("--cache-port", type=int, default=7878)
    parser.add_argument("--snapshot-threshold", type=float, default=0.000001)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.num_generations < 2:
        parser.error("num-generations must be at least 2 for GRPO")
    if args.task_count is not None and args.task_count < 1:
        parser.error("task-count must be positive")
    if args.per_device_train_batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("training batch size and gradient accumulation must be positive")
    return args


def _handle_sigterm(signum, frame) -> None:
    raise KeyboardInterrupt(f"received signal {signum}")


def _save_metrics(output_dir: Path, metrics: dict) -> None:
    path = output_dir / "metrics.json"
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _save_tool_call_trace(output_dir: Path, calls: list[dict]) -> Path:
    path = output_dir / "tool_calls.jsonl"
    temporary_path = path.with_suffix(".jsonl.tmp")
    with temporary_path.open("w", encoding="utf-8") as destination:
        for call in calls:
            destination.write(json.dumps(call, ensure_ascii=False) + "\n")
    temporary_path.replace(path)
    return path


def _read_task_ids(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(
        isinstance(task_id, str) for task_id in data
    ):
        raise ValueError(f"{path} must contain a non-empty JSON array of task IDs")
    if len(set(data)) != len(data):
        raise ValueError(f"{path} contains duplicate task IDs")
    return data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def cleanup_cache(task_ids: list[str], sandbox_class, host: str, port: int) -> None:
    from tvcache_workloads.bash.cache_admin import release_task_snapshots

    for task_id in task_ids:
        await release_task_snapshots(task_id, sandbox_class, host, port)


def main() -> None:
    args = parse_args()
    categories = None if args.category == "all" else {args.category}
    fixed_task_ids = _read_task_ids(args.task_ids)
    loaded_tasks = load_livesqlbench(
        args.dataset,
        args.database_root,
        gold_jsonl_path=args.gold_dataset,
        categories=categories,
        task_ids=set(fixed_task_ids) if fixed_task_ids is not None else None,
        limit=None if fixed_task_ids is not None else args.task_count,
    )
    if fixed_task_ids is not None:
        loaded_by_id = {task["instance_id"]: task for task in loaded_tasks}
        loaded_tasks = [loaded_by_id[task_id] for task_id in fixed_task_ids]
    if args.task_count is not None and len(loaded_tasks) != args.task_count:
        raise ValueError(
            f"Selected {len(loaded_tasks)} task(s), expected exactly {args.task_count}"
        )
    tasks = build_tasks(loaded_tasks)

    scratch = Path(os.environ.get("SCRATCH", Path.home() / "scratch"))
    model_path = args.model or scratch / "models" / "Qwen2.5-1.5B-Instruct"
    namespace = args.namespace or uuid.uuid4().hex[:8]
    output_dir = args.output_dir or (
        scratch / "tvcache-livesql-grpo" / f"{args.cache}-{namespace}"
    )
    trace_path = output_dir / "rollouts.jsonl"
    temporary_root = Path(os.environ.get("TMPDIR", "/tmp")) / f"livesql-{namespace}"
    runtime_dir = temporary_root / "runtime"
    snapshot_dir = temporary_root / "snapshots"
    if output_dir.exists() and (
        not output_dir.is_dir() or next(output_dir.iterdir(), None) is not None
    ):
        raise FileExistsError(f"Refusing to overwrite training output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = output_dir / "cohort.json"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    cohort_path.write_text(
        json.dumps(
            {
                "category": args.category,
                "selection": (
                    "task-ids-file"
                    if fixed_task_ids is not None
                    else f"first {len(tasks)} tasks in dataset order"
                ),
                "dataset": str(args.dataset),
                "dataset_sha256": _sha256(args.dataset),
                "gold_dataset": str(args.gold_dataset),
                "gold_dataset_sha256": _sha256(args.gold_dataset),
                "task_ids": [task["task_key"] for task in tasks],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    os.environ["LIVESQL_CACHE_MODE"] = args.cache
    os.environ["LIVESQL_CACHE_NAMESPACE"] = namespace
    os.environ["LIVESQL_SNAPSHOT_THRESHOLD"] = str(args.snapshot_threshold)
    os.environ["TVCACHE_HOST"] = args.cache_host
    os.environ["TVCACHE_PORT"] = str(args.cache_port)
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    sandbox_class = configure_livesql_sandbox(
        {task["instance_id"]: task for task in loaded_tasks},
        runtime_dir=runtime_dir,
        snapshot_dir=snapshot_dir,
        evaluation_script=args.evaluation_script,
        trace_path=trace_path,
        seed=args.seed,
        max_tool_calls=args.max_tool_call_iterations,
    )

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    clear_metrics()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.config.use_cache = False

    training_args = GRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.num_epochs,
        learning_rate=5e-6,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_tool_calling_iterations=args.max_tool_call_iterations,
        gradient_checkpointing=True,
        bf16=True,
        beta=0.0,
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=2,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        shuffle_dataset=False,
        seed=args.seed,
    )
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    class TraceEpochCallback(TrainerCallback):
        def on_epoch_begin(self, callback_args, state, control, **kwargs):
            del callback_args, kwargs
            set_current_epoch(int(state.epoch or 0) + 1)
            return control

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(tasks),
        reward_funcs=livesql_correctness_reward,
        peft_config=lora_config,
        environment_factory=LiveSQLEnvironment,
        callbacks=[TraceEpochCallback()],
    )

    run_started = time.perf_counter()
    run_status = "running"
    run_error = None
    previous_sigterm_handler = signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        trainer.train()
        observed_rollouts = len(metrics_snapshot()["rollouts"])
        expected_rollouts = len(tasks) * args.num_epochs * args.num_generations
        if observed_rollouts != expected_rollouts:
            raise RuntimeError(
                f"Expected {expected_rollouts} rollout evaluations, observed "
                f"{observed_rollouts}; refusing to mark the run complete."
            )
        trainer.save_model(str(output_dir / "adapter"))
        tokenizer.save_pretrained(output_dir / "adapter")
        run_status = "completed"
    except BaseException as error:
        run_status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        run_error = f"{type(error).__name__}: {error}"
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm_handler)
        cleanup_error = None
        if args.cache == "on":
            task_ids = [
                f"livesqlbench::{namespace}::{task['task_key']}"
                for task in tasks
            ]
            try:
                asyncio.run(cleanup_cache(task_ids, sandbox_class, args.cache_host, args.cache_port))
            except Exception as error:
                cleanup_error = f"{type(error).__name__}: {error}"
        run_metrics = metrics_snapshot()
        tool_call_trace_path = _save_tool_call_trace(output_dir, run_metrics["calls"])
        metrics = {
            "status": run_status,
            "error": run_error,
            "cache_cleanup_error": cleanup_error,
            "elapsed_seconds": time.perf_counter() - run_started,
            "model": str(model_path),
            "cache": args.cache,
            "namespace": namespace,
            "seed": args.seed,
            "dataset": str(args.dataset),
            "category": args.category,
            "task_count": len(tasks),
            "task_ids": [task["task_key"] for task in tasks],
            "cohort_manifest": str(cohort_path),
            "num_epochs": args.num_epochs,
            "num_generations": args.num_generations,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_completion_length": args.max_completion_length,
            "max_tool_call_iterations": args.max_tool_call_iterations,
            "snapshot_threshold_seconds": args.snapshot_threshold,
            "expected_rollout_count": len(tasks) * args.num_epochs * args.num_generations,
            "trainer_log_history": trainer.state.log_history,
            "tool_call_trace_file": str(tool_call_trace_path),
            "rollout_trace_file": str(trace_path),
            **run_metrics,
            **metrics_summary(run_metrics),
        }
        _save_metrics(output_dir, metrics)
    print(f"Adapter and metrics saved under {output_dir}")


if __name__ == "__main__":
    main()
