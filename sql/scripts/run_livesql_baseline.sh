#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
scratch="${SCRATCH:-$HOME/scratch}"
python="${PYTHON:-$repo_root/.venv/bin/python}"
model="${MODEL:-$scratch/models/Qwen2.5-1.5B-Instruct}"
dataset="${LIVESQL_DATA_JSONL:-$scratch/datasets/livesqlbench-base-lite-sqlite/livesqlbench_data_sqlite.jsonl}"
database_root="${LIVESQL_DATABASE_ROOT:-$scratch/datasets/livesqlbench-base-lite-sqlite/database}"
evaluation_script="${LIVESQL_EVALUATION_SCRIPT:-$scratch/datasets/livesqlbench-base-lite-sqlite/mini_dev/live_sql_bench_sqlite/evaluation/single_instance_eval_sqlite.py}"
gold_dataset="${LIVESQL_GOLD_JSONL:-$repo_root/sql/livesqlbench_sqlite_gt_kg_testcases_20260601.jsonl}"
task_ids_file="${TASK_IDS_FILE:-$repo_root/sql/management20_task_ids.json}"
task_count="${TASK_COUNT:-20}"
run_id="${RUN_ID:-livesql-management20-seed2026-$(date -u +%Y%m%d-%H%M%S)}"
output_root="${OUTPUT_ROOT:-$scratch/tvcache-livesql-grpo/$run_id}"
output_dir="$output_root/condition-off"

for path in "$dataset" "$gold_dataset" "$evaluation_script" "$task_ids_file"; do
    if [[ ! -f "$path" ]]; then
        echo "Required file not found: $path" >&2
        exit 2
    fi
done
if [[ ! -d "$database_root" || ! -d "$model" ]]; then
    echo "Database root or model directory is missing." >&2
    exit 2
fi

python_include="/opt/cray/pe/python/3.11.7/include/python3.11"
if [[ -f "$python_include/Python.h" ]]; then
    export CPATH="${CPATH:+$CPATH:}$python_include"
fi
if ! "$python" -c 'import torch, transformers, trl, datasets, peft; assert torch.cuda.is_available()'; then
    echo "Training dependencies or a CUDA GPU are unavailable in $python." >&2
    exit 2
fi

mkdir -p "$output_root"
printf 'Run ID: %s\nOutput: %s\n' "$run_id" "$output_dir"
/usr/bin/time -p -o "$output_root/wall-time.txt" \
    "$python" -u "$repo_root/sql/examples/train_livesql_grpo.py" \
    --cache off \
    --dataset "$dataset" \
    --gold-dataset "$gold_dataset" \
    --database-root "$database_root" \
    --evaluation-script "$evaluation_script" \
    --category Management \
    --task-count "$task_count" \
    --task-ids "$task_ids_file" \
    --model "$model" \
    --output-dir "$output_dir" \
    --namespace "$run_id-off" \
    --num-generations 8 \
    --per-device-train-batch-size 4 \
    --gradient-accumulation-steps 2 \
    --num-epochs 5 \
    --max-completion-length 2048 \
    --max-tool-call-iterations 12 \
    --snapshot-threshold 0.000001 \
    --seed 2026 \
    2>&1 | tee "$output_root/console.log"
