# SQL workloads

The LiveSQL adapter targets **LiveSQLBench-Base-Lite-SQLite**. It preserves
the benchmark's authored `query` text and exposes schema, knowledge, and SQL
tools. The SQL experiment uses the `Management` category because it exercises
database state changes.

## Required data

The public Hugging Face `livesqlbench_data_sqlite.jsonl` contains the authored
prompts and task metadata but omits `sol_sql`, `test_cases`, and task-specific
external-knowledge IDs. Provide the official **GT&Test Cases** JSONL locally
and set `LIVESQL_GOLD_JSONL` to its path. The loader joins the prompt and 
ground-truth files by `instance_id` and rejects incomplete or mismatched data.

Download the public SQLite assets and clone the benchmark's `mini_dev`
repository for the evaluator. Expected database layout:

```text
DATABASE_ROOT/
  database_name/
    database_name_template.sqlite
    database_name_schema.txt
    database_name_column_meaning_base.json
    database_name_kb.jsonl
```

The loader also accepts `database_name.sqlite` instead of the template filename.

```bash
export LIVESQL_DATA_JSONL=/path/to/livesqlbench_data_sqlite.jsonl
export LIVESQL_GOLD_JSONL=/path/to/private/livesqlbench_sqlite_gt_kg_testcases.jsonl
export LIVESQL_DATABASE_ROOT=/path/to/database
export LIVESQL_EVALUATION_SCRIPT=/path/to/mini_dev/live_sql_bench_sqlite/evaluation/single_instance_eval_sqlite.py
```

Run only the cache-off condition first:

```bash
python sql/examples/train_livesql_grpo.py \
  --cache off \
  --dataset "$LIVESQL_DATA_JSONL" \
  --database-root "$LIVESQL_DATABASE_ROOT" \
  --evaluation-script "$LIVESQL_EVALUATION_SCRIPT" \
  --category Management \
  --task-count 20 \
  --num-generations 8 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 2 \
  --num-epochs 5 \
  --max-completion-length 2048 \
  --seed 2026
```
