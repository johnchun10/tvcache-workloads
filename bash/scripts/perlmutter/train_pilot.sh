#!/usr/bin/env bash
# One Terminal-Bench run on one Perlmutter GPU node: GRPO with veRL, every bash
# command through TVCache (or not, or with graph contraction). tvverify checks
# the cache it built afterwards, in a job of its own (verify.sh); this script
# saves the snapshots that check needs. Start it through run.sh, which sets
# these from a preset:
#
#   bash run.sh shakedown
#   bash run.sh main20-easy-med --cache tvcache
#
# or set the variables yourself (the old way still works):
#   MODE=sample bash train_pilot.sh   # sampling test: rollouts only, no training (val_only)
#   MODE=train  bash train_pilot.sh   # GRPO training
#   CACHE=none ...                    # no cache at all: the with/without baseline
#   CACHE=contraction THRESHOLD=0.9 EMBEDDER=minilm ...
#
# Real runs are queued with submit_hetjob.sh (two nodes, ROLE=server and
# ROLE=client below). On one node, run it inside a GPU allocation, e.g.
#   sbatch -q regular -C gpu -N 1 -G 4 -c 128 --mem=0 -t 02:00:00 -A <project> --wrap "N_GPUS=4 bash run.sh shakedown"
# Mind the memory there: podman's image store on GPU nodes is /tmp, a RAM
# disk, and the 49-task pilot ran out of memory on a quarter and on a half
# node (ISSUES.md #16, #17). veRL trains on N_GPUS GPUs: all four of a 40 GB
# node there, two 80 GB ones in the two-node job. Results
# land in $RUN.
#
# ROLE picks what runs on this node:
#   all     everything on one GPU node (cache server, manager, containers,
#           veRL), so snapshots never move between nodes
#   server  CPU node: podman, cache server, manager, sidecar (dumps, fork bank),
#           contraction coordinator; once the client is done, the final dump
#           and the snapshots saved for tvverify. Containers and snapshots
#           stay here.
#   client  GPU node: veRL and, with contraction, the embedding service. It
#           waits for $RUN/server.ready (the server's hostname) and sends
#           cache, manager and control traffic there.
#   contractor  with CONTRACTION_NODE=1, a second CPU node for contraction
#           alone: its own podman and manager, and the coordinator, which
#           builds every sandbox from a fresh start and replays its path (the
#           snapshots stay on the server). The server then starts no
#           coordinator; the client waits for $RUN/contraction.ready (this
#           node's hostname) and rollouts hold tasks there. Nothing about the
#           rollouts' side changes, so the server node runs exactly what a
#           CACHE=tvcache run does, plus the cache's merges.
# server and client share one RUN (on scratch) and are started together by
# hetjob.sbatch. The handshake files are $RUN/server.ready and $RUN/client.done
# (veRL's exit status; hetjob.sbatch writes it too, in case the client dies
# before it can).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"

ROLE="${ROLE:-all}"                    # all | server | client | contractor
MODE="${MODE:-train}"                  # sample | train | prebuild (build the task images and exit)
EPOCHS="${EPOCHS:-5}"
TOTAL_STEPS="${TOTAL_STEPS:-}"         # stop early after this many steps (empty = all epochs)
RESUME_FROM="${RESUME_FROM:-}"         # a previous part's checkpoints/ dir, copied into $RUN before veRL starts
SEED="${SEED:-42}"                     # the dataloader's shuffle
# Two 80 GB GPUs (half a node; hetjob.sbatch), or all four of a 40 GB node
# (N_GPUS=4; GPU_NODE=full at submit_hetjob.sh). Qwen3.5-4B has about 5 billion parameters with its
# vision encoder; veRL trains in fp32, so weights, gradients and AdamW's two
# moments are about 80 GB, which one 40 GB A100 cannot hold. FSDP splits them
# over the four.
N_GPUS="${N_GPUS:-2}"
THINKING="${THINKING:-0}"              # 1 = let Qwen3.5 think before each call (then raise MAX_TOKENS to 16384 or more)
TEMPERATURE="${TEMPERATURE:-1.0}"      # rollout sampling temperature, with no top-p or top-k cut (see run_verl)
ROLLOUTS="${ROLLOUTS:-4}"              # GRPO group size (the paper: 8)
BATCH="${BATCH:-4}"                    # tasks per step (the paper's 4)
MAX_TOKENS="${MAX_TOKENS:-4096}"       # tokens per rollout after the prompt (model output plus tool output)
MAX_TURNS="${MAX_TURNS:-30}"           # tool calls per rollout
COMMAND_TIMEOUT="${COMMAND_TIMEOUT:-30}" # seconds before a command counts as hung (the slowest real one so far: 10 s)
VERIFY="${VERIFY:-1}"                  # 1 = keep the trace and save the snapshots for tvverify (verify.sh, its own job)
CHECK_NODES="${CHECK_NODES:-8}"        # tvverify nodes replayed per task (verify.sh reads it from config.env)
THRESHOLD="${THRESHOLD:-0.9}"          # contraction: similarity threshold
EMBEDDER="${EMBEDDER:-minilm}"         # contraction: minilm | embeddinggemma2 | a sentence-transformers model name
BUDGET="${BUDGET:-32}"                 # contraction: live sandboxes all jobs share
CONTRACTION_NODE="${CONTRACTION_NODE:-0}" # contraction: 1 = on a CPU node of its own (ROLE=contractor; submit_hetjob.sh)
LEARN_NOOPS="${LEARN_NOOPS:-0}"        # contraction: 1 = learn read-only command shapes while replaying; rollouts skip the snapshot after them (noop_shapes.py)
DEFER_DELETES="${DEFER_DELETES:-0}"    # contraction: 1 = the sidecar lists merged-away snapshots instead of deleting them during training
RECORD="${RECORD:-0}"                  # 1 = a recording for replay.py: CACHE=tvcache, trace with a state digest after every command
FORK_BANK="${FORK_BANK:-1}"            # TVCache's prewarming: warm roots for the next batch, pre-forked hot snapshots
TOP_K="${TOP_K:-10}"                   # fork bank: hot snapshots pre-forked per batch
TASKS="${TASKS:-}"                     # task names; empty = every task in $TASKS_ROOT
TASK_SOURCES="${TASK_SOURCES:-$TVROOT/container-manager-public/tasks_easy_network_skip $TVROOT/container-manager-public/tasks_medium_network_skip}"
RUN="${RUN:-$TVROOT/runs/$(date +%Y%m%d-%H%M%S)-${RUN_LABEL:-$MODE-$CACHE}}"
WORKLOADS="$TVROOT/tvcache-workloads"
VERL_PKG="$WORKLOADS/src/tvcache_workloads/bash/verl"
case "$ROLE" in all|server|client|contractor) ;; *) echo "ROLE must be all, server, client or contractor, not '$ROLE'" >&2; exit 2 ;; esac
[[ "$CONTRACTION_NODE" == 0 || ( "$CACHE" == contraction && "$ROLE" != all ) ]] || {
  echo "CONTRACTION_NODE=1 needs CACHE=contraction and a two-node job (submit_hetjob.sh)" >&2; exit 2; }
[[ "$ROLE" != contractor || "$CONTRACTION_NODE" == 1 ]] || { echo "ROLE=contractor needs CONTRACTION_NODE=1" >&2; exit 2; }
[[ ( "$LEARN_NOOPS" == 0 && "$DEFER_DELETES" == 0 ) || "$CACHE" == contraction ]] || {
  echo "LEARN_NOOPS and DEFER_DELETES are contraction settings (CACHE=contraction)" >&2; exit 2; }
[[ "$MODE" != prebuild || "$ROLE" == all ]] || { echo "MODE=prebuild runs with ROLE=all" >&2; exit 2; }
mkdir -p "$RUN/logs"

# When $SCRATCH is slow at opening many small files, Python processes start
# so slowly that Ray's 30 s raylet and metrics-agent waits run out. If
# $TVROOT/verl-env.tar exists (tar -cf verl-env.tar verl-env, from $TVROOT),
# unpack it into node-local /tmp (memory) once and run Python from there.
# STAGE_ENV=0 skips this. The conda env finds its packages from its own
# location, and editable installs still point at the checkouts on $SCRATCH.
if [[ "${STAGE_ENV:-1}" == 1 && -f "$TVROOT/verl-env.tar" && "$VERL_PY" == "$TVROOT/verl-env/bin/python" ]]; then
  stage="/tmp/$USER-tvcache"
  if [[ ! -x "$stage/verl-env/bin/python" ]]; then
    started=$SECONDS
    mkdir -p "$stage.tmp" && tar -xf "$TVROOT/verl-env.tar" -C "$stage.tmp" && mv "$stage.tmp" "$stage"
    echo "staged verl-env into $stage in $(( SECONDS - started )) s" | tee -a "$RUN/logs/run.txt"
  fi
  export VERL_PY="$stage/verl-env/bin/python"
fi
# The same for the embedding service's env (pack_embed_env.sh), on the node
# that runs it: from $SCRATCH its imports took over 15 min (job 62899458).
if [[ "${STAGE_ENV:-1}" == 1 && "$CACHE" == contraction && ( "$ROLE" == client || "$ROLE" == all ) && -f "$TVROOT/embed-env.tar" \
      && "$EMBED_PY" == "$TVROOT/embed-env/bin/python" ]]; then
  stage="/tmp/$USER-embed"
  if [[ ! -x "$stage/embed-env/bin/python" ]]; then
    started=$SECONDS
    mkdir -p "$stage.tmp" && tar -xf "$TVROOT/embed-env.tar" -C "$stage.tmp" && mv "$stage.tmp" "$stage"
    echo "staged embed-env into $stage in $(( SECONDS - started )) s" | tee -a "$RUN/logs/run.txt"
  fi
  export EMBED_PY="$stage/embed-env/bin/python"
fi
export TVCACHE_NAMESPACE="$(basename "$RUN")"   # a fresh trie per run
export TVCACHE_COMMAND_TIMEOUT="$COMMAND_TIMEOUT"
# Fixed snapshot threshold (seconds of un-snapshotted runtime), so misses go
# through the restore path often. Empty = tvclient's adaptive policy, which
# took 4 snapshots in 686 commands in the sampling test.
export TVCACHE_SNAPSHOT_THRESHOLD="${SNAPSHOT_THRESHOLD-1.0}"
if [[ "$RECORD" == 1 ]]; then
  # A replay decides contraction's merges from these digests, so they need the
  # trace and the state comparison a contraction run uses (below).
  [[ "$CACHE" == tvcache ]] || { echo "RECORD=1 records a CACHE=tvcache run, not CACHE=$CACHE" >&2; exit 2; }
  VERIFY=1
  export TVCACHE_TRACE_DIGESTS=1
fi
# The trace needs tvclient's observer hooks (the fixes and combined builds).
if [[ "$VERIFY" == 1 && "$TVCACHE_USE_CACHE" == 1 && -f "$(variant_dir)/tvclient/tvclient/observer.py" ]]; then
  export TVCACHE_TRACE_DIR="$RUN/trace"
else
  export TVCACHE_TRACE_DIR=""
  if [[ "$TVCACHE_USE_CACHE" == 1 && "$MODE" == train && ( "$ROLE" == server || "$ROLE" == all ) ]]; then
    echo "metrics: no trace (tvverify is off), so report.md will have no hit rates or call times" | tee -a "$RUN/logs/run.txt"
  fi
fi
if [[ "$CACHE" == contraction && ! -f "$(variant_dir)/tvclient/tvclient/contraction.py" ]]; then
  echo "CACHE=contraction needs a tvclient with contraction; $(variant_dir)/tvclient has none (use TVCACHE_VARIANT=combined)" >&2
  exit 1
fi
[[ "$TVCACHE_USE_CACHE" == 0 || "$ROLE" == client || -x "$(variant_dir)/tvcache-rust/target/release/tvcache" || "$MODE" == prebuild ]] || {
  echo "no cache server at $(variant_dir)/tvcache-rust/target/release/tvcache; run setup.sh" >&2; exit 1; }
[[ "$CACHE" != contraction || "$ROLE" == server || "$ROLE" == contractor || "$MODE" == prebuild || -x "$EMBED_PY" ]] || {
  echo "no embedding environment at $EMBED_PY; run setup.sh" >&2; exit 1; }
# The fork bank needs a tvclient whose ForkBank can follow the batches
# (set_tasks) and be served to other processes.
if [[ "$TVCACHE_USE_CACHE" != 1 || "$MODE" != train ]]; then
  FORK_BANK=0
elif [[ "$FORK_BANK" == 1 ]] && ! grep -q "def set_tasks" "$(variant_dir)/tvclient/tvclient/fork_bank.py" 2>/dev/null; then
  echo "fork bank: off ($(variant_dir)/tvclient has no ForkBank.set_tasks)" | tee -a "$RUN/logs/run.txt"
  FORK_BANK=0
fi
if [[ "$FORK_BANK" != 1 && "$TVCACHE_USE_CACHE" == 1 && "$MODE" == train && ( "$ROLE" == server || "$ROLE" == all ) ]]; then
  echo "metrics: the fork bank is off, so the cache metrics in report.md will not be split by epoch" | tee -a "$RUN/logs/run.txt"
fi
if [[ "$FORK_BANK" == 1 ]]; then
  export TVCACHE_CONTROL_PORT="${TVCACHE_CONTROL_PORT:-$TVCACHE_CONTROL_PORT_DEFAULT}"
else
  export TVCACHE_CONTROL_PORT=""
fi
# Read by rollouts (they embed and gate on the client) and by the coordinator.
if [[ "$CACHE" == contraction || "$RECORD" == 1 ]]; then
  # What "the same state" covers: more than /app, plus the installed software
  # (state.py). In config.env too: verify.sh compares snapshots the same way.
  export TVCACHE_STATE_ROOTS="${TVCACHE_STATE_ROOTS:-/app /root /etc /tmp}"
  export TVCACHE_STATE_PACKAGES="${TVCACHE_STATE_PACKAGES:-1}"
fi
if [[ "$CACHE" == contraction ]]; then
  export TVCACHE_EMBEDDER="$EMBEDDER"
  export TVCACHE_CONTRACTION_PORT="${TVCACHE_CONTRACTION_PORT:-$TVCACHE_CONTRACTION_PORT_DEFAULT}"
  export TVCACHE_EMBED_PORT="${TVCACHE_EMBED_PORT:-$TVCACHE_EMBED_PORT_DEFAULT}"
  NOOP_BOOK="$RUN/contraction/noop_shapes.json"
  LEARN_ARGS=()
  if [[ "$LEARN_NOOPS" == 1 ]]; then
    export TVCACHE_NOOP_SHAPES="$NOOP_BOOK"   # rollouts read it; the coordinator writes it
    LEARN_ARGS=(--learn-noops "$NOOP_BOOK")
  else
    export TVCACHE_NOOP_SHAPES=""
  fi
else
  export TVCACHE_EMBEDDER="" TVCACHE_CONTRACTION_PORT="" TVCACHE_EMBED_PORT="" TVCACHE_NOOP_SHAPES=""
  LEARN_ARGS=()
fi

# The task set: a list of names is copied into $RUN/tasks, which then is the
# one directory both the dataset builder and the container manager read. Only
# the node running the manager copies; the client reads it after server.ready.
EXCLUDE_TASKS="${EXCLUDE_TASKS-fix-git accelerate-maximal-square}"
if [[ -n "$TASKS" && ( "$ROLE" == client || "$ROLE" == contractor ) ]]; then
  export TASKS_ROOT="$RUN/tasks"
  EXCLUDE_TASKS=""
elif [[ -n "$TASKS" ]]; then
  rm -rf "$RUN/tasks"; mkdir -p "$RUN/tasks"
  for task in $TASKS; do
    source_dir=""
    for root in $TASK_SOURCES; do
      [[ -f "$root/$task/task.yaml" ]] && { source_dir="$root/$task"; break; }
    done
    [[ -n "$source_dir" ]] || { echo "task '$task' not found under: $TASK_SOURCES" >&2; exit 1; }
    cp -R "$source_dir" "$RUN/tasks/$task"
  done
  export TASKS_ROOT="$RUN/tasks"
  EXCLUDE_TASKS=""
fi
if [[ -n "$TASKS" && ( "$ROLE" == client || "$ROLE" == contractor ) ]]; then
  TASK_NAMES="$TASKS"
else
  TASK_NAMES="$(cd "$TASKS_ROOT" && for d in */; do d="${d%/}"; if [[ -f "$d/task.yaml" && " $EXCLUDE_TASKS " != *" $d "* ]]; then printf '%s ' "$d"; fi; done)"
fi

{
  echo "run: $RUN (role $ROLE on $(hostname))"
  echo "mode $MODE, cache $CACHE (build $TVCACHE_VARIANT), snapshot threshold ${TVCACHE_SNAPSHOT_THRESHOLD:-adaptive}"
  [[ "$CACHE" == contraction ]] && echo "contraction: threshold $THRESHOLD, embedder $EMBEDDER, budget $BUDGET sandboxes, learn read-only shapes $LEARN_NOOPS, defer deletes $DEFER_DELETES"
  [[ "$FORK_BANK" == 1 ]] && echo "fork bank: $ROLLOUTS warm roots per task of the next batch, top $TOP_K hot snapshots"
  echo "epochs $EPOCHS, rollouts/task $ROLLOUTS, tasks/batch $BATCH, max tokens/rollout $MAX_TOKENS, max turns $MAX_TURNS, tvverify $VERIFY, seed $SEED"
  echo "model $(basename "$MODEL"), thinking $THINKING, temperature $TEMPERATURE, GPUs $N_GPUS"
  echo "tasks ($(echo $TASK_NAMES | wc -w | tr -d ' ')): $TASK_NAMES"
} | tee -a "$RUN/logs/run.txt"
if [[ ( "$ROLE" == server || "$ROLE" == all ) ]]; then
  for name in PRESET MODE CACHE RECORD TVCACHE_VARIANT THRESHOLD EMBEDDER BUDGET CONTRACTION_NODE LEARN_NOOPS DEFER_DELETES FORK_BANK TOP_K EPOCHS ROLLOUTS BATCH MAX_TOKENS \
              MAX_TURNS COMMAND_TIMEOUT VERIFY CHECK_NODES N_GPUS MODEL THINKING TEMPERATURE SEED TASKS_ROOT TASK_NAMES TVCACHE_SNAPSHOT_THRESHOLD \
              TVCACHE_STATE_ROOTS TVCACHE_STATE_PACKAGES; do
    printf '%s=%q\n' "$name" "${!name-}"
  done > "$RUN/config.env"
fi

PIDS=()
cleanup() {
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT

# 0. memory logs, once a minute.
#    memory.csv: this job's cgroup memory (includes the /tmp RAM disk), the
#    size of podman's image store, how many containers and images exist, how
#    many sandboxes (compose projects: a Terminal-Bench sandbox is one), how
#    many of those are contraction's (the coordinator's last `live` event; the
#    rest are training's: rollouts and the fork bank), and the memory of the
#    sandboxes' processes (sandbox_memory.py).
#    containers.csv: memory per running container, where podman can report it
#    (podman-hpc gives every container the same value; ISSUES.md #25).
#    The client role has no containers; its memory goes to memory-client.csv.
#    The contractor's files end in -contraction (memory-contraction.csv, ...).
CGROUP_MEM="/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null || true)/memory.current"
if [[ "$ROLE" == client ]]; then
  (set +eu; echo "time,cgroup_mem_gb"
   while true; do echo "$(date +%FT%T),$(awk '{printf "%.1f", $1/2^30}' "$CGROUP_MEM" 2>/dev/null || echo NA)"; sleep 60; done
  ) > "$RUN/logs/memory-client.csv" 2>/dev/null & PIDS+=($!)
else
  NODE_LOGS=""; [[ "$ROLE" == contractor ]] && NODE_LOGS="-contraction"
  COUNT_CONTRACTION=1; [[ "$ROLE" == server && "$CONTRACTION_NODE" == 1 ]] && COUNT_CONTRACTION=0   # none of them here
  GRAPHROOT="$($CONTAINER_CLI info --format '{{.Store.GraphRoot}}' 2>/dev/null || echo /tmp)"
  (set +eu; echo "time,cgroup_mem_gb,graphroot_gb,containers,images,sandboxes,contraction_sandboxes,sandbox_mem_gb"
   while true; do
     mem=$(awk '{printf "%.1f", $1/2^30}' "$CGROUP_MEM" 2>/dev/null || echo NA)
     root=$(du -s --block-size=1G "$GRAPHROOT" 2>/dev/null | cut -f1)
     sandboxes=$($CONTAINER_CLI ps --format '{{index .Labels "com.docker.compose.project"}}' 2>/dev/null | sort -u | grep -c .)
     contracting=""
     [[ "$COUNT_CONTRACTION" == 1 ]] && contracting=$(grep '"event": "live"' "$RUN/contraction/events.jsonl" 2>/dev/null | tail -n 1 | sed -n 's/.*"sandboxes": \([0-9]*\).*/\1/p')
     sandbox_mem=$("$VERL_PY" "$HERE/sandbox_memory.py" 2>/dev/null || echo NA)
     echo "$(date +%FT%T),$mem,${root:-NA},$($CONTAINER_CLI ps -q 2>/dev/null | wc -l),$($CONTAINER_CLI images -q 2>/dev/null | wc -l),$sandboxes,${contracting:-0},${sandbox_mem:-NA}"
     sleep 60
   done) > "$RUN/logs/memory$NODE_LOGS.csv" 2>/dev/null & PIDS+=($!)
  (set +eu; echo "time,container,mem_usage"
   while true; do
     now="$(date +%FT%T)"
     $CONTAINER_CLI stats --no-stream --format '{{.Name}},{{.MemUsage}}' 2>/dev/null | sed "s/^/$now,/"
     sleep 60
   done) > "$RUN/logs/containers$NODE_LOGS.csv" 2>/dev/null & PIDS+=($!)
fi

start_services() {
  # 1. podman's Docker API socket, the cache server (default eviction:
  #    ttl_and_watermark, as in real training), the container manager. Both
  #    servers listen on 0.0.0.0, so a client on another node can reach them.
  #    CACHE=none starts no cache server and no sidecar.
  #    (|| return: under `if !` in the server role, set -e does not apply here)
  $CONTAINER_CLI system service --time=0 "unix://$PODMAN_SOCKET" > "$RUN/logs/podman.log" 2>&1 & PIDS+=($!)
  if [[ "$TVCACHE_USE_CACHE" == 1 && "$MODE" != prebuild ]]; then
    "$(variant_dir)/tvcache-rust/target/release/tvcache" --port="$TVCACHE_PORT" > "$RUN/logs/cache.log" 2>&1 & PIDS+=($!)
  fi
  MANAGER_REPO="$TVROOT/container-manager-public" bash "$WORKLOADS/bash/scripts/start_manager.sh" > "$RUN/logs/manager.log" 2>&1 & PIDS+=($!)
  if [[ "$TVCACHE_USE_CACHE" == 1 && "$MODE" != prebuild ]]; then wait_for_port "$TVCACHE_PORT" 60 "tvcache" || return 1; fi
  wait_for_port "$FLASK_PORT" "${MANAGER_WAIT:-1800}" "container manager" || return 1   # slow scratch can take 10+ min

  if [[ "$MODE" == prebuild ]]; then
    # Builds every task image once through the manager, to find tasks that do
    # not build before paying for GPU time. Fine on a login node.
    "$VERL_PY" "$HERE/prebuild.py" "$TASKS_ROOT" --manager-url "$TVCACHE_MANAGER_URL" --parallel 4 \
      --out "$RUN/prebuild.json" | tee -a "$RUN/logs/run.txt"
    exit 0
  fi

  # 2. the sidecar: periodic DUMP_ALL, the one snapshot drainer, and (with the
  #    fork bank) the control port the trainer and rollouts use
  SIDECAR=""
  if [[ "$TVCACHE_USE_CACHE" == 1 ]]; then
    local bank=()
    [[ "$FORK_BANK" == 1 ]] && bank=(--control-port "$TVCACHE_CONTROL_PORT" --top-k "$TOP_K" --roots-per-task "$ROLLOUTS")
    [[ "$DEFER_DELETES" == 1 ]] && bank+=(--defer-deletes "$RUN/deferred_deletes.jsonl")
    "$VERL_PY" "$HERE/cache_sidecar.py" --dump-dir "$RUN/dumps" --port "$TVCACHE_PORT" \
      --manager-url "$TVCACHE_MANAGER_URL" --interval "${DUMP_INTERVAL:-600}" ${bank[@]+"${bank[@]}"} \
      > "$RUN/logs/sidecar.log" 2>&1 &
    SIDECAR=$!
    if [[ "$FORK_BANK" == 1 ]]; then wait_for_port "$TVCACHE_CONTROL_PORT" 600 "fork bank control port" || return 1; fi
  fi

  # 3. contraction: calibrate the state comparison per task, then start the
  #    coordinator that contracts a task whenever none of its rollouts is running
  #    (a recording calibrates too: its digests must ignore the same paths)
  COORDINATOR=""
  if [[ "$CACHE" == contraction || "$RECORD" == 1 ]]; then
    # The check below records, per task, the paths that differ between
    # identical sandboxes anyway, and the tasks that cannot be compared.
    # shellcheck disable=SC2086
    "$VERL_PY" -m tvcache_workloads.bash.state_check --tasks $TASK_NAMES --out "$RUN/state.json" \
      --manager-url "$TVCACHE_MANAGER_URL" 2>&1 | tee "$RUN/logs/state_check.log" | tee -a "$RUN/logs/run.txt" || {
        echo "state check: no task can be compared, so there is nothing to contract; stopping" | tee -a "$RUN/logs/run.txt"; return 1; }
    export TVCACHE_STATE_FILE="$RUN/state.json"
  fi
  if [[ "$CACHE" == contraction && "$CONTRACTION_NODE" == 1 ]]; then
    echo "contraction: on a node of its own (ROLE=contractor); none here" | tee -a "$RUN/logs/run.txt"
  elif [[ "$CACHE" == contraction ]]; then
    mkdir -p "$RUN/contraction"
    # 0.0.0.0: rollouts on a client node hold and release tasks here too
    "$VERL_PY" -m tvcache_workloads.bash.contraction serve --threshold "$THRESHOLD" --max-sandboxes "$BUDGET" \
      --host 0.0.0.0 --port "$TVCACHE_CONTRACTION_PORT" --cache-port "$TVCACHE_PORT" --manager-url "$TVCACHE_MANAGER_URL" \
      --events "$RUN/contraction/events.jsonl" ${LEARN_ARGS[@]+"${LEARN_ARGS[@]}"} > "$RUN/logs/contraction.log" 2>&1 &
    COORDINATOR=$!
    wait_for_port "$TVCACHE_CONTRACTION_PORT" 60 "contraction coordinator" || return 1
  fi
}

connect_to_server() {
  # Wait for the server node to announce itself, then send everything there.
  local waited=0
  until [[ -s "$RUN/server.ready" ]]; do
    if [[ -e "$RUN/server.failed" ]]; then echo "server failed: $(cat "$RUN/server.failed")" >&2; exit 1; fi
    (( waited >= ${SERVER_WAIT:-3600} )) && { echo "no $RUN/server.ready after $waited s" >&2; exit 1; }
    sleep 10; waited=$(( waited + 10 ))
  done
  local host; host="$(cat "$RUN/server.ready")"
  export TVCACHE_HOST="$host" TVCACHE_MANAGER_URL="http://$host:$FLASK_PORT"
  if [[ "$TVCACHE_USE_CACHE" == 1 ]]; then wait_for_port "$TVCACHE_PORT" 60 "tvcache" "$host"; fi
  wait_for_port "$FLASK_PORT" 60 "container manager" "$host"
  if [[ -n "$TVCACHE_CONTROL_PORT" ]]; then wait_for_port "$TVCACHE_CONTROL_PORT" 60 "fork bank control port" "$host"; fi
  if [[ -n "$TVCACHE_CONTRACTION_PORT" && "$CONTRACTION_NODE" == 1 ]]; then
    waited=0
    until [[ -s "$RUN/contraction.ready" ]]; do
      if [[ -e "$RUN/contraction.failed" ]]; then echo "contraction node failed: $(cat "$RUN/contraction.failed")" >&2; exit 1; fi
      (( waited >= ${SERVER_WAIT:-3600} )) && { echo "no $RUN/contraction.ready after $waited s" >&2; exit 1; }
      sleep 10; waited=$(( waited + 10 ))
    done
    export TVCACHE_CONTRACTION_HOST="$(cat "$RUN/contraction.ready")"
    wait_for_port "$TVCACHE_CONTRACTION_PORT" 60 "contraction coordinator" "$TVCACHE_CONTRACTION_HOST"
    echo "client: contraction coordinator on $TVCACHE_CONTRACTION_HOST" | tee -a "$RUN/logs/run.txt"
  elif [[ -n "$TVCACHE_CONTRACTION_PORT" ]]; then
    wait_for_port "$TVCACHE_CONTRACTION_PORT" 60 "contraction coordinator" "$host"
  fi
  # A recording's rollouts take the digests, with the server's calibration.
  if [[ "$RECORD" == 1 ]]; then export TVCACHE_STATE_FILE="$RUN/state.json"; fi
  echo "client: cache $TVCACHE_HOST:$TVCACHE_PORT, manager $TVCACHE_MANAGER_URL" | tee -a "$RUN/logs/run.txt"
}

start_contractor() {
  # ROLE=contractor: podman and a container manager of its own, then the
  # coordinator, once the server is up (its cache server, and the state
  # calibration it writes before server.ready). Contraction's sandboxes start
  # fresh and replay their path (--fresh-starts): the snapshots are images on
  # the server node, which this manager can't restore. No sandbox here
  # competes with a rollout's, so they keep the default priority.
  $CONTAINER_CLI system service --time=0 "unix://$PODMAN_SOCKET" > "$RUN/logs/podman-contraction.log" 2>&1 & PIDS+=($!)
  MANAGER_REPO="$TVROOT/container-manager-public" bash "$WORKLOADS/bash/scripts/start_manager.sh" \
    > "$RUN/logs/manager-contraction.log" 2>&1 & PIDS+=($!)
  wait_for_port "$FLASK_PORT" "${MANAGER_WAIT:-1800}" "contraction's container manager" || return 1
  local waited=0
  until [[ -s "$RUN/server.ready" ]]; do
    if [[ -e "$RUN/server.failed" ]]; then echo "server failed: $(cat "$RUN/server.failed")" >&2; return 1; fi
    (( waited >= ${SERVER_WAIT:-3600} )) && { echo "no $RUN/server.ready after $waited s" >&2; return 1; }
    sleep 10; waited=$(( waited + 10 ))
  done
  local host; host="$(cat "$RUN/server.ready")"
  wait_for_port "$TVCACHE_PORT" 60 "tvcache" "$host" || return 1
  export TVCACHE_HOST="$host" TVCACHE_STATE_FILE="$RUN/state.json"
  mkdir -p "$RUN/contraction"
  "$VERL_PY" -m tvcache_workloads.bash.contraction serve --threshold "$THRESHOLD" --max-sandboxes "$BUDGET" \
    --host 0.0.0.0 --port "$TVCACHE_CONTRACTION_PORT" --cache-host "$host" --cache-port "$TVCACHE_PORT" \
    --manager-url "http://127.0.0.1:$FLASK_PORT" --fresh-starts --sandbox-nice 0 \
    --events "$RUN/contraction/events.jsonl" ${LEARN_ARGS[@]+"${LEARN_ARGS[@]}"} > "$RUN/logs/contraction.log" 2>&1 &
  COORDINATOR=$!
  wait_for_port "$TVCACHE_CONTRACTION_PORT" 60 "contraction coordinator" || return 1
  echo "contractor: coordinator on $(hostname), cache $host:$TVCACHE_PORT, its own manager" | tee -a "$RUN/logs/run.txt"
}

stop_contraction() {
  # Stops the coordinator (it finishes the merge it is applying and stops its
  # sandboxes) and adds up what it did.
  [[ -n "${COORDINATOR:-}" ]] || return 0
  kill -TERM "$COORDINATOR" 2>/dev/null || true; wait "$COORDINATOR" 2>/dev/null || true
  if [[ -s "$RUN/contraction/events.jsonl" ]]; then
    "$VERL_PY" -m tvcache_workloads.bash.contraction summary "$RUN/contraction/events.jsonl" \
      --json "$RUN/contraction/summary.json" | tee -a "$RUN/logs/run.txt" || true
  fi
}

start_embedder() {
  # The embedding model, as one service on the node that runs veRL: every
  # rollout worker asks it instead of loading its own copy. It has its own
  # Python environment (setup.sh; ISSUES.md #28). Its port opens once the
  # model is loaded.
  EMBED_SERVICE=""
  [[ "$CACHE" == contraction ]] || return 0
  HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false \
    "$EMBED_PY" "$WORKLOADS/src/tvcache_workloads/bash/embedding.py" serve "$EMBEDDER" --port "$TVCACHE_EMBED_PORT" \
    > "$RUN/logs/embed.log" 2>&1 &
  EMBED_SERVICE=$!; PIDS+=("$EMBED_SERVICE")
  local waited=0
  until (exec 3<>"/dev/tcp/127.0.0.1/$TVCACHE_EMBED_PORT") 2>/dev/null; do
    if ! kill -0 "$EMBED_SERVICE" 2>/dev/null || (( waited >= 1800 )); then
      echo "embedding service ($EMBEDDER) did not start; last lines of logs/embed.log:" | tee -a "$RUN/logs/run.txt" >&2
      tail -n 5 "$RUN/logs/embed.log" | tee -a "$RUN/logs/run.txt" >&2
      exit 1
    fi
    sleep 2; waited=$(( waited + 2 ))
  done
  tail -n 1 "$RUN/logs/embed.log" | tee -a "$RUN/logs/run.txt"
}

stop_embedder() {
  [[ -n "$EMBED_SERVICE" ]] || return 0
  kill -TERM "$EMBED_SERVICE" 2>/dev/null || true; wait "$EMBED_SERVICE" 2>/dev/null || true
  tail -n 1 "$RUN/logs/embed.log" | tee -a "$RUN/logs/run.txt"   # how many commands it embedded
}

run_verl() {
  # 4. veRL
  if [[ -n "$RESUME_FROM" && ! -e "$RUN/checkpoints" ]]; then
    cp -al "$RESUME_FROM" "$RUN/checkpoints" 2>/dev/null || cp -r "$RESUME_FROM" "$RUN/checkpoints"
  fi
  # Tasks that cannot build on Perlmutter are in EXCLUDE_TASKS: fix-git clones a
  # GitHub repo that is gone (404); accelerate-maximal-square's base image has
  # uids above the rootless podman range.
  # shellcheck disable=SC2086
  "$VERL_PY" -m tvcache_workloads.bash.verl.dataset "$TASKS_ROOT" "$RUN/tasks.parquet" --exclude $EXCLUDE_TASKS
  COMMON=(
    algorithm.adv_estimator=grpo
    data.train_files="$RUN/tasks.parquet" data.val_files="$RUN/tasks.parquet"
    data.train_batch_size="$BATCH" data.max_prompt_length=2048 data.max_response_length="$MAX_TOKENS"
    data.filter_overlong_prompts=True data.seed="$SEED"
    actor_rollout_ref.model.path="$MODEL"
    # flash-attn is not installed (no wheel for torch 2.11 + CUDA 13), so use
    # PyTorch's SDPA. Remove-padding packs sequences and needs flash-attn's
    # varlen kernels to keep them apart, so it goes off too. vLLM is unaffected.
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.n="$ROLLOUTS" actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5
    # 1, like the actor's: each GPU gets BATCH x ROLLOUTS / N_GPUS samples and
    # veRL refuses a share that is not a multiple of this (ISSUES.md #34).
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    # Qwen3.5 writes tool calls as <tool_call><function=bash><parameter=command>...,
    # not as Hermes JSON; veRL's parser for that format is qwen3_coder.
    actor_rollout_ref.rollout.multi_turn.enable=True actor_rollout_ref.rollout.multi_turn.format=qwen3_coder
    # Thinking is on unless the chat template is told otherwise.
    +data.apply_chat_template_kwargs.enable_thinking="$([[ "$THINKING" == 1 ]] && echo True || echo False)"
    # Sample from the policy itself: GRPO's probability ratios are computed
    # against the untruncated distribution at temperature 1, so the model
    # card's serving settings (temperature 0.7, top-p 0.8, top-k 20) would bias
    # them. These are veRL's defaults, written out so a run records them.
    actor_rollout_ref.rollout.temperature="$TEMPERATURE" actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="$MAX_TURNS" actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$VERL_PKG/configs/tools.yaml"
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$VERL_PKG/configs/agent_loops.yaml"
    actor_rollout_ref.rollout.agent.default_agent_loop=tvcache_tool_agent
    reward.custom_reward_function.path="$VERL_PKG/reward.py" reward.custom_reward_function.name=compute_score
    trainer.nnodes=1 trainer.n_gpus_per_node="$N_GPUS" trainer.logger=[console]
    trainer.project_name=tvcache trainer.experiment_name="$(basename "$RUN")"
    trainer.default_local_dir="$RUN/checkpoints" trainer.save_freq="${SAVE_FREQ:-10}" trainer.max_actor_ckpt_to_keep=1 trainer.resume_mode=auto
  )
  # TVCache's step hooks (fork bank warm-up one batch ahead, step log): verl/trainer.py
  local entry=(-m verl.trainer.main_ppo)
  [[ "$MODE" == train ]] && { entry=(-m tvcache_workloads.bash.verl.train); COMMON+=(trainer.v1.trainer_mode=tvcache_sync); }
  if [[ "$MODE" == sample ]]; then
    EXTRA=(trainer.val_only=True trainer.val_before_train=True
           actor_rollout_ref.rollout.val_kwargs.n="$ROLLOUTS" actor_rollout_ref.rollout.val_kwargs.do_sample=True
           actor_rollout_ref.rollout.val_kwargs.temperature="$TEMPERATURE")
  else
    EXTRA=(trainer.total_epochs="$EPOCHS" trainer.val_before_train=False trainer.test_freq=-1)
    # Stop after this many steps in total (veRL checkpoints on the last step), to
    # split a run over several allocations. Each part needs its own RUN, since
    # dumps, checks and logs restart at 000; RESUME_FROM copies the previous
    # part's checkpoints/ into the new RUN and resume_mode=auto picks them up.
    if [[ -n "$TOTAL_STEPS" ]]; then EXTRA+=(trainer.total_training_steps="$TOTAL_STEPS"); fi
  fi
  set +e
  "$VERL_PY" "${entry[@]}" "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee "$RUN/logs/verl.log"
  VERL_STATUS=${PIPESTATUS[0]}
  set -e
  echo "veRL exited $VERL_STATUS" | tee -a "$RUN/logs/run.txt"
}

write_report() {
  # The run's one report: settings and outcome, training per epoch, the
  # testing plan's metrics, tvverify's findings (verl/stats.py). Written more
  # than once, so a run cut off by its time limit still has one.
  "$VERL_PY" -m tvcache_workloads.bash.verl.stats "$RUN" > "$RUN/logs/stats.log" 2>&1 || true
}

finish() {
  echo "peak memory: $(awk -F, 'NR>1 && $2!="NA" && $2+0>m {m=$2+0} END {print m+0}' "$RUN/logs/memory.csv") GB (job cgroup), most containers at once: $(awk -F, 'NR>1 && $4+0>m {m=$4+0} END {print m+0}' "$RUN/logs/memory.csv")" | tee -a "$RUN/logs/run.txt"

  if [[ "$TVCACHE_USE_CACHE" != 1 ]]; then
    # no cache: no snapshots to save for tvverify or to release
    echo "no cache: no snapshots to save or release" | tee -a "$RUN/logs/run.txt"
    echo "containers left: $($CONTAINER_CLI ps -q 2>/dev/null | wc -l)" | tee -a "$RUN/logs/run.txt"
    write_report
    return 0
  fi

  # 5. stop contraction (it finishes the merge it is applying and stops its
  #    sandboxes), and add up what it did. On a node of its own, the
  #    contractor does that when the client is done; wait for it, so the
  #    final dump has its last merge.
  stop_contraction
  if [[ "$CONTRACTION_NODE" == 1 ]]; then
    waited=0
    until [[ -e "$RUN/contraction.done" ]] || (( waited >= 600 )); do sleep 10; waited=$(( waited + 10 )); done
    [[ -e "$RUN/contraction.done" ]] || echo "server: no $RUN/contraction.done after $waited s; dumping anyway" | tee -a "$RUN/logs/run.txt"
  fi

  # 6. final dump (the sidecar dumps once more on SIGTERM, and stops the fork
  #    bank's unused sandboxes)
  kill -TERM "$SIDECAR"; wait "$SIDECAR" || true
  DUMPS=("$RUN"/dumps/dump_*.json)
  FINAL="${DUMPS[${#DUMPS[@]}-1]}"
  write_report

  # 7. tvverify runs afterwards in a job of its own (verify.sh), so this job
  #    and its GPU node end with training (ISSUES.md #33). Its snapshot check
  #    needs this run's snapshots, and their images live in this node's /tmp:
  #    the manager writes them to $RUN/snapshots first.
  if [[ "$VERIFY" == 1 ]]; then
    "$VERL_PY" - "$RUN/snapshots" <<'PY' 2>&1 | tee -a "$RUN/logs/run.txt" || true
import asyncio, os, sys, time
from tvcache_workloads.bash.manager_client import ManagerClient
async def go():
    started = time.time()
    try:
        saved = await ManagerClient(os.environ["TVCACHE_MANAGER_URL"]).save_snapshots(sys.argv[1])
    except Exception as error:
        print(f"snapshots not saved, so tvverify will check outputs only: {error}")
        return
    print(f"snapshots saved for tvverify: {saved['snapshots']} snapshots, {saved['images']} images, "
          f"{saved['bytes'] / 2**30:.1f} GB in {time.time() - started:.0f} s")
asyncio.run(go())
PY
  else
    echo "tvverify: off (VERIFY=0), so no snapshots are saved" | tee -a "$RUN/logs/run.txt"
  fi

  # 8. delete every snapshot this run's trie still holds (the sidecar is stopped,
  #    so this is the only drainer now)
  "$VERL_PY" - "$FINAL" <<'PY'
import asyncio, json, os, sys
from tvcache_workloads.bash.cache_admin import release_task_snapshots
from tvcache_workloads.bash.sandbox import SandboxConfig, TerminalBenchSandbox
sandbox = TerminalBenchSandbox.with_config(SandboxConfig(manager_url=os.environ["TVCACHE_MANAGER_URL"]))
port = int(os.environ["TVCACHE_PORT"])
async def go():
    for task in json.load(open(sys.argv[1])):
        released = await release_task_snapshots(task, sandbox, port=port)
        print(f"{task}: released {len(released)} snapshots")
asyncio.run(go())
PY
  leftover=$($CONTAINER_CLI images --filter label=com.docker.compose.project=tvcache-snapshot -q | wc -l)
  echo "snapshot images left: $leftover" | tee -a "$RUN/logs/run.txt"
  echo "containers left: $($CONTAINER_CLI ps -q 2>/dev/null | wc -l)" | tee -a "$RUN/logs/run.txt"
  # 9. the run's report (report.md, metrics.json); verify.sh adds tvverify's findings
  write_report
  echo "report: $RUN/report.md" | tee -a "$RUN/logs/run.txt"
  [[ "$VERIFY" != 1 ]] || echo "tvverify: not part of this job; bash $HERE/verify.sh $RUN (submit_hetjob.sh queues it)" | tee -a "$RUN/logs/run.txt"
}

VERL_STATUS=0
case "$ROLE" in
  all)
    export TVCACHE_HOST=127.0.0.1
    start_services
    start_embedder
    run_verl
    stop_embedder
    finish
    exit "$VERL_STATUS"
    ;;
  server)
    rm -f "$RUN/server.ready" "$RUN/server.failed"
    if ! start_services; then echo "services did not start on $(hostname)" > "$RUN/server.failed"; exit 1; fi
    echo "$(hostname)" > "$RUN/server.ready.tmp" && mv "$RUN/server.ready.tmp" "$RUN/server.ready"
    echo "server: ready on $(hostname); waiting for $RUN/client.done" | tee -a "$RUN/logs/run.txt"
    until [[ -e "$RUN/client.done" ]]; do sleep 30; done
    VERL_STATUS="$(cat "$RUN/client.done")"
    echo "server: client done (status $VERL_STATUS)" | tee -a "$RUN/logs/run.txt"
    finish
    ;;
  contractor)
    rm -f "$RUN/contraction.ready" "$RUN/contraction.failed" "$RUN/contraction.done"
    COORDINATOR=""
    if ! start_contractor; then echo "contraction did not start on $(hostname)" > "$RUN/contraction.failed"; exit 1; fi
    echo "$(hostname)" > "$RUN/contraction.ready.tmp" && mv "$RUN/contraction.ready.tmp" "$RUN/contraction.ready"
    until [[ -e "$RUN/client.done" ]]; do sleep 30; done
    stop_contraction
    echo "contraction sandboxes left: $($CONTAINER_CLI ps -q 2>/dev/null | wc -l)" | tee -a "$RUN/logs/run.txt"
    touch "$RUN/contraction.done"
    ;;
  client)
    connect_to_server
    start_embedder
    run_verl
    stop_embedder
    echo "$VERL_STATUS" > "$RUN/client.done"
    exit "$VERL_STATUS"
    ;;
esac
