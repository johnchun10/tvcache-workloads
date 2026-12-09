#!/usr/bin/env bash
# Builds $TVROOT/embed-env.tar, which train_pilot.sh unpacks into node-local
# /tmp for contraction runs (STAGE_ENV), as pack_env.sh does for verl-env.
# Started from $SCRATCH, the embedding service's imports took over 15 min and
# the run stopped at startup (job 62899458, 2026-12-08).
#
# The copy is a standalone conda env (not a venv over verl-env), built where
# jobs unpack it, /tmp/$USER-embed/embed-env, with the versions of the existing
# embed-env:
#
#   $TVROOT/embed-env/bin/python -m pip freeze > $TVROOT/embed-env.freeze.txt
#   bash pack_embed_env.sh [freeze file]    # on a login node; /tmp is per node
set -euo pipefail
source "$(dirname "$0")/env.sh"
FREEZE="${1:-$TVROOT/embed-env.freeze.txt}"
STAGE="/tmp/$USER-embed"
[[ -s "$FREEZE" ]] || { echo "no $FREEZE (see the usage above)" >&2; exit 2; }
[[ ! -e "$STAGE" ]] || { echo "$STAGE exists; remove it first" >&2; exit 1; }
command -v conda >/dev/null || module load conda 2>/dev/null || true
command -v conda >/dev/null || { echo "conda missing: module load conda" >&2; exit 1; }
mkdir -p "$STAGE"
PIP_CACHE_DIR="$STAGE/pip-cache" CONDA_PKGS_DIRS="$STAGE/conda-pkgs" \
  conda create -q -y -p "$STAGE/embed-env" --override-channels -c conda-forge python=3.12
PY="$STAGE/embed-env/bin/python"
grep -vE '^(-e |#)| @ file://|^nersc-' "$FREEZE" > "$STAGE/requirements.txt"
export PIP_CACHE_DIR="$STAGE/pip-cache"
"$PY" -m pip install -q --upgrade pip
# torch/torchvision are the CPU builds (+cpu), which only the PyTorch index has
"$PY" -m pip install -q -r "$STAGE/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu
HF_HOME="${HF_HOME:-$TVROOT/cache/huggingface}" "$PY" "$TVROOT/tvcache-workloads/src/tvcache_workloads/bash/embedding.py" check
rm -rf "$STAGE/pip-cache" "$STAGE/conda-pkgs" "$STAGE/requirements.txt"
tar -cf "$TVROOT/embed-env.tar.tmp" -C "$STAGE" embed-env
mv "$TVROOT/embed-env.tar.tmp" "$TVROOT/embed-env.tar"
ls -la "$TVROOT/embed-env.tar"
echo "packed; $STAGE/embed-env stays for testing on this node (rm -rf $STAGE when done)"
