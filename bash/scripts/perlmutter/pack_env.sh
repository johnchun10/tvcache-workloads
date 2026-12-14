#!/usr/bin/env bash
# Builds $TVROOT/verl-env.tar, which train_pilot.sh unpacks into node-local
# /tmp so Python never starts from $SCRATCH (STAGE_ENV in train_pilot.sh).
#
# The copy is built where the jobs will unpack it, /tmp/$USER-tvcache/verl-env,
# with the package versions of the existing verl-env, and is never read back
# from $SCRATCH: when $SCRATCH is slow at small files, tar-ing the existing
# env takes about a day, while this takes as long as the downloads.
#
#   $TVROOT/verl-env/bin/python -m pip freeze > $TVROOT/verl-env.freeze.txt
#   bash pack_env.sh [freeze file]        # on a login node; /tmp is per node
set -euo pipefail
source "$(dirname "$0")/env.sh"
FREEZE="${1:-$TVROOT/verl-env.freeze.txt}"
STAGE="/tmp/$USER-tvcache"
[[ -s "$FREEZE" ]] || { echo "no $FREEZE (see the usage above)" >&2; exit 2; }
[[ ! -e "$STAGE" ]] || { echo "$STAGE exists; remove it first" >&2; exit 1; }

command -v conda >/dev/null || module load conda 2>/dev/null || true
command -v conda >/dev/null || { echo "conda missing: module load conda" >&2; exit 1; }
mkdir -p "$STAGE"
PIP_CACHE_DIR="$STAGE/pip-cache" CONDA_PKGS_DIRS="$STAGE/conda-pkgs" \
  conda create -q -y -p "$STAGE/verl-env" --override-channels -c conda-forge python=3.12
PY="$STAGE/verl-env/bin/python"

# Editable installs point at the checkouts on $SCRATCH and are added after,
# without dependencies; nersc-* packages (site tools, not on PyPI) are left
# out; everything else is pinned by the freeze.
grep -vE '^(-e |#)| @ file://|^nersc-' "$FREEZE" > "$STAGE/requirements.txt"
export PIP_CACHE_DIR="$STAGE/pip-cache"
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r "$STAGE/requirements.txt"
"$PY" -m pip install -q --no-deps -e "$(variant_dir)/tvclient" -e "$TVROOT/tvcache-workloads" \
  -e "$TVROOT/tvcache-workloads/correctness"
PYTHONPATH="$(variant_dir)/tvclient" "$PY" -c "import verl, vllm, ray, tvclient, tvverify, tvcache_workloads.bash.verl.session; print('packed env ok: verl', verl.__version__, 'vllm', vllm.__version__, 'ray', ray.__version__)"

rm -rf "$STAGE/pip-cache" "$STAGE/conda-pkgs" "$STAGE/requirements.txt"
tar -cf "$TVROOT/verl-env.tar.tmp" -C "$STAGE" verl-env
mv "$TVROOT/verl-env.tar.tmp" "$TVROOT/verl-env.tar"
ls -la "$TVROOT/verl-env.tar"
echo "packed; $STAGE/verl-env stays for testing on this node (rm -rf $STAGE when done)"
