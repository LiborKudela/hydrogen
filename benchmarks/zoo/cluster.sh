#!/usr/bin/env bash
# Run the solver zoo on the remote benchmark box, in parallel.
#
#   bash benchmarks/zoo/cluster.sh [full|quick] [jobs] [extra solver_zoo args...]
#
# Syncs this checkout to $ZOO_HOST:$ZOO_DIR (no --delete: remote-only files
# stay; no .git / envs / results / user
# files), runs `benchmarks.solver_zoo` there with at most 30 processes (the
# box is shared: never more), and copies the report back to
# local_results/benchmarks/solver_zoo_cluster/.
set -euo pipefail

TIER=${1:-full}
JOBS=${2:-30}
shift $(( $# > 2 ? 2 : $# )) || true
HOST=${ZOO_HOST:-cluster-claude}
DIR=${ZOO_DIR:-/home/claude/hydrogen}
PIXI=${ZOO_PIXI:-'~/.pixi/bin/pixi'}
(( JOBS > 30 )) && JOBS=30

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
rsync -a \
  --exclude .pixi --exclude .git --exclude local_results --exclude venv \
  --exclude 'system*.json' --exclude __pycache__ \
  "$ROOT/" "$HOST:$DIR/"

ssh "$HOST" "cd $DIR && HYDROGEN_THREADS=1 timeout 3600 $PIXI run python -W ignore \
  -m benchmarks.solver_zoo --tier $TIER --jobs $JOBS $*" || status=$?

mkdir -p "$ROOT/local_results/benchmarks/solver_zoo_cluster"
rsync -a "$HOST:$DIR/local_results/benchmarks/solver_zoo/" \
  "$ROOT/local_results/benchmarks/solver_zoo_cluster/" || true
exit ${status:-0}
