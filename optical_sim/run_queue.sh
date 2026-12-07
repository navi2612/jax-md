#!/bin/bash
# Run one grid of sweep_collective.py on the chosen GPUs, then the analysis.
#
#   ./run_queue.sh <grid> [workers_per_gpu] [gpus]   e.g.  ./run_queue.sh b7 3 0
#
# gpus: comma-separated GPU ids, default 0 (the other GPU stays free for other work);
# "0,1" uses both. Worker i of n runs every n-th point of the grid
# (sweep_collective.py --worker i/n) on the (i % n_gpus)-th of these GPUs.
# Finished runs are skipped, so the same command resumes after a crash.
# Start it detached so that it survives the end of the ssh session:
#
#   setsid nohup ./run_queue.sh b7 3 0 > /dev/null 2>&1 &
#
# Logs: results/<batch>/queue.log (start / end) and sweep_w<i>.log (one per worker).
cd "$(dirname "$0")" || exit 1
GRID=${1:?usage: run_queue.sh <grid> [workers_per_gpu] [gpus]}
PER_GPU=${2:-3}
IFS=, read -ra GPU_IDS <<< "${3:-0}"
PY=${PY:-$HOME/miniconda/envs/optsim-gp/bin/python}

N_GPU=${#GPU_IDS[@]}
N=$((N_GPU * PER_GPU))
FOLDER=$("$PY" -c "import os; os.environ['JAX_PLATFORMS']='cpu'; \
import sweep_collective as s; print(s.GRIDS['$GRID'][0])") || exit 1
OUT=results/$FOLDER
mkdir -p "$OUT"
log() { echo "$(date) queue: $*" >> "$OUT/queue.log"; }

log "grid $GRID on $(hostname): GPU ${GPU_IDS[*]} x $PER_GPU workers, git $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
pids=()
for ((i = 0; i < N; i++)); do
    CUDA_VISIBLE_DEVICES=${GPU_IDS[$((i % N_GPU))]} JAX_PLATFORMS=cuda,cpu OPTSIM_X64=0 \
        XLA_PYTHON_CLIENT_MEM_FRACTION=$(awk "BEGIN {print 0.9 / $PER_GPU}") \
        "$PY" sweep_collective.py --grid "$GRID" --worker "$i/$N" > "$OUT/sweep_w$i.log" 2>&1 &
    pids+=($!)
    sleep 20
done
wait "${pids[@]}"
log "workers ended"

CPUS=$(( $(nproc) / 2 ))
JAX_PLATFORMS=cpu OPTSIM_X64=0 "$PY" analysis.py "$OUT" "$CPUS" > "$OUT/analysis.log" 2>&1
JAX_PLATFORMS=cpu OPTSIM_X64=0 "$PY" analysis.py --structure "$OUT" "$CPUS" >> "$OUT/analysis.log" 2>&1
log "all done"
