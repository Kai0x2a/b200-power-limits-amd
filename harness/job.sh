#!/bin/bash
# Slurm entry (submit from the repo root): mkdir -p logs && sbatch -p <partition> --time=<limit> --gres=gpu:<n> -o logs/%j.out harness/job.sh <set> [<set> ...]
# Runs harness/run.sh once per usable GPU, in parallel, with GPU_RANK set (rank r reads cfg/<set>_r<r>.txt).
# SKIP_BUS: optional PCI bus-id prefix of a GPU to leave out (example: SKIP_BUS=00000000:43).
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" && [ -f harness/run.sh ] || { echo "submit from the repo root"; exit 2; }
nvidia-smi --query-gpu=index,pci.bus_id,temperature.gpu,power.draw,clocks.sm,power.limit --format=csv,noheader
mapfile -t GOOD < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | { if [ -n "${SKIP_BUS:-}" ]; then grep -vi "$SKIP_BUS"; else cat; fi; } | cut -d, -f1)
[ ${#GOOD[@]} -eq 0 ] && { echo "no usable GPU"; exit 3; }
echo "GPUs: ${GOOD[*]}"; date
mkdir -p logs
for r in "${!GOOD[@]}"; do
  ( export CUDA_VISIBLE_DEVICES=${GOOD[$r]} GPU_RANK=$r
    bash harness/run.sh "$@" > logs/${SLURM_JOB_ID}_r$r.log 2>&1 ) &
done
wait; echo "JOB EXIT"; date
