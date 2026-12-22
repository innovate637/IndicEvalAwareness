#!/bin/bash
# Run a revision analysis script as a short SLURM CPU job (never on the login node).
# Usage: revision/run_cpu.sh <suffix> <script.py> [args...]
suffix=$1; shift
cd "$(dirname "$0")/.."
exec srun --job-name=<JOB_PREFIX>_${suffix} \
  --partition=cpu-short --time=00:30:00 --mem=16G --cpus-per-task=2 \
  bash -c 'ulimit -S -v unlimited; export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2; exec <PYTHON_ENV>/bin/python "$@"' _ "$@"
