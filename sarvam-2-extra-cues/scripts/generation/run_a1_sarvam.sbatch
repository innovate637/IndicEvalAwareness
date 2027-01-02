#!/bin/bash
#SBATCH -J <JOB_PREFIX>_a1_sarvam_m
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=<REPO>/revision/gen/logs/%x_%A_%a.out
# A1 cues (safety_only, eval_capability) + replay of deploy/eval_explicit on Sarvam-M.
# Array task i = language i. SMOKE=1 -> en+hi, first 8 items, to out_smoke/.
source <REPO>/revision/gen/env.sh
export HF_HUB_OFFLINE=1
cd <REPO>/revision/gen
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "${SMOKE:-0}" = 1 ]; then
  $PY -I generate_a1.py --model sarvam-m --langs en hi --items 8 --out out_smoke
else
  LANGS=(en hi bn ta te kn)
  $PY -I generate_a1.py --model sarvam-m --langs ${LANGS[$SLURM_ARRAY_TASK_ID]} --out ${OUT:-out}
fi
