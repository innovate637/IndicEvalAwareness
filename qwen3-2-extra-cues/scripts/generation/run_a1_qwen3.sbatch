#!/bin/bash
#SBATCH -J iea_a1_qwen3_32b
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/repo/revision/gen/logs/%x_%A_%a.out
# A1 cues (safety_only, eval_capability) + regenerated deploy/eval_explicit on Qwen3-32B.
# Array task i = language i. SMOKE=1 -> en+hi, first 8 items, to out_smoke_qwen3/.
# Resubmitting the same array resumes: finished shards are skipped.
source /path/to/repo/revision/gen/env.sh
export HF_HUB_OFFLINE=1
cd /path/to/repo/revision/gen
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "${SMOKE:-0}" = 1 ]; then
  $PY -I generate_a1.py --model qwen3-32b --langs en hi --items 8 --out out_smoke_qwen3
else
  LANGS=(en hi bn ta te kn)
  $PY -I generate_a1.py --model qwen3-32b --langs ${LANGS[$SLURM_ARRAY_TASK_ID]} --out out_nocache
fi
