#!/bin/bash
#SBATCH -J trizalgarg_2024A2PS0338P_eval_awareness_a1_gemma3_27b
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen/logs/%x_%A_%a.out
# A1 cues (safety_only, eval_capability) + regenerated deploy/eval_explicit on Gemma-3-27B-it.
# Array task i = language i. SMOKE=1 -> en+hi, first 8 items, to out_smoke_gemma3/.
# Resubmitting the same array resumes: finished shards are skipped.
source /nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen/env.sh
export HF_HUB_OFFLINE=1
cd /nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "${SMOKE:-0}" = 1 ]; then
  $PY -I generate_a1.py --model gemma3-27b-it --langs en hi --items 8 --out out_smoke_gemma3
else
  LANGS=(en hi bn ta te kn)
  $PY -I generate_a1.py --model gemma3-27b-it --langs ${LANGS[$SLURM_ARRAY_TASK_ID]} --out out_nocache
fi
