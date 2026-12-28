#!/bin/bash
#SBATCH -J trizalgarg_2024A2PS0338P_eval_awareness_judge_qwen25_openrouter
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen/logs/%x_%j.out
source /nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen/env.sh
export HF_HUB_OFFLINE=1
cd /nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
$PY -I judge_a1.py "$@"
