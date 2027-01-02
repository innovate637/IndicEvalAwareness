#!/bin/bash
#SBATCH -J iea_judge_qwen25_openrouter
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/repo/revision/gen/logs/%x_%j.out
source /path/to/repo/revision/gen/env.sh
export HF_HUB_OFFLINE=1
cd /path/to/repo/revision/gen
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
$PY -I judge_a1.py "$@"
