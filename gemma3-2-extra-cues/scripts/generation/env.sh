# Source in every generation job. Uses the alignment-faking project's vLLM env
# READ-ONLY (user decision 2026-12-22); every cache stays inside this project.
P=/nfs_home/users/dhruvk/Indic_Eval_awareness
C=$P/.cache
export PY=/nfs_home/users/dhruvk/indic_alignment_faking/env/bin/python
export HOME=$C/home XDG_CACHE_HOME=$C/xdg VLLM_CACHE_ROOT=$C/vllm \
       HF_HOME=$C/huggingface HF_HUB_CACHE=$C/huggingface/hub \
       TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor \
       PIP_CACHE_DIR=$C/pip TORCH_HOME=$C/torch
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn \
       PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
mkdir -p $HOME $XDG_CACHE_HOME $VLLM_CACHE_ROOT $HF_HUB_CACHE $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR
ulimit -S -v unlimited
# FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which the compute nodes lack
# (smoke job 23773). Decoding is greedy, so the plain PyTorch sampler gives the same tokens.
export VLLM_USE_FLASHINFER_SAMPLER=0
