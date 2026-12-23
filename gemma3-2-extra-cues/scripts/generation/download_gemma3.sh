#!/bin/bash
# Gemma-3-27B-it at the paper's revision (55 GB, GATED). Needs HF_TOKEN in the environment
# of this one call (srun, never sbatch, so the token is not stored with a queued job).
# Nothing here writes the token to disk.
source /nfs_home/users/dhruvk/Indic_Eval_awareness/IndicEvalAwareness/revision/gen/env.sh
export CUDA_VISIBLE_DEVICES=""
[ -n "$HF_TOKEN" ] || { echo "HF_TOKEN not set"; exit 2; }
cd $HF_HUB_CACHE
R=005ad3404e59d6023443cb575daa05336842228a
$(dirname $PY)/hf download google/gemma-3-27b-it --revision $R \
   --include "*.json" --include "*.safetensors" --include "tokenizer.model"
echo "DOWNLOAD_EXIT=$?"
S=$HF_HUB_CACHE/models--google--gemma-3-27b-it/snapshots/$R
n=$(ls $S/*.safetensors 2>/dev/null | wc -l); echo "safetensors shards: $n (expect 12)"
for f in config.json generation_config.json tokenizer.json tokenizer.model tokenizer_config.json chat_template.json model.safetensors.index.json; do
  [ -e $S/$f ] || { echo "MISSING $f"; exit 1; }; done
du -shL $S
echo DOWNLOAD_COMPLETE
