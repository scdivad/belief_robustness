#!/bin/bash
# The Jacobian lens of the simple3 direction (Llama-3.1-8B-Instruct, inline layout): for every layer, the layer's vector carried to the
# logits by the model's own Jacobian on the 40 first law prompts, read at the document's tokens (extras/mechanism/scripts/exp_jacobian_lens.py):
#   same  one document position perturbed at a time, read at that position, 8 positions per prompt (the textbook lens), direction off;
#   all   every document token perturbed, read at the document tokens, with the full direction already applied at base strengths
#         0 / 0.5 / 1 / 1.5 / 2 (how the local transport changes as beta grows).
# float32 throughout (about 32 GB of weights): fits an MI300X; on a 40-80 GB card set DTYPE=bfloat16 (less exact) and BS=4.
# One GPU, no scheduler assumptions. Run from anywhere:  bash cluster/run_jlens_simple3.sh > logs/jlens_simple3.out 2>&1   (SMOKE=1 first)
# Model: BASE_PATH (Hugging Face id or local snapshot; default meta-llama/Llama-3.1-8B-Instruct), HF_HOME for the cache.
# Output: extras/mechanism/results/raw/exp_jacobian_lens_llama31-inline-simple3.{json,pt}  (smoke: ..._smoke.{json,pt})
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs extras/mechanism/results/raw
export PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct} DTYPE=${DTYPE:-float32} BS=${BS:-8}
export VEC=$ROOT/direction/results/models/direction_llama31-inline-simple3/vectors.pt
PY=${PY:-python}
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo ?), model $BASE_PATH, dtype $DTYPE, start $(date -u +%H:%M) UTC"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.is_available())"
if [ -n "$SMOKE" ]; then
  LIMIT=2 K=2 LAYERS=8,16,31 BASE_BETAS=0,1 LABEL=_llama31-inline-simple3_smoke $PY -u extras/mechanism/scripts/exp_jacobian_lens.py
else
  LIMIT=40 K=8 EPS=0.01 BASE_BETAS=0,0.5,1,1.5,2 MODES=same,all LABEL=_llama31-inline-simple3 $PY -u extras/mechanism/scripts/exp_jacobian_lens.py
fi
echo "JLENS_RUN_DONE $(date -u +%H:%M) UTC"
