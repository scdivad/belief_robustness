#!/bin/bash
# The Jacobian-lens-style readout of the simple3 direction (Llama-3.1-8B-Instruct, inline layout), every layer on its own and all layers
# together, at strengths 0.25 / 0.5 / 1 / 1.5 / 2, read at the document's own tokens on the 40 first law prompts
# (extras/mechanism/scripts/exp_jlens_direction.py with PER_LAYER=1 DOC_ONLY=1). One GPU, no scheduler assumptions.
# Run from anywhere:  bash cluster/run_jlens_simple3.sh > logs/jlens_simple3.out 2>&1      (SMOKE=1 for a two-minute check first)
# Model: BASE_PATH (Hugging Face id or a local snapshot path; default meta-llama/Llama-3.1-8B-Instruct), HF_HOME for the cache.
# Output: extras/mechanism/results/raw/exp_jlens_direction_llama31-inline-simple3_perlayer.json (smoke: ..._smoke.json)
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs extras/mechanism/results/raw
export PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct} PER_LAYER=1 DOC_ONLY=1
export VEC=$ROOT/direction/results/models/direction_llama31-inline-simple3/vectors.pt
PY=${PY:-python}
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo ?), model $BASE_PATH, start $(date -u +%H:%M) UTC"
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.is_available())"
if [ -n "$SMOKE" ]; then
  LIMIT=8 SCALES=1 LABEL=_llama31-inline-simple3_perlayer_smoke $PY -u extras/mechanism/scripts/exp_jlens_direction.py
else
  LIMIT=40 SCALES=0.25,0.5,1,1.5,2 LABEL=_llama31-inline-simple3_perlayer $PY -u extras/mechanism/scripts/exp_jlens_direction.py
fi
echo "JLENS_RUN_DONE $(date -u +%H:%M) UTC"
