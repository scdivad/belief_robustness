#!/bin/bash
# The official Jacobian lens (anthropics/jacobian-lens; the pre-fitted Llama-3.1-8B-Instruct lens of neuronpedia/jacobian-lens) applied
# to the simple3 direction (Llama-3.1-8B-Instruct, inline layout), two GPU jobs on one GPU, no scheduler assumptions:
#   1. exp_jlens_cumulative.py: the lens of the true cumulative change of the residual at the document's tokens, every layer, strengths
#      0.25 / 0.5 / 1 / 1.5 / 2, 40 law prompts
#   2. exp_jlens_causal.py: causal tests of the "quoted material" and "cut-off text" readings with the paper's clamp and steer
#      interventions, scored by the law's influence remaining on the 112 held-out law prompts, with controls and a positive control
# (The lens of each layer's own vector needs no GPU and was run on the project machine.)
# Run from anywhere:  bash cluster/run_jlens_simple3.sh > logs/jlens_simple3.out 2>&1      (SMOKE=1 first)
# Needs: the reference library (pip install git+https://github.com/anthropics/jacobian-lens) or JLENS_SRC=<a clone>;
# the lens file (downloaded here from Hugging Face unless LENS is set); BASE_PATH (default meta-llama/Llama-3.1-8B-Instruct), HF_HOME.
# Output: extras/mechanism/results/raw/exp_jlens_cumulative_llama31-inline-simple3.{json,pt}, exp_jlens_causal_llama31-inline-simple3.json
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs extras/mechanism/results/raw lens
export PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct}
export VEC=$ROOT/direction/results/models/direction_llama31-inline-simple3/vectors.pt
PY=${PY:-python}
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo ?), model $BASE_PATH, start $(date -u +%H:%M) UTC"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.is_available())"
$PY -c "import jlens; print('jlens', jlens.__file__)" 2>/dev/null || [ -n "$JLENS_SRC" ] || { echo "install the reference library: pip install git+https://github.com/anthropics/jacobian-lens (or set JLENS_SRC)"; exit 1; }
if [ -z "$LENS" ]; then
  LENS=$ROOT/lens/llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt
  [ -f $LENS ] || $PY -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('neuronpedia/jacobian-lens', 'llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt', local_dir='$ROOT/lens'))"
fi
export LENS; echo "lens $LENS ($(du -h $LENS | cut -f1))"
if [ -n "$SMOKE" ]; then
  LIMIT=2 BETAS=1 LABEL=_llama31-inline-simple3_smoke $PY -u extras/mechanism/scripts/exp_jlens_cumulative.py
  LIMIT=4 ONLY="own vector" LABEL=_llama31-inline-simple3_smoke $PY -u extras/mechanism/scripts/exp_jlens_causal.py
else
  echo "== cumulative $(date -u +%H:%M) UTC"
  LIMIT=40 BETAS=0.25,0.5,1,1.5,2 LABEL=_llama31-inline-simple3 $PY -u extras/mechanism/scripts/exp_jlens_cumulative.py
  echo "== causal $(date -u +%H:%M) UTC"
  LIMIT=112 LABEL=_llama31-inline-simple3 $PY -u extras/mechanism/scripts/exp_jlens_causal.py
fi
echo "JLENS_RUN_DONE $(date -u +%H:%M) UTC"
