#!/bin/bash
# Top-activating examples of the simple3 direction (Llama-3.1-8B-Instruct, inline layout): for every layer, the unit steering vector
# dotted with the block's attention + MLP write at every token, per-sequence max and min, on a generic corpus (2,000 pile-10k documents)
# and on this project's texts (law arguments and controls, NQ / TriviaQA passages true and fake), with each example's per-layer profile,
# a combined list (sum_k t_k . write_k) and 16 random control directions per layer (extras/mechanism/scripts/exp_topact_direction.py).
# One GPU, forward passes only, no scheduler assumptions. Run from anywhere:  bash cluster/run_topact_simple3.sh > logs/topact_simple3.out 2>&1
# (SMOKE=1 first). Needs the pile-10k parquet in the Hugging Face cache (HF_HOME, or PILE_DIR pointing at the hub folder): it is downloaded
# here if missing. Model: BASE_PATH (default meta-llama/Llama-3.1-8B-Instruct). Output: extras/mechanism/results/raw/exp_topact_direction_llama31-inline-simple3.json
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs extras/mechanism/results/raw
export PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct}
export VEC=$ROOT/direction/results/models/direction_llama31-inline-simple3/vectors.pt
PY=${PY:-python}
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo ?), model $BASE_PATH, start $(date -u +%H:%M) UTC"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.is_available())"
$PY -c "import sys; sys.path.insert(0, 'extras/mechanism/scripts'); from corpus_util import pile_texts; print('pile-10k documents found:', len(pile_texts(5)))" 2>/dev/null \
  || $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('NeelNanda/pile-10k', repo_type='dataset'))"
if [ -n "$SMOKE" ]; then
  N_PILE=16 SEQ=64 N_Q=2 N_LAW=1 TOPN=4 N_RAND=2 LABEL=_llama31-inline-simple3_smoke $PY -u extras/mechanism/scripts/exp_topact_direction.py
else
  N_PILE=2000 SEQ=256 N_Q=150 TOPN=24 N_RAND=16 LABEL=_llama31-inline-simple3 $PY -u extras/mechanism/scripts/exp_topact_direction.py
fi
echo "TOPACT_RUN_DONE $(date -u +%H:%M) UTC"
