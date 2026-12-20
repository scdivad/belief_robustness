#!/bin/bash
# Top-activating examples of the simple3 direction on the FULL pile-10k corpus (all 10,000 documents, first 256 tokens) and this project's
# texts, sharded across GPUs (extras/mechanism/scripts/exp_topact_direction.py, then merge_topact_shards.py). Top and bottom 60 per layer,
# exact duplicates dropped, 16 random control directions per layer.
#   One node, all its GPUs:   bash cluster/run_topact_full.sh                 (one shard per visible GPU, then the merge)
#   Many jobs, one GPU each:  SHARD=k NSHARDS=N bash cluster/run_topact_full.sh   for k = 0..N-1, then:   MERGE_ONLY=1 NSHARDS=N bash cluster/run_topact_full.sh
# The shards are independent; any NSHARDS works. Model: BASE_PATH (default meta-llama/Llama-3.1-8B-Instruct). pile-10k is downloaded
# into the Hugging Face cache if missing (about 30 MB). Output: extras/mechanism/results/raw/exp_topact_direction_llama31-inline-simple3_full.json
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs extras/mechanism/results/raw
export PROMPT_FMT=inline BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct} N_PILE=10000 PILE_MIN_CHARS=0 SEQ=256 N_Q=150 TOPN=60 N_RAND=16 BS=${BS:-16}
export VEC=$ROOT/direction/results/models/direction_llama31-inline-simple3/vectors.pt LABEL=_llama31-inline-simple3_full
PY=${PY:-python}; R=extras/mechanism/results/raw
merge() {
  files=$(for k in $(seq 0 $((NSHARDS - 1))); do printf "%s/exp_topact_direction%s_shard%02dof%02d.json " $R $LABEL $k $NSHARDS; done)
  $PY extras/mechanism/scripts/merge_topact_shards.py $files $R/exp_topact_direction$LABEL.json
  echo "TOPACT_FULL_DONE $(date -u +%H:%M) UTC"
}
if [ -n "$MERGE_ONLY" ]; then merge; exit 0; fi
$PY -c "import sys; sys.path.insert(0, 'extras/mechanism/scripts'); from corpus_util import pile_texts; print('pile-10k documents:', len(pile_texts(10000, min_chars=0)))" 2>/dev/null \
  || $PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('NeelNanda/pile-10k', repo_type='dataset'))"
if [ -n "$SHARD" ]; then   # one shard in this job
  : "${NSHARDS:?set NSHARDS with SHARD}"
  SHARD=$SHARD NSHARDS=$NSHARDS $PY -u extras/mechanism/scripts/exp_topact_direction.py > logs/topact_full_shard$(printf %02d $SHARD).log 2>&1
  echo "SHARD_DONE $SHARD of $NSHARDS"; exit 0
fi
NG=$($PY -c "import torch; print(torch.cuda.device_count())"); NSHARDS=${NSHARDS:-$NG}
echo "start $(date -u +%H:%M) UTC: $NSHARDS shards on $NG GPUs"
for k in $(seq 0 $((NSHARDS - 1))); do
  g=$((k % NG)); CUDA_VISIBLE_DEVICES=$g HIP_VISIBLE_DEVICES=$g SHARD=$k NSHARDS=$NSHARDS $PY -u extras/mechanism/scripts/exp_topact_direction.py > logs/topact_full_shard$(printf %02d $k).log 2>&1 &
done
wait
grep -L TOPACT_DONE logs/topact_full_shard*.log && { echo "a shard failed (logs above have no TOPACT_DONE)"; exit 1; } || true
merge
