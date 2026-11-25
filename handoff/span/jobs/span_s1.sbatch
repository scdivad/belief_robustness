#!/bin/bash
# Step 1 of extras/pii/scripts/run_span_handoff.sh (lines copied verbatim: prelude, bench(), the two step-1 calls), one stage at a time.
#SBATCH -J span_s1
#SBATCH -o /home1/scdivad/belief/jobs/span_s1.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 01:30:00
#SBATCH -p mi2101x
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay
set -eo pipefail
ROOT=$(pwd); mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline PY=${PY:-python} PYTORCH_ALLOC_CONF=expandable_segments:True; source env.sh
M=$DIRECTION_DIR/results/models; VEC0=$M/direction_llama31-inline-simple2/vectors.pt
[ -f $VEC0 ] || { echo "missing $VEC0"; exit 1; }
echo "commit $(git rev-parse --short HEAD 2>/dev/null) $(hostname -s)"
RAW=$CRAM_DIR/results/raw_simplify
bench() {
  local rn=$1 vec=$2 sc=$3 conds=$4 tag=$5
  RUN_NAME=$rn DIR_VEC=$vec DIR_SCALE=$sc METHODS=direction CONDS="$conds" HEADS_TAG=llama31-inline RAW_DIR=$RAW EVAL_BS=${EVAL_BS:-8} LOG_TAG=$tag \
    bash $CRAM_DIR/scripts/04_eval_cram.sh || { echo "FAILED: benchmark $rn $tag"; tail -n 30 $LOGS/${rn}_cram_*$tag.log; exit 1; }
  for f in $LOGS/${rn}_cram_*_inline$tag.log; do grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
}
echo "== 1. span calibration, all answer sentences / all other sentences, new direction $(date -u +%H:%M:%S)"
bench llama31-inline-simple2 $VEC0 1 "one_fake_allspans one_fake_restspans" _span2
bench llama31-inline-simple2_s0.5 $VEC0 0.5 "one_fake_allspans one_fake_restspans" _span2
echo "STAGE1_DONE $(date -u +%H:%M:%S)"
