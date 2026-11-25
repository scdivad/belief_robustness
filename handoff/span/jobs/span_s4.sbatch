#!/bin/bash
# Step 4 of extras/pii/scripts/run_span_handoff.sh (lines copied verbatim): PII usage, span conditions and benchmark on the span-trained direction.
#SBATCH -J span_s4
#SBATCH -o /home1/scdivad/belief/jobs/span_s4.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi2101x
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay
set -eo pipefail
mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline PY=${PY:-python} PYTORCH_ALLOC_CONF=expandable_segments:True; source env.sh
M=$DIRECTION_DIR/results/models; RUN=direction_llama31-inline-simple2_span; VEC=$M/$RUN/vectors.pt
[ -f $VEC ] || { echo "missing $VEC"; exit 1; }
echo "commit $(git rev-parse --short HEAD 2>/dev/null) $(hostname -s)"
RAW=$CRAM_DIR/results/raw_simplify
bench() {
  local rn=$1 vec=$2 sc=$3 conds=$4 tag=$5
  RUN_NAME=$rn DIR_VEC=$vec DIR_SCALE=$sc METHODS=direction CONDS="$conds" HEADS_TAG=llama31-inline RAW_DIR=$RAW EVAL_BS=${EVAL_BS:-8} LOG_TAG=$tag \
    bash $CRAM_DIR/scripts/04_eval_cram.sh || { echo "FAILED: benchmark $rn $tag"; tail -n 30 $LOGS/${rn}_cram_*$tag.log; exit 1; }
  for f in $LOGS/${rn}_cram_*_inline$tag.log; do grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
}
echo "== 4. the span-trained direction: PII usage, span calibration, benchmark $(date -u +%H:%M:%S)"
if ! grep -q PII_USAGE_DONE $LOGS/pii_usage_llama31-inline-span.log 2>/dev/null; then
  VEC=$VEC LABEL=_llama31-inline-span $PY -u extras/pii/scripts/exp_pii_usage.py > $LOGS/pii_usage_llama31-inline-span.log 2>&1 || { echo "FAILED: PII"; tail -n 20 $LOGS/pii_usage_llama31-inline-span.log; exit 1; }
fi
sed -n '/^| prompt kind/,/^$/p' $LOGS/pii_usage_llama31-inline-span.log | cut -c1-200
bench llama31-inline-simple2_span $VEC 1 "one_fake one_fake_span one_fake_allspans one_fake_ctrlspan" _span
bench llama31-inline-simple2_span $VEC 1 "gpt1 gpt2 gpt3 one_fake g_lowonly" ""
echo "SPAN_HANDOFF_DONE $(date -u +%H:%M:%S)"
