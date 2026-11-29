#!/bin/bash
# One Llama-3 cell of the simplified recipe, end to end, on one GPU, no scheduler assumptions:
#   1. cluster/run_cell_simplify.sh   rows (direction/scripts/01_build_rows.sh), a training smoke, training (02_train.sh) and the
#                                      direction's CrAM benchmarks (04_eval_cram.sh, direction only)
#   2. no defence and CrAM on this branch's tokenisation (04_eval_cram.sh, METHODS="no_defence cram"), under RUN_NAME <cell>-baselines1bos
#   3. the discount-law sweep of the new direction (law/scripts/multi_doc_scaling.py, nine strengths), copied to law/results/raw_simplify/
# Settings: MODEL (llama3), PROMPT_FMT (inline | ipython); the model location as in env.sh (BASE_PATH a Hugging Face id or a local
# snapshot path; HF_HOME for the cache). Run from anywhere: MODEL=llama3 PROMPT_FMT=inline bash cluster/run_llama3_cell.sh > logs/cell_llama3-inline.out 2>&1
# Measured on one H100 for the Llama-3.1 cells: rows 37 min, training 25, direction benchmarks 8, baselines about 25, law sweep 11;
# an MI300X is about 1.7x slower on generation and equal on training (handoff/ipython_cell/NOTES.md). Peak memory under 40 GB.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs
export MODEL=${MODEL:-llama3} PROMPT_FMT=${PROMPT_FMT:-inline} PY=${PY:-python} RUN_SUFFIX=-simple2
CELL=$MODEL-$PROMPT_FMT
bash cluster/run_cell_simplify.sh
(
  export RUN_NAME=$CELL$RUN_SUFFIX; source env.sh; VEC=$DIR_VEC; ls -la $VEC
  echo "== baselines on this tokenisation: no defence and CrAM, $(date -u +%H:%M:%S)"
  RUN_NAME=$CELL-baselines1bos DIR_VEC=$VEC HEADS_TAG=$CELL RAW_DIR=$CRAM_DIR/results/raw_simplify METHODS="no_defence cram" \
    bash cram/scripts/04_eval_cram.sh || { echo "BASELINES_FAILED"; tail -n 30 $LOGS/$CELL-baselines1bos_cram_*.log; exit 1; }
  for f in $LOGS/$CELL-baselines1bos_cram_*_${CRAM_LAYOUT}.log; do echo "== $f"; grep -E "^(nq|trivia) " $f | cut -c1-200 || true; done
  echo "== law sweep of the new direction $(date -u +%H:%M:%S)"
  VEC=$VEC SCALES=0,0.125,0.25,0.375,0.5,0.75,1,1.5,2 LABEL=_law_${CELL}${RUN_SUFFIX} $PY -u law/scripts/multi_doc_scaling.py \
    > $LOGS/multi_doc_scaling_${CELL}${RUN_SUFFIX}.log 2>&1 || { echo "LAW_FAILED"; tail -n 30 $LOGS/multi_doc_scaling_${CELL}${RUN_SUFFIX}.log; exit 1; }
  mkdir -p law/results/raw_simplify && cp law/results/raw/multi_doc_scaling_law_${CELL}${RUN_SUFFIX}.json law/results/raw_simplify/
  grep -E "same side N=|interaction variance|MDS_DONE" $LOGS/multi_doc_scaling_${CELL}${RUN_SUFFIX}.log | cut -c1-200
)
echo "LLAMA3_CELL_DONE $CELL $(date -u +%H:%M:%S)"
