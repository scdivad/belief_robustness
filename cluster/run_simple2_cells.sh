#!/bin/bash
# The simple2 direction for Qwen3-8B and Gemma-3-4B-it (RUN_SIMPLE2_CELLS.md), the recipe of direction_llama31-inline-simple2:
#   rows   direction/scripts/01_build_rows.sh: stance rows (build_stance_rows.py), reading rows (build_reading_rows.py), open-question rows
#          (build_open_rows.py), each generated with the model itself; files that exist are reused (the Qwen and Gemma stance rows already
#          built for the simple3 cells are these same simple2 stance rows)
#   train  02_train.sh with --n_stance 3072 --subs own,scenario,yesno,unrel (the simple2 defaults of train_direction.py on 2026-11-14,
#          8e5318e; the trainer has since changed defaults only), w_read 3, w_open 3, lr 5e-4, 2 epochs, as Llama's simple2
#          Gemma only: the per-layer vector scale RESID_REF=10 RESID_DROP=5 (Gemma's residual stream is ~1000x Llama's; without it the
#          vectors cannot grow large enough: see RUN_GEMMA3.md), and the text-only checkpoint (cluster/make_gemma3_text.py)
#   check  the direction on CrAM's benchmark at strength 1 (04_eval_cram.sh, METHODS=direction), against the no-defence and CrAM rows
#          already in cram/results/raw_simplify for the simple3 runs of the same models
# One GPU per model, in parallel: GPUS="<qwen gpu> <gemma gpu>". QWEN_PATH = Qwen/Qwen3-8B @ b968826d; GEMMA_SRC = google/gemma-3-4b-it.
# Status: logs/simple2_cells.status (SIMPLE2_CELLS_DONE). Every step resumes.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd $ROOT; mkdir -p logs
: "${QWEN_PATH:?}"; read -r GQ GG <<< "${GPUS:-0 1}"; export PY=${PY:-python}; S=$ROOT/logs/simple2_cells.status
GEMMA_TEXT=${GEMMA_TEXT:-$HOME/models/gemma-3-4b-it-text}
say() { echo "$1 $(date -u +%H:%M) UTC" | tee -a $S; }
cell() {   # gpu model base_path tag extra-env...
  local G=$1 M=$2 BP=$3 TG=$4; shift 4
  (
    export CUDA_VISIBLE_DEVICES=$G HIP_VISIBLE_DEVICES=$G MODEL=$M PROMPT_FMT=inline BASE_PATH=$BP BASE_KIND=vanilla_sft TAG=$TG RUN_NAME=$M-inline-simple2 CHAT_THINK=0 "$@"
    export TRAIN_ARGS="--n_stance 3072 --subs own,scenario,yesno,unrel"
    source env.sh
    bash direction/scripts/01_build_rows.sh > logs/simple2_${M}_rows.out 2>&1 || { say "FAILED: rows $M (logs/${RUN_NAME}_build_*.log)"; exit 1; }
    say "rows $M: $(for f in stance reading open; do printf '%s %s; ' $f $(wc -l < direction/data/train/${f}_rows$TAG.jsonl); done)"
    V=direction/results/models/$DIR_RUN/vectors.pt
    if [ ! -f $V ]; then
      $PY -u direction/scripts/train_direction.py --run smoke_${M}_simple2 --limit 64 --epochs 1 --check_every 2 --quick_n 8 $TRAIN_ARGS > logs/train_smoke_${M}_simple2.log 2>&1 \
        || { say "FAILED: training smoke $M (logs/train_smoke_${M}_simple2.log)"; exit 1; }
      rm -rf direction/results/models/smoke_${M}_simple2
      bash direction/scripts/02_train.sh > /dev/null 2>&1 || { say "FAILED: training $M (logs/train_$DIR_RUN.log)"; exit 1; }
    fi
    say "trained $M: $(grep '"check"' direction/results/models/$DIR_RUN/train_log.jsonl | tail -1 | cut -c1-120)"
    grep -m2 "^rows:\|per-layer scale" logs/train_$DIR_RUN.log | cut -c1-200 >> $S
    HEADS_TAG=$M-inline RAW_DIR=$CRAM_DIR/results/raw_simplify METHODS=direction bash cram/scripts/04_eval_cram.sh > /dev/null 2>&1 || { say "FAILED: benchmark $M (logs/${RUN_NAME}_cram_*.log)"; exit 1; }
    say "benchmark $M done"
  )
}
say "start: Qwen on GPU $GQ, Gemma on GPU $GG, commit $(git rev-parse --short HEAD)"
if [ ! -f $GEMMA_TEXT/config.json ]; then
  CUDA_VISIBLE_DEVICES=$GG HIP_VISIBLE_DEVICES=$GG $PY cluster/make_gemma3_text.py ${GEMMA_SRC:-google/gemma-3-4b-it} $GEMMA_TEXT > logs/gemma3_text_simple2.log 2>&1
  grep -q GEMMA3_TEXT_DONE logs/gemma3_text_simple2.log || { say "FAILED: Gemma text-only checkpoint"; exit 1; }
fi
cell $GQ qwen3_8b $QWEN_PATH _q3_8b_inline & pq=$!
cell $GG gemma3_4b $GEMMA_TEXT _g3_4b_inline RESID_REF=10 RESID_DROP=5 & pg=$!
wait $pq; wait $pg
n0=$(grep -n "^start:" $S | tail -1 | cut -d: -f1)
tail -n +$n0 $S | grep -q FAILED && say "finished with failures (above)" || say "SIMPLE2_CELLS_DONE"
