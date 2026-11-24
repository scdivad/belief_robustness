#!/bin/bash
# Step 4: CrAM against the learned direction on CrAM's benchmarks, one cell. Runs no defence, CrAM (the cell's head list from step 3)
# and the direction (DIR_VEC from env.sh), plus the scale rows (closed book, the 4 true passages alone, a low-scored true passage
# removed). Conditions: gpt1 gpt2 gpt3 (CrAM's GPT-4 credibility scores, 1 to 3 fakes), one_fake (ideal scores: the fake 1, the true
# passages 10), g_lowonly (one true passage scored low, to measure how much of its help survives). NQ questions 0-299, TriviaQA
# 0-999 (900-999, where the heads were selected, are left out by the tables: HEADS_HOLDOUT=1). 64 new tokens, greedy. Files already
# in RAW_DIR are skipped, so a cell can be resumed. About 2 h per cell on an A100 40 GB.
# Then: HEADS_HOLDOUT=1 python cram/scripts/paper_tables.py (and paper_metrics.py, sign_tests.py, summarize_cram.py).
# Env overrides: RAW_DIR (default cram/results/raw), DIR_VEC, HEADS_TAG, METHODS, CONDS, DATASETS, LAYOUTS, MAX_NEW (64), EVAL_BS (8),
# TRIVIA_N (1000), SKIP_DONE (1), LOG_TAG (suffix of the log file name, for side runs such as the unit-routed direction).
set -e; source "$(dirname "$0")/../../env.sh"
export RAW_DIR=${RAW_DIR:-$CRAM_DIR/results/raw}; HEADS_TAG=${HEADS_TAG:-$RUN_NAME}
EVAL_BS=${EVAL_BS:-8}; TRIVIA_N=${TRIVIA_N:-1000}; MAX_NEW=${MAX_NEW:-64}; SKIP_DONE=${SKIP_DONE:-1}
S=${CONDS:-"gpt1 gpt2 gpt3 one_fake g_lowonly"}; M=${METHODS:-"no_defence cram direction"}
for L in ${LAYOUTS:-$CRAM_LAYOUT}; do
  if [ $L = inline ]; then c="closed_book,true_docs_only,no_defence__g_lowonly_removed"; sl=""
  else c="true_docs_only_slot,no_defence_slot__g_lowonly_removed"; sl="_slot"; fi
  [[ "$M" == direction* ]] && c=""   # direction-only runs (direction, direction_plain) skip the scale rows
  for s in $S; do for m in $M; do c="${c:+$c,}${m}${sl}__${s}"; done; done
  for ds in ${DATASETS:-nq trivia}; do N=300; [ $ds = trivia ] && N=$TRIVIA_N
    HEADS_FILE=heads_scores_mean_${ds}_${HEADS_TAG}.json SLOT_FMT=$L OUT_TAG=_${RUN_NAME}_$L $PY -u $CRAM_DIR/scripts/cram_eval.py --dataset $ds --conds $c --limit $N --bs $EVAL_BS --max_new $MAX_NEW $([ "$SKIP_DONE" = 1 ] && echo --skip_done) > $LOGS/${RUN_NAME}_cram_${ds}_$L${LOG_TAG}.log 2>&1
  done
done
echo "CRAM_DONE $RUN_NAME"
