#!/bin/bash
# One cell end to end on one GPU: build the training rows (step 1), train the direction (2), select CrAM's heads (3), CrAM against
# the direction on the benchmarks (4), the discount law (5; LAW=0 skips it). About 5 h on one A100 40 GB. Every step skips what
# already exists, so a cell can be resumed.
# Usage: MODEL=llama31|llama3 PROMPT_FMT=inline|ipython CUDA_VISIBLE_DEVICES=0 bash run_cell.sh
# Then, over every cell run: python cram/scripts/paper_tables.py; python law/scripts/plot_law.py
set -e; source "$(dirname "$0")/env.sh"
bash $DIRECTION_DIR/scripts/01_build_rows.sh
bash $DIRECTION_DIR/scripts/02_train.sh
bash $CRAM_DIR/scripts/03_find_heads.sh
bash $CRAM_DIR/scripts/04_eval_cram.sh
[ "${LAW:-1}" = 1 ] && bash $LAW_DIR/scripts/05_law.sh
echo "CELL_DONE $RUN_NAME"
