#!/bin/bash
# One cell end to end on one GPU: build the rows and head lists (step 1), train the direction (step 2), the discount law (step 3,
# LAW=0 skips it), CrAM against the direction on the benchmarks (step 4). About 5 h on one A100 40 GB.
# Usage: MODEL=llama31|llama3 PROMPT_FMT=inline|ipython RECIPE=squad|nq CUDA_VISIBLE_DEVICES=0 bash scripts/run_cell.sh
# Then, over every cell run: RAW_DIR=results/raw_sq HEADS_HOLDOUT=1 python scripts/paper_tables.py; python scripts/plot_law.py
set -e; source "$(dirname "$0")/env.sh"; cd $ROOT
bash scripts/01_build_data.sh
bash scripts/02_train.sh
[ "${LAW:-1}" = 1 ] && bash scripts/03_eval_stance.sh
bash scripts/04_eval_cram.sh
echo "CELL_DONE $RUN_NAME $RECIPE"
