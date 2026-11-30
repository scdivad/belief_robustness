#!/bin/bash
# Stage A of RUN_LLAMA3_CELLS.md: the row step of cluster/run_cell_simplify.sh for one cell (same env and RUN_NAME as the runner,
# so the logs are logs/llama3-<layout>-simple2_build_*.log). Usage: sbatch --export=ALL,FMT=inline|ipython l3_rows.sbatch
#SBATCH -J l3_rows
#SBATCH -o /home1/scdivad/belief/jobs/l3_rows.%x.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 03:00:00
#SBATCH -p mi2101x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/llama3 && mkdir -p logs
export MODEL=llama3 PROMPT_FMT=$FMT PY=python RUN_SUFFIX=-simple2
export RUN_NAME=${MODEL}-${PROMPT_FMT}${RUN_SUFFIX}
source env.sh
echo "start $(date -u +%H:%M:%S) $(hostname -s) commit $(git rev-parse --short HEAD) run $RUN_NAME rows $TAG layout $CRAM_LAYOUT model $BASE_PATH"
bash $DIRECTION_DIR/scripts/01_build_rows.sh || { echo "ROWS_FAILED"; tail -n 20 $LOGS/${RUN_NAME}_build_*.log; exit 1; }
for f in $LOGS/${RUN_NAME}_build_*.log; do echo "== $f finished $(date -u -r $f +%H:%M:%S)"; grep -E "^replies|^rows|^wrote|^SQuAD|^stance" $f | cut -c1-300 || true; done
md5sum $DIRECTION_DIR/data/train/{stance,reading,open}_rows$TAG.jsonl
echo "end $(date -u +%H:%M:%S)"
