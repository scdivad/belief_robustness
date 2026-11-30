#!/bin/bash
# Stage C of RUN_LLAMA3_CELLS.md: the subshell of cluster/run_llama3_cell.sh (baselines: no defence and CrAM; law sweep), lines copied unchanged.
# Usage: sbatch -J l3_bl_<fmt> --export=ALL,FMT=inline|ipython l3_base_law.sbatch
#SBATCH -o /home1/scdivad/belief/jobs/l3_base_law.%x.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:30:00
#SBATCH -p mi2101x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/llama3 && mkdir -p logs
echo "start $(date -u +%H:%M:%S) $(hostname -s) commit $(git rev-parse --short HEAD)"
export MODEL=llama3 PROMPT_FMT=$FMT PY=python RUN_SUFFIX=-simple2
CELL=$MODEL-$PROMPT_FMT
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
