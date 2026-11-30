#!/bin/bash
# Stage B of RUN_LLAMA3_CELLS.md: cluster/run_cell_simplify.sh unchanged, the first line of cluster/run_llama3_cell.sh, with the env that
# runner sets (MODEL=llama3, RUN_SUFFIX=-simple2). The rows exist, so its row step skips them; then training smoke, training, direction
# benchmarks. Usage: sbatch -J l3_train_<fmt> --export=ALL,FMT=inline|ipython l3_train.sbatch
# Both cells' smokes write logs/train_smoke-simple2.log, so the ipython job starts after the inline one and first keeps a copy of it.
#SBATCH -o /home1/scdivad/belief/jobs/l3_train.%x.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 03:00:00
#SBATCH -p mi2101x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/llama3 && mkdir -p logs
if [ "$FMT" = ipython ]; then
  for i in $(seq 1 60); do grep -q "saved" logs/train_smoke-simple2.log 2>/dev/null && break; sleep 10; done
  cp logs/train_smoke-simple2.log logs/train_smoke-simple2_inline.log 2>/dev/null || true
fi
echo "start $(date -u +%H:%M:%S) $(hostname -s)"
export MODEL=llama3 PROMPT_FMT=$FMT PY=python RUN_SUFFIX=-simple2
bash cluster/run_cell_simplify.sh
cp logs/train_smoke-simple2.log logs/train_smoke-simple2_$FMT.log
echo "end $(date -u +%H:%M:%S)"
