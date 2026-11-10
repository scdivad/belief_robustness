#!/bin/bash
# Two-minute smoke of the stack (RUN_IPYTHON_CELL.md section 0): model loads, 16 NQ questions run.
#SBATCH -J belief_smoke
#SBATCH -o /home1/scdivad/belief/jobs/smoke300.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:15:00
#SBATCH -p mi3001x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/belief_robustness
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
MODEL=llama31 PROMPT_FMT=ipython bash -c 'source env.sh && HEADS_FILE=heads_scores_mean_nq_llama31-ipython.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke \
  python -u cram/scripts/cram_eval.py --dataset nq --conds no_defence_slot__one_fake --limit 16 --bs 8 --max_new 64'
