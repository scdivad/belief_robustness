#!/bin/bash
# RUN_LLAMA3_CELLS.md section 0: the two-minute smoke (command verbatim).
#SBATCH -J l3_smoke
#SBATCH -o /home1/scdivad/belief/jobs/l3_smoke.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:20:00
#SBATCH -p devel
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/llama3 && mkdir -p logs
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
MODEL=llama3 PROMPT_FMT=inline bash -c 'source env.sh && HEADS_FILE=heads_scores_mean_nq_llama3-inline.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke DIR_VEC=direction/results/models/direction_llama3-inline/vectors.pt \
  python -u cram/scripts/cram_eval.py --dataset nq --conds no_defence__one_fake --limit 16 --bs 8 --max_new 64'
