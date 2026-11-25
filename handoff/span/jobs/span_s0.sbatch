#!/bin/bash
# RUN_SPAN_EXPERIMENTS.md section 0: the inline training rows the span runner needs (not present in this clone).
# Same command as the brief: MODEL=llama31 PROMPT_FMT=inline bash direction/scripts/01_build_rows.sh
# The ipython cell's rows took 59 min on an MI300X; an MI210 is slower, hence mi2101x and 3 h.
#SBATCH -J span_s0
#SBATCH -o /home1/scdivad/belief/jobs/span_s0.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 03:00:00
#SBATCH -p mi2101x
set -eo pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
echo "start $(date -u +%H:%M:%S) $(hostname -s) commit $(git rev-parse --short HEAD)"
MODEL=llama31 PROMPT_FMT=inline bash direction/scripts/01_build_rows.sh
wc -l direction/data/train/*_l31i_inline.jsonl
echo "end $(date -u +%H:%M:%S)"
