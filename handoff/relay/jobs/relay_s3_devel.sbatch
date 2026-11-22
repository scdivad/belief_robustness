#!/bin/bash
# Step 3 of RUN_RELAY_EXPERIMENTS.md (same commands and outputs as run_relay_handoff.sh): fixed-bias replacement, inline, 3 runs.
#SBATCH -J relay_s3d
#SBATCH -o /home1/scdivad/belief/jobs/relay_s3d.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
set -o pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline; source env.sh
M=direction/results/models; SC=extras/mechanism/scripts; SETS=extras/mechanism/data/circuit
REL=$M/direction_llama31-inline/vectors.pt; NEW=$M/direction_llama31-inline-simple2/vectors.pt
run() { local marker=$1 log=$2; shift 2
  if [ -f $log ] && grep -q "$marker" $log; then echo "(done already: $log)"; return 0; fi
  echo "-- $log start $(date -u +%H:%M:%S)"
  "$@" > $log 2>&1 || { echo "FAILED: $log"; tail -n 30 $log; exit 1; }
  grep -q "$marker" $log || { echo "FAILED (no $marker): $log"; tail -n 30 $log; exit 1; }; }
run HEADBIAS_DONE logs/head_bias_llama31-inline-released_hp22.log env PROMPT_FMT=inline VEC=$REL HEAD_SET=$SETS/hp22.json LABEL=_llama31-inline-released_hp22 python -u $SC/exp_head_bias.py
run HEADBIAS_DONE logs/head_bias_llama31-inline-new_hp22.log env PROMPT_FMT=inline VEC=$NEW HEAD_SET=$SETS/hp22.json LABEL=_llama31-inline-new_hp22 python -u $SC/exp_head_bias.py
run HEADBIAS_DONE logs/head_bias_llama31-inline-new_own.log env PROMPT_FMT=inline VEC=$NEW HEAD_SET=$SETS/hp_new_inline.json LABEL=_llama31-inline-new_own python -u $SC/exp_head_bias.py
for f in logs/head_bias_*.log; do echo "-- $f"; grep -A8 "^| condition" $f | cut -c1-160; done
echo "STAGE3_DONE $(date -u +%H:%M:%S)"
