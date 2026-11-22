#!/bin/bash
# Two additions to step 2, asked by the project's agent (existing modes of circuit_direction.py, no setting changed):
#  (a) hp22 scored as a set on the new directions, inline and tool-result (START=hp22, no solver, no prune, kl readout; both readouts printed)
#  (b) sufficiency search with the stance (margin) readout on the new inline direction
#SBATCH -J relay_s2b
#SBATCH -o /home1/scdivad/belief/jobs/relay_s2b.%j.out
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
run() { local log=$1; shift
  if [ -f $log ] && grep -q CIRCUIT_DONE $log; then echo "(done already: $log)"; return 0; fi
  echo "-- $log start $(date -u +%H:%M:%S)"
  "$@" > $log 2>&1 || { echo "FAILED: $log"; tail -n 30 $log; return 1; }
  grep -E "start set|S: primary|S per prompt|layer profile|random sets|solver .* done|before pruning|heads whose single" $log | cut -c1-260; }
for cell in inline ipython; do
  run logs/circuit_new_${cell}_hp22score.log env PROMPT_FMT=$cell VEC=$M/direction_llama31-$cell-simple2/vectors.pt UNITS=heads READOUT=kl SOLVER=none PRUNE=0 START=$SETS/hp22.json LABEL=_new_${cell}_hp22score python -u $SC/circuit_direction.py
done
run logs/circuit_new_inline_margin.log env PROMPT_FMT=inline VEC=$M/direction_llama31-inline-simple2/vectors.pt UNITS=heads READOUT=margin SOLVER=mtswap_suff SINGLES=1 LABEL=_new_inline_heads_margin_suff python -u $SC/circuit_direction.py
python - extras/mechanism/results/raw/circuit_direction_new_inline_heads_margin_suff.json $SETS/hp22.json <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); a = set(json.load(open(sys.argv[2]))["names"]); b = set(r.get("names", []))
print(f"margin core: {len(b)} heads: {' '.join(sorted(b, key=lambda s: (int(s[1:s.index('H')]), int(s[s.index('H')+1:]))))}")
print(f"overlap with hp22: {len(a & b)} of {len(b)}; L18H24 in: {'L18H24' in b}")
PY
echo "S2B_DONE $(date -u +%H:%M:%S)"
