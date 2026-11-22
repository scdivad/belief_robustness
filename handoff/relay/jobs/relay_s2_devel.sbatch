#!/bin/bash
# Step 2 of RUN_RELAY_EXPERIMENTS.md for one prompt format (same commands and outputs as run_relay_handoff.sh):
#   sbatch --export=ALL,CELL=inline relay_s2_devel.sbatch
#SBATCH -J relay_s2d
#SBATCH -o /home1/scdivad/belief/jobs/relay_s2d.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
set -o pipefail
source /work1/gsingh/scdivad/venvs/belief/bin/activate
export HF_HOME=/work1/gsingh/scdivad/hf_cache HF_HUB_OFFLINE=1
cd /home1/scdivad/belief/relay && mkdir -p logs
export MODEL=llama31 PROMPT_FMT=inline; source env.sh
MECH=extras/mechanism; SC=$MECH/scripts; RAW=$MECH/results/raw; SETS=$MECH/data/circuit
v=direction/results/models/direction_llama31-$CELL-simple2/vectors.pt
run() { local marker=$1 log=$2; shift 2
  if [ -f $log ] && grep -q "$marker" $log; then echo "(done already: $log)"; return 0; fi
  echo "-- $log start $(date -u +%H:%M:%S)"
  "$@" > $log 2>&1 || { echo "FAILED: $log"; tail -n 30 $log; exit 1; }
  grep -q "$marker" $log || { echo "FAILED (no $marker): $log"; tail -n 30 $log; exit 1; }; }
run CIRCUIT_DONE logs/circuit_new_$CELL.log env PROMPT_FMT=$CELL VEC=$v UNITS=heads READOUT=kl SOLVER=mtswap_suff SINGLES=1 LABEL=_new_${CELL}_heads_kl_suff python -u $SC/circuit_direction.py
run CIRCUIT_DONE logs/circuit_new_${CELL}_prune.log env PROMPT_FMT=$CELL VEC=$v UNITS=heads READOUT=kl SOLVER=none PRUNE=1 START=$RAW/circuit_direction_new_${CELL}_heads_kl_suff.json LABEL=_new_${CELL}_prune python -u $SC/circuit_direction.py
python - "$RAW/circuit_direction_new_${CELL}_prune.json" "$SETS/hp_new_$CELL.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); json.dump({"names": r["names"], "n": len(r["names"]), "source": "circuit_direction prune run on the simplified-recipe direction, 2026-11"}, open(sys.argv[2], "w"), indent=1)
print("core of the new direction:", len(r["names"]), "heads:", " ".join(r["names"]))
PY
grep -E "solver mtswap_suff done|S: primary|before pruning|layer profile|random sets|leave-one-out" logs/circuit_new_$CELL.log logs/circuit_new_${CELL}_prune.log | cut -c1-220
python - "$SETS/hp22.json" "$SETS/hp_new_$CELL.json" <<'PY'
import json, sys
a, b = (set(json.load(open(f))["names"]) for f in sys.argv[1:3]); print(f"overlap with hp22: {len(a & b)} of {len(b)} ({sorted(a & b)}); L18H24 in the new core: {'L18H24' in b}")
PY
echo "STAGE2_${CELL}_DONE $(date -u +%H:%M:%S)"
