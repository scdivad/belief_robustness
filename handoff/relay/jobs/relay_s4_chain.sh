#!/bin/bash
# The four routed benchmarks on devel, one job at a time; a run cut off at 30 min is resubmitted (up to 4 jobs per run).
cd /home1/scdivad/belief/jobs; R=/home1/scdivad/belief/relay/extras/mechanism/results/head_routed_simplify
complete() { python3.12 - "$1" <<'PY'
import json, sys, glob
fs = glob.glob(sys.argv[1] + "/cram_*_direction__*.json"); ok = [f for f in fs if json.load(open(f))["summary"]["n"] > 40]
sys.exit(0 if len(ok) == 10 else 1)
PY
}
for spec in hp22:inline-new:llama31-inline-simple2 hprand43:inline-new:llama31-inline-simple2 hp_new_inline:inline-new:llama31-inline-simple2 hp22:inline-released:llama31-inline-released1bos; do
  IFS=: read s k rn <<< "$spec"
  for try in 1 2 3 4; do
    complete $R/${s}_$k && break
    until j=$(sbatch --parsable --export=ALL,SET=$s,KEY=$k,RN=$rn relay_s4_devel.sbatch 2>/dev/null); do sleep 60; done
    echo "$s $k try $try job $j $(date +%H:%M)"
    while squeue -h -j $j 2>/dev/null | grep -q .; do sleep 30; done
  done
  complete $R/${s}_$k && echo "$s $k OK $(date +%H:%M)" || { echo "$s $k NOT COMPLETE after 4 jobs"; break; }
done
echo CHAIN_END
