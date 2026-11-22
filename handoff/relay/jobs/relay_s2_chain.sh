#!/bin/bash
cd /home1/scdivad/belief/jobs
for c in inline ipython; do
  [ -f /home1/scdivad/belief/relay/extras/mechanism/data/circuit/hp_new_$c.json ] && { echo "$c done already"; continue; }
  until j=$(sbatch --parsable --export=ALL,CELL=$c relay_s2_devel.sbatch 2>/dev/null); do sleep 60; done
  echo "$c job $j $(date +%H:%M)"
  while squeue -h -j $j 2>/dev/null | grep -q .; do sleep 30; done
  grep -q "STAGE2_${c}_DONE" relay_s2d.$j.out && echo "$c OK $(date +%H:%M)" || { echo "$c NOT DONE (see relay_s2d.$j.out)"; break; }
done
echo CHAIN_END
