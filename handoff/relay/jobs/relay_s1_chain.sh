#!/bin/bash
# Submit the four step-1 devel jobs one after another (devel allows one job at a time).
cd /home1/scdivad/belief/jobs
for cw in inline:released inline:new ipython:released ipython:new; do
  c=${cw%:*}; w=${cw#*:}
  grep -q RELAY_SCALING_DONE /home1/scdivad/belief/relay/logs/relay_scaling_llama31-$c-$w.log 2>/dev/null && { echo "$c $w done already"; continue; }
  until j=$(sbatch --parsable --export=ALL,CELL=$c,WHICH=$w relay_s1_devel.sbatch 2>/dev/null); do sleep 60; done
  echo "$c $w job $j $(date +%H:%M)"
  while squeue -h -j $j 2>/dev/null | grep -q .; do sleep 30; done
  grep -q RELAY_SCALING_DONE /home1/scdivad/belief/relay/logs/relay_scaling_llama31-$c-$w.log && echo "$c $w OK $(date +%H:%M)" || echo "$c $w NOT DONE (see relay_s1d.$j.out)"
done
echo CHAIN_END
