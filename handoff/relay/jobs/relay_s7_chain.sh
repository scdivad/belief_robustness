#!/bin/bash
cd /home1/scdivad/belief/jobs; L=/home1/scdivad/belief/relay/logs
for spec in question_removal:QUESTION_REMOVAL_DONE:new question_removal:QUESTION_REMOVAL_DONE:released relay_cues:RELAY_CUES_DONE:new relay_cues:RELAY_CUES_DONE:released; do
  IFS=: read e m w <<< "$spec"
  grep -q $m $L/${e}_llama31-inline-$w.log 2>/dev/null && { echo "$e $w done already"; continue; }
  until j=$(sbatch --parsable --export=ALL,EXP=$e,WHICH=$w relay_s7_devel.sbatch 2>/dev/null); do sleep 30; done
  echo "$e $w job $j $(date +%H:%M)"
  while squeue -h -j $j 2>/dev/null | grep -q .; do sleep 30; done
  grep -q $m $L/${e}_llama31-inline-$w.log && echo "$e $w OK $(date +%H:%M)" || { echo "$e $w NOT DONE (relay_s7d.$j.out)"; break; }
done
echo CHAIN_END
