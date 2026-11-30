#!/usr/bin/env bash
# The seven arms of the row-type ablation, one after another on the single GPU (order of PREREGISTRATION.md).
# Run inside tmux:  tmux new -d -s rowtypes 'bash ablation_rowtypes/run_all_arms.sh'
# Finished arms (vectors.pt present) are skipped and interrupted ones continue from resume.pt, so the script can be rerun.
# Progress: ablation_rowtypes/logs/queue.log and ablation_rowtypes/logs/<run>.log
cd "$(dirname "${BASH_SOURCE[0]}")/.."; mkdir -p ablation_rowtypes/logs
Q=ablation_rowtypes/logs/queue.log
while read -r RUN WS WR WO; do
  D=direction/results/models/$RUN
  if [ -f "$D/vectors.pt" ]; then echo "$(date -Is) $RUN already done, skipped" >> $Q; continue; fi
  for attempt in 1 2 3; do
    if [ -f "$D/resume.pt" ]; then EXTRA="--resume $D/resume.pt"; else EXTRA=""; fi
    echo "$(date -Is) $RUN $WS:$WR:$WO start (attempt $attempt${EXTRA:+, resuming})" >> $Q
    if bash ablation_rowtypes/train_arm.sh "$RUN" "$WS" "$WR" "$WO" $EXTRA; then echo "$(date -Is) $RUN done" >> $Q; break
    else echo "$(date -Is) $RUN FAILED (attempt $attempt), see ablation_rowtypes/logs/$RUN.log" >> $Q; fi
  done
done <<'ARMS'
rt_full_s0 1 3 3
rt_no_read_s0 1 0 3
rt_no_open_s0 1 3 0
rt_no_stance_s0 0 3 3
rt_stance_only_s0 1 0 0
rt_read_only_s0 0 3 0
rt_open_only_s0 0 0 3
ARMS
echo "$(date -Is) QUEUE_DONE" >> $Q
