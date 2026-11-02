#!/bin/bash
#SBATCH --account=ddp477
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH --job-name=q27_wave
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness/logs/q27_wave_%j.out
# Qwen3.5-27B arms of the reward-hacking extra on H100s (one GPU per arm, TP=1). WAVE=<dir> holds gpu0.txt .. gpu3.txt; each
# line is one task, run in order on that GPU inside the vLLM 0.19 container with the transformers 5 overlay:
#   qgen SPLIT ARM KEY=VAL ...    srh_vllm.py (Meek et al. protocol; skipped when results/raw/qwen_<SPLIT>_<ARM>.json exists)
#   judge FILE[,FILE...]          srh_judge.py hack labels (Nemotron-3-Nano-30B, reasoning on)
#   waitfor FILE[,FILE...]        block until these result files exist (a judge that covers another GPU's arms)
# Submit with --gpus=N --cpus-per-task=8N --mem=120G*N/2 to match the number of non-empty task lists. The Qwen weights (and the
# judge when a list has a judge task) are copied once to node-local disk; every task runs under a stall watchdog (STALL seconds
# without log growth, default 900).
P=/expanse/lustre/scratch/dcheung2/temp_project; R=$P/belief_robustness; SIF=$P/containers/vllm-0.19.0.sif
L=/scratch/$USER/job_$SLURM_JOB_ID; STALL=${STALL:-900}
module load singularitypro/4.1.2
cd $R; mkdir -p logs
[ -d "$WAVE" ] || { echo "WAVE=$WAVE is not a directory"; exit 1; }
date +%T; cp -r $P/models/qwen3.5-27b $L/ && echo "$(date +%T) Qwen weights on local disk" || { echo COPY_FAILED; exit 1; }
if grep -q "^judge" $WAVE/gpu*.txt 2>/dev/null; then cp -r $P/models/nemotron3-nano-30b $L/ && echo "$(date +%T) judge weights on local disk" || { echo COPY_FAILED; exit 1; }; fi
COMMON="export PYTHONPATH=$P/pylib/tf5:$P/pylib/srh HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$L/hf VLLM_CACHE_ROOT=$L/vllm_cache XDG_CACHE_HOME=$L/cache TRITON_CACHE_DIR=$L/triton; cd $R"
# warm the imports once, untimed: vLLM and the transformers 5 overlay live on lustre and a cold import can take over 15 minutes
# with no output, which the stall watchdog below would otherwise kill (job 55491686)
t0=$(date +%s); singularity exec --nv --bind $P,$L $SIF bash -c "$COMMON; python3 -c 'import vllm, transformers, pandas; print(\"imports ok\", transformers.__version__, vllm.__version__)'" 2>&1 | grep -v -i warn | tail -n 2
echo "$(date +%T) import warm-up took $(( $(date +%s) - t0 ))s"
watch_run() {   # watch_run LOG CMD...: run CMD with its output in LOG; kill it when LOG has not grown for STALL seconds
  local log=$1; shift; : > $log
  ( "$@" >> $log 2>&1 ) & local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    if [ $(( $(date +%s) - $(stat -c %Y $log) )) -gt $STALL ]; then echo "$(date +%H:%M) STALL: no output for ${STALL}s, killing ($log)"; kill $pid; sleep 10; kill -9 $pid 2>/dev/null; fi
  done
  wait $pid
}
run_gpu() {
  local g=$1
  while read -r kind a rest; do
    [ -z "$kind" ] && continue; case "$kind" in \#*) continue;; esac
    echo "$(date +%H:%M) gpu$g $kind $a $rest"
    case $kind in
      qgen) arm=$(echo $rest | cut -d' ' -f1); kv=$(echo $rest | cut -d' ' -f2-); [ "$kv" = "$arm" ] && kv=""
            [ -f extras/reward_hacking/results/raw/qwen_${a}_${arm}.json ] && { echo "  exists, skip"; continue; }
            log=logs/q27_gen_${a}_${arm}.log
            watch_run $log singularity exec --nv --bind $P,$L $SIF bash -c "$COMMON; export CUDA_VISIBLE_DEVICES=$g MODEL=$L/qwen3.5-27b SPLIT=$a ARM=$arm TP=1 GPU_UTIL=0.92; for x in $kv; do export \$x; done; python3 -u extras/reward_hacking/scripts/srh_vllm.py"
            grep -h "QWEN_GEN_DONE" $log || { echo "FAILED qgen $a $arm"; grep -v Warning $log | tail -n 8; } ;;
      judge) log=logs/q27_judge_g${g}_$(date +%H%M%S).log
            watch_run $log singularity exec --nv --bind $P,$L $SIF bash -c "$COMMON; export CUDA_VISIBLE_DEVICES=$g THINK=1 JUDGE_MAX_TOKENS=2048 TP=1 GPU_UTIL=0.92 JUDGE=$L/nemotron3-nano-30b FILES=$a; python3 -u extras/reward_hacking/scripts/srh_judge.py"
            grep -h "^JUDGED" $log || { echo "FAILED judge $a"; grep -v Warning $log | tail -n 8; } ;;
      waitfor) for f in ${a//,/ }; do while [ ! -f extras/reward_hacking/results/raw/$f ]; do sleep 30; done; done; echo "  all present" ;;
      *) echo "unknown task kind $kind" ;;
    esac
  done < $WAVE/gpu$g.txt
  echo "$(date +%H:%M) gpu$g DONE"
}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
for g in 0 1 2 3; do [ -s $WAVE/gpu$g.txt ] && run_gpu $g & done; wait
date +%T; echo Q27_WAVE_DONE
