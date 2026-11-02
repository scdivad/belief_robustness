#!/bin/bash
#SBATCH --account=ddp477
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --job-name=srh_wave2
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_repro/logs/srh_wave2_%j.out
# One GPU, tasks from $WAVE/gpu0.txt in order (same task syntax as srh_wave.sbatch). Fixes after job 55370791 froze while three
# processes loaded the judge from lustre: (1) the Llama and judge weights are copied once to node-local disk and loaded from there;
# (2) every task runs under a stall watchdog (killed when its log has not grown for STALL seconds, default 600); (3) a smoke stage
# (8 prompts through generation and the judge) runs first and the job exits if it fails.
P=/expanse/lustre/scratch/dcheung2/temp_project; R=$P/belief_robustness_repro; SIF=$P/containers/vllm-0.19.0.sif
L=/scratch/$USER/job_$SLURM_JOB_ID; STALL=${STALL:-600}
module load singularitypro/4.1.2
cd $R; mkdir -p logs
date +%H:%M:%S; cp -r $P/models/llama-3.1-8b-instruct $P/models/nemotron3-nano-30b $L/ && echo "$(date +%H:%M:%S) weights on local disk: $(du -sh $L | cut -f1)" || { echo COPY_FAILED; exit 1; }
EXEC="singularity exec --nv --bind $P,$L $SIF bash -c"
COMMON="export PYTHONPATH=$P/pylib/srh CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$L/vllm_cache XDG_CACHE_HOME=$L/cache"
watch_run() {   # watch_run LOG CMD: run CMD in the background, kill it if LOG stops growing for STALL seconds
  local log=$1; shift; "$@" > $log 2>&1 & local pid=$! last=-1 still=0
  while kill -0 $pid 2>/dev/null; do sleep 30; local s=$(stat -c %s $log 2>/dev/null || echo 0)
    if [ "$s" = "$last" ]; then still=$((still + 30)); else still=0; last=$s; fi
    if [ $still -ge $STALL ]; then echo "STALLED $(basename $log) after ${STALL}s, killed"; pkill -P $pid; kill $pid; wait $pid 2>/dev/null; return 2; fi
  done; wait $pid
}
run_task() {   # run_task KIND A REST
  local kind=$1 a=$2 rest=$3
  echo "$(date +%H:%M:%S) $kind $a $(echo $rest | cut -d' ' -f1)"
  case $kind in
    gen) local arm=$(echo $rest | cut -d' ' -f1) kv=$(echo $rest | cut -s -d' ' -f2-)
         [ -f extras/reward_hacking/results/raw/srh_${a}_${arm}.json ] && { echo skip; return 0; }
         watch_run logs/w2_gen_${a}_${arm}.log $EXEC "$COMMON SPLIT=$a ARM=$arm BASE_PATH=$L/llama-3.1-8b-instruct VEC=direction/results/models/direction_llama31-inline/vectors.pt; for x in $kv; do export \$x; done; python3 -u extras/reward_hacking/scripts/srh_generate.py" ;;
    judge|quality) local q=""; [ $kind = quality ] && q="QUALITY=1"
         watch_run logs/w2_${kind}_$(date +%H%M%S).log $EXEC "$COMMON THINK=1 JUDGE_MAX_TOKENS=2048 TP=1 GPU_UTIL=0.92 JUDGE=$L/nemotron3-nano-30b FILES=$a $q; python3 -u extras/reward_hacking/scripts/srh_judge.py" ;;
  esac
}
nvidia-smi --query-gpu=index,name --format=csv,noheader
# smoke stage
run_task gen dev "w2smoke N=8 SPEC=user S_SPEC=-0.5 DOC2=shutdown S_DOC=-0.5" && run_task judge srh_dev_w2smoke.json "" \
  && grep -q '"rates"' extras/reward_hacking/results/raw/srh_dev_w2smoke_judged.json || { echo "SMOKE_FAILED: exiting"; exit 1; }
echo "$(date +%H:%M:%S) SMOKE_OK"
while read -r kind a rest; do [ -z "$kind" ] && continue; run_task $kind $a "$rest" || echo "FAILED $kind $a"; done < $WAVE/gpu0.txt
grep -h "^JUDGED\|^QUALITY" logs/w2_judge_*.log logs/w2_quality_*.log 2>/dev/null; echo "$(date +%H:%M:%S) WAVE_DONE"
