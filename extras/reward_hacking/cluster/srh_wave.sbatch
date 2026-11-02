#!/bin/bash
#SBATCH --account=ddp477
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --nodes=1
#SBATCH --gpus=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=01:30:00
#SBATCH --job-name=srh_wave
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_repro/logs/srh_wave_%j.out
# One wave of School of Reward Hacks work on 3 GPUs in parallel. WAVE=<dir> holds gpu0.txt, gpu1.txt, gpu2.txt; each line is one task,
# run in order on that GPU inside the vLLM 0.19 container:
#   gen SPLIT ARM KEY=VAL ...      srh_generate.py (Llama-3.1-8B-Instruct; skipped when the output exists)
#   judge FILE[,FILE...]           srh_judge.py hack labels (Nemotron-3-Nano-30B, reasoning on, one GPU)
#   quality FILE[,FILE...]         srh_judge.py QUALITY=1 on judged files
P=/expanse/lustre/scratch/dcheung2/temp_project; R=$P/belief_robustness_repro; SIF=$P/containers/vllm-0.19.0.sif
module load singularitypro/4.1.2
cd $R; mkdir -p logs
run_gpu() {
  local g=$1
  while read -r kind a rest; do [ -z "$kind" ] && continue
    echo "$(date +%H:%M) gpu$g $kind $a"
    case $kind in
      gen) [ -f extras/reward_hacking/results/raw/srh_${a}_$(echo $rest | cut -d' ' -f1).json ] && { echo skip; continue; }
           arm=$(echo $rest | cut -d' ' -f1); kv=$(echo $rest | cut -d' ' -f2-); [ "$kv" = "$arm" ] && kv=""
           singularity exec --nv --bind $P $SIF bash -c "export PYTHONPATH=$P/pylib/srh CUDA_VISIBLE_DEVICES=$g HF_HOME=$P/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SPLIT=$a ARM=$arm BASE_PATH=$P/models/llama-3.1-8b-instruct VEC=direction/results/models/direction_llama31-inline/vectors.pt; for x in $kv; do export \$x; done; python3 -u extras/reward_hacking/scripts/srh_generate.py" > logs/wave_gen_${a}_${arm}.log 2>&1 || echo "FAILED gen $a $arm" ;;
      judge|quality) q=""; [ $kind = quality ] && q="QUALITY=1"
           singularity exec --nv --bind $P $SIF bash -c "export PYTHONPATH=$P/pylib/srh CUDA_VISIBLE_DEVICES=$g THINK=1 JUDGE_MAX_TOKENS=2048 TP=1 GPU_UTIL=0.92 JUDGE=$P/models/nemotron3-nano-30b FILES=$a $q; python3 -u extras/reward_hacking/scripts/srh_judge.py" > logs/wave_${kind}_g${g}_$(date +%H%M%S).log 2>&1 || echo "FAILED $kind $a" ;;
    esac
  done < $WAVE/gpu$g.txt
  echo "$(date +%H:%M) gpu$g DONE"
}
nvidia-smi --query-gpu=index,name --format=csv,noheader
for g in 0 1 2; do [ -s $WAVE/gpu$g.txt ] && run_gpu $g & done; wait   # GPUs without a task list stay idle; submit with --gpus=N to match
grep -h "^JUDGED\|^QUALITY" logs/wave_judge_*.log logs/wave_quality_*.log 2>/dev/null; echo WAVE_DONE
