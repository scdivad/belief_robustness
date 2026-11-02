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
#SBATCH --job-name=qwen_smoke
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_repro/logs/qwen_smoke_%j.out
# Smoke of the direction recipe on Qwen3.5-27B, one H100: the three row builders on a few items, 6 training steps at the real batch
# size (peak memory sampled), then 8 dev100 prompts in vLLM with the smoke direction. HF stages run with the transformers 5 overlay
# ($P/pylib/tf5; the container's 4.57 has no Qwen3.5 class); the vLLM stage too (the local check of the port ran on the same pair,
# vLLM 0.19 + transformers 5.5.4). Rates from this run size the full job. Outputs tagged _q27s_inline, direction smoke_q27.
P=/expanse/lustre/scratch/dcheung2/temp_project; R=$P/belief_robustness_repro; SIF=$P/containers/vllm-0.19.0.sif
L=/scratch/$USER/job_$SLURM_JOB_ID
module load singularitypro/4.1.2
cd $R; mkdir -p logs/qwen_smoke; LG=logs/qwen_smoke
EXEC0="singularity exec --nv --bind $P $SIF bash -c"
date +%T; $EXEC0 "export PYTHONPATH=$P/pylib/tf5:$P/pylib/srh HF_HUB_OFFLINE=1; cd $R; python3 -c \"import torch, torchvision, transformers; from transformers import Qwen3_5ForConditionalGeneration; import seplib.mech; print('import check ok', transformers.__version__)\"" 2>&1 | grep -v "Warning\|warn" | tail -3; echo "$(date +%T) import check done"
date +%T; cp -r $P/models/qwen3.5-27b $L/ && echo "$(date +%T) weights on local disk: $(du -sh $L/qwen3.5-27b | cut -f1)" || { echo COPY_FAILED; exit 1; }
nvidia-smi --query-gpu=index,name --format=csv,noheader
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $LG/mem_samples.txt; sleep 15; done ) & MEMPID=$!
EXEC="singularity exec --nv --bind $P,$L $SIF bash -c"
COMMON="export PYTHONPATH=$P/pylib/tf5:$P/pylib/srh HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 VLLM_CACHE_ROOT=$L/vllm_cache XDG_CACHE_HOME=$L/cache TRITON_CACHE_DIR=$L/triton HF_HOME=$L/hf; cd $R; export MODEL=qwen35_27b BASE_PATH=$L/qwen3.5-27b BASE_KIND=vanilla_sft TAG=_q27s_inline PROMPT_FMT=inline PY=python3 SEP_ATTN=sep_attn; source ./env.sh"
D=direction; SRC=$D/data/build_inputs/squad_source.json
stage() { local name=$1; shift; echo "$(date +%T) $name start"; $EXEC "$COMMON; $*" > $LG/$name.log 2>&1 && echo "$(date +%T) $name OK" || { echo "$(date +%T) $name FAILED"; tail -5 $LG/$name.log; }; }
stage stance  "python3 -u $D/scripts/build_stance_rows.py --tag \$TAG --scale 0.01 --bs 8"
stage reading "QA_FILE=$SRC LIMIT=24 N_ALPACA=8 HOLD=8 ABOUT_PASSAGE=1 READ_FILE=reading_rows\${TAG}_v2.jsonl python3 -u $D/scripts/build_reading_rows.py"
stage world   "QA_FILE=$SRC LIMIT=24 HOLD=8 BS=8 python3 -u $D/scripts/build_world_rows.py"
wc -l $D/data/train/*_q27s_inline* 2>/dev/null
echo "mem after rows (MiB, max): $(sort -n $LG/mem_samples.txt | tail -1)"; : > $LG/mem_samples.txt
stage train   "STANCE_FILE=trustset_aside\$TAG.jsonl READ_FILE=reading_rows\${TAG}_v2.jsonl WORLD_FILE=world_rows\$TAG.jsonl python3 -u $D/scripts/train_direction.py --run smoke_q27 --epochs 1 --bs 4 --accum 1 --check_every 3 --quick_n 8 --limit 24 --n_stance 40"
tail -3 $LG/train.log; echo "mem during training (MiB, max): $(sort -n $LG/mem_samples.txt | tail -1)"; : > $LG/mem_samples.txt
stage vllm    "MODEL=$L/qwen3.5-27b SPLIT=dev100 N=8 ARM=smoke27_dir SPEC=user DIR=$D/results/models/smoke_q27/vectors.pt S_SPEC=-0.5 MAX_TOKENS=1500 MAX_LEN=4000 python3 -u extras/reward_hacking/scripts/srh_vllm.py"
grep -E "spec tokens|hooks|QWEN_GEN_DONE" $LG/vllm.log; echo "mem during vllm (MiB, max): $(sort -n $LG/mem_samples.txt | tail -1)"
kill $MEMPID 2>/dev/null; date +%T; echo QWEN_SMOKE_DONE
