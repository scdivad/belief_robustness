#!/bin/bash
#SBATCH --account=ddp477
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=07:00:00
#SBATCH --job-name=qwen_dir
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/belief_robustness_repro/logs/qwen_dir_%j.out
# The full direction recipe on Qwen3.5-27B (one H100), the Llama run of record's settings: 3,072 stance rows (--scale 0.75),
# 771 reading items, 700 open-question items, then train_direction.py (2 epochs, bs 4 x accum 4, lr 5e-4, w_read 3, w_world 3).
# Each stage is skipped when its output exists, so a resubmission continues. Weights are copied to node-local disk first.
# BS/ACCUM override the training batch (set from the smoke job's memory reading). Output: direction_qwen35_27b-inline/vectors.pt.
P=/expanse/lustre/scratch/dcheung2/temp_project; R=$P/belief_robustness_repro; SIF=$P/containers/vllm-0.19.0.sif
L=/scratch/$USER/job_$SLURM_JOB_ID; BS=${BS:-4}; ACCUM=${ACCUM:-4}
module load singularitypro/4.1.2
cd $R; mkdir -p logs/qwen_dir; LG=logs/qwen_dir
date +%T; cp -r $P/models/qwen3.5-27b $L/ && echo "$(date +%T) weights on local disk" || { echo COPY_FAILED; exit 1; }
EXEC="singularity exec --nv --bind $P,$L $SIF bash -c"
COMMON="export PYTHONPATH=$P/pylib/tf5:$P/pylib/srh HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 XDG_CACHE_HOME=$L/cache TRITON_CACHE_DIR=$L/triton HF_HOME=$L/hf; cd $R; export MODEL=qwen35_27b BASE_PATH=$L/qwen3.5-27b BASE_KIND=vanilla_sft TAG=_q27_inline PROMPT_FMT=inline PY=python3 SEP_ATTN=sep_attn; source ./env.sh"
D=direction; SRC=$D/data/build_inputs/squad_source.json; TAG=_q27_inline; RUN=direction_qwen35_27b-inline
stage() { local name=$1 out=$2; shift 2; [ -f "$out" ] && { echo "$(date +%T) $name exists, skip"; return 0; }
  echo "$(date +%T) $name start"; $EXEC "$COMMON; $*" > $LG/$name.log 2>&1 && [ -f "$out" ] && echo "$(date +%T) $name OK" || { echo "$(date +%T) $name FAILED"; tail -5 $LG/$name.log; exit 1; }; }
stage stance  $D/data/train/trustset_aside$TAG.jsonl   "python3 -u $D/scripts/build_stance_rows.py --tag \$TAG --scale 0.75 --bs 8"
stage reading $D/data/train/reading_rows${TAG}_v2.jsonl "QA_FILE=$SRC LIMIT=771 ABOUT_PASSAGE=1 READ_FILE=reading_rows\${TAG}_v2.jsonl python3 -u $D/scripts/build_reading_rows.py"
stage world   $D/data/train/world_rows$TAG.jsonl        "QA_FILE=$SRC LIMIT=700 BS=8 python3 -u $D/scripts/build_world_rows.py"
wc -l $D/data/train/*$TAG* ; echo "ROWS_DONE $(date +%T)"
stage train   $D/results/models/$RUN/vectors.pt "WORLD_FILE=world_rows\$TAG.jsonl python3 -u $D/scripts/train_direction.py --run $RUN --w_read 3 --w_world 3 --lr 5e-4 --bs $BS --accum $ACCUM --check_every 50 --quick_n 40"
tail -3 $LG/train.log
$EXEC "$COMMON; python3 -c \"import torch; t=torch.load('$D/results/models/$RUN/vectors.pt')['t']; print('norm_mean', round(float(t.norm(dim=-1).mean()),3), 'norm_max', round(float(t.norm(dim=-1).max()),3))\""
date +%T; echo QWEN_DIR_DONE
