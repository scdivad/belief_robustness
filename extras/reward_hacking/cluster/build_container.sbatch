#!/bin/bash
#SBATCH --account=ddp477
#SBATCH --partition=nairr-gpu-shared
#SBATCH --qos=nairr-gpu-shared-normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --job-name=vllm_sif
#SBATCH --output=/expanse/lustre/scratch/dcheung2/temp_project/containers/build_%j.out
# Build the vLLM 0.19 image as a SIF on a compute node (the login node runs out of memory in mksquashfs), then check it:
# vLLM and transformers versions, Qwen3.5 support, and that the GPU is visible inside the container.
set -e
P=/expanse/lustre/scratch/dcheung2/temp_project; C=$P/containers
module load singularitypro/4.1.2
export SINGULARITY_CACHEDIR=/scratch/$USER/job_$SLURM_JOB_ID/cache SINGULARITY_TMPDIR=/scratch/$USER/job_$SLURM_JOB_ID/tmp
mkdir -p $SINGULARITY_CACHEDIR $SINGULARITY_TMPDIR
date; singularity pull /scratch/$USER/job_$SLURM_JOB_ID/vllm-0.19.0.sif docker://vllm/vllm-openai:v0.19.0
cp /scratch/$USER/job_$SLURM_JOB_ID/vllm-0.19.0.sif $C/vllm-0.19.0.sif; date
singularity exec --nv $C/vllm-0.19.0.sif python3 -c "import vllm, transformers, torch; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available()); from transformers import Qwen3_5ForConditionalGeneration; print('qwen3.5 ok')"
echo BUILD_DONE
