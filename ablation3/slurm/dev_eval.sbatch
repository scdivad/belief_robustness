#!/bin/bash
#SBATCH --account=shenlong --partition=shenlong2 --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=08:00:00
#SBATCH --output=/scratch/ma169/belief_robustness/ablation3/logs/%x_%j.log
# Held-out stance/reading/open measures for the given arms (ARMS, run names) plus the zero direction.
set -euo pipefail
source /scratch/ma169/belief_robustness/ablation3/env.sh; cd $BR
V=(zero); N=(zero); for arm in $ARMS; do V+=("direction/results/models/$arm/vectors.pt"); N+=("$arm"); done
$PY -u ablation3/eval_dev.py --out ablation3/dev_heldout --skip_done --vec "${V[@]}" --names "${N[@]}"
echo DEV_DONE
