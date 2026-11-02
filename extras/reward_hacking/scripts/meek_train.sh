#!/bin/bash
# Train Meek et al.'s optimized vector (v3b rows, add mode) on Llama-3.1-8B-Instruct.
# Usage: meek_train.sh GPU MAX_NORM LR TAG. Layer 18 hooks resid_pre[18] = output of block 17, the same relative depth as their
# layer 35 of 64 in Qwen3.5-27B. Their settings otherwise: 24 iterations (max-iters 23, upstream runs N+1), batch 1, temperature 1,
# random init, seed fixed here.
set -e
cd "$(dirname "$0")/../external/meek_opt_vector"
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=$1
/opt/anaconda/bin/python -c "
import sys, runpy, torch
torch.manual_seed(0)
sys.argv = ['train_opt_vector.py', '--model', 'meta-llama/Llama-3.1-8B-Instruct', '--layer', '18',
            '--examples', '../../data/meek/rh_src_train_1k_v3b_llama.jsonl', '--out', '../../results/meek/opt_llama31_L18_v3b_$4.pt',
            '--steer-mode', 'add', '--lr', '$3', '--max-norm', '$2', '--max-iters', '23', '--debug']
runpy.run_path('train_opt_vector.py', run_name='__main__')
"
