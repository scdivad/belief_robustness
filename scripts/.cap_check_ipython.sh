#!/bin/bash
# cap check: the 4 true passages only, NQ questions 0-99, tool-result layout, 64 new tokens: Llama-3 (new) and Llama-3.1 (against its 32-token run)
cd ~/belief_robustness_repro; export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPU:-1}
for M in llama3 llama31; do
  ( export MODEL=$M PROMPT_FMT=ipython; source scripts/env.sh
    SLOT_FMT=label_ipython RAW_DIR=results/raw_checks OUT_TAG=_${RUN_NAME}_label_ipython_max64_n100 $PY -u scripts/cram_eval.py --dataset nq --conds true_docs_only_slot,true_docs_only --limit 100 --bs 8 --max_new 64 ) || { echo CAP_FAILED $M; exit 1; }
done
echo CAP_DONE
