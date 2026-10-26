#!/bin/bash
# Mechanics smoke of the ASIDE code path on the stock Llama-3.1 (no ASIDE weights locally): kinds aside (rotation) and vanilla_sft, 16 NQ
# questions, the one-box slot layout; then find_heads with the rotated kind (bf16, 1 question, CHECK against the hook path).
cd ~/belief_robustness_repro; export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=3
export CRAM_MODEL=meta-llama/Llama-3.1-8B-Instruct SLOT_FMT=label_onebox RAW_DIR=results/raw_checks DIR_VEC=results/direction_v2/vectors.pt
for K in aside vanilla_sft; do
  echo "== kind $K"
  MODEL_KIND=$K OUT_TAG=_smoke_$K python -u scripts/cram_eval.py --dataset nq --conds true_docs_only_slot,closed_book_slot,no_defence_slot__gpt1,cram_slot__gpt1,direction_slot__gpt1 --limit 16 --bs 8 --max_new 32 2>&1 | grep -v "Loading\|cpp ext" || echo "SMOKE_FAILED $K"
done
echo "== find_heads aside kind"
MODEL_KIND=aside DATASET=nq TAG=smoke_aside N=1 CHECK=1 DTYPE=bf16 python -u scripts/find_heads.py 2>&1 | grep -v "Loading\|cpp ext" || echo "SMOKE_FAILED heads"
rm -f data/cram/heads_scores_mean_nq_smoke_aside.json
echo SMOKE_PATH_DONE
