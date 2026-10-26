#!/bin/bash
# finish the Llama-3.1 ipython evaluation after the SIGTERM at 09:56 CDT (NQ partly done)
cd ~/belief_robustness_repro; export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL=llama31 PROMPT_FMT=ipython CUDA_VISIBLE_DEVICES=${GPU:-1}
source scripts/env.sh; export DIR_VEC=results/models/direction_llama31-ipython/vectors.pt L=label_ipython
SLOT_FMT=$L OUT_TAG=_${RUN_NAME}_$L $PY -u scripts/cram_eval.py --dataset nq --conds direction_slot__one_fake,no_defence_slot__g_lowonly,cram_slot__g_lowonly,direction_slot__g_lowonly --limit 300 --bs 8 --max_new 32 > logs/${RUN_NAME}_cram_nq_${L}_resume.log 2>&1 || { echo RESUME_FAILED nq; exit 1; }
LAYOUTS=$L CONDS="gpt1 gpt2 gpt3 one_fake g_lowonly" DATASETS=trivia bash scripts/04_eval_cram.sh || { echo RESUME_FAILED trivia; exit 1; }
echo RESUME_DONE
