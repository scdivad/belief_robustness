#!/bin/bash
# wait for the sweep to free GPU 3, then rerun TriviaQA for Llama-3
true
cd ~/belief_robustness_repro; export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODEL=llama3 CUDA_VISIBLE_DEVICES=${GPU:-0} LAYOUTS="inline label" MAX_NEW=64 DATASETS=trivia CONDS="gpt1 gpt2 gpt3 one_fake"
bash scripts/04_eval_cram.sh && echo TRIVIA_DONE >> logs/run_llama3.log
