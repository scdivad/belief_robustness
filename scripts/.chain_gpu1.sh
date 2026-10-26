#!/bin/bash
# GPU 1 chain: wait for the running smoke test, run the head-selection precision check, then build and train the Llama-3 tool-layout direction
cd ~/belief_robustness_repro; export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=1
while kill -0 633609 2>/dev/null; do sleep 10; done
echo "$(date -u +%H:%M) smoke finished; precision check"
python -u /tmp/claude-1021/-home-davidsc2-sep/069b0827-6504-4bfc-9c07-e654aeeecdfa/scratchpad/heads_precision_check.py > logs/heads_precision_check.log 2>&1
echo "$(date -u +%H:%M) precision check exit $?; local queue"
GPU=1 bash scripts/.queue_fair_local.sh > logs/queue_fair_local.log 2>&1
echo "$(date -u +%H:%M) CHAIN_DONE"
