# Shared settings for the row-type ablation on vision-h01 (one NVIDIA A10, 23 GB).
# Same data/model settings as ablation3/env.sh; only the machine paths differ.
export BR=/home/sp58/belief_rowtypes
export PY=/scratch/sp58_belief_rowtypes/venv/bin/python
export HF_HOME=/scratch/sp58_belief_rowtypes/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BASE_PATH=$HF_HOME/hub/models--unsloth--Meta-Llama-3.1-8B-Instruct/snapshots/a2856192dd7c25b842431f39c179a6c2c2f627d1
export BASE_KIND=vanilla_sft PROMPT_FMT=inline SEP_ATTN=sdpa TAG=_article_l31i_inline
export STANCE_FILE=stance_rows_article_l31i_inline.jsonl READ_FILE=reading_rows_article_l31i_inline.jsonl OPEN_FILE=open_rows_article_l31i_inline.jsonl
export SQUAD_SPLIT_MODE=article SQUAD_SPLIT_MANIFEST=$BR/direction/data/splits/squad_article_seed0_held100.json
export CHECK_BS=${CHECK_BS:-8} OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
