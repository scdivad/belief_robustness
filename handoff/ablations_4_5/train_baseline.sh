#!/usr/bin/env bash
# Fresh zero-init control with exactly the bundled rows and effective batch 16.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${BASE_PATH:?Set BASE_PATH to a local Llama-3.1-8B-Instruct snapshot or accessible HF ID}"
export BASE_KIND=vanilla_sft PROMPT_FMT=inline TAG=_article_l31i_inline
export STANCE_FILE=stance_rows_article_l31i_inline.jsonl
export READ_FILE=reading_rows_article_l31i_inline.jsonl
export OPEN_FILE=open_rows_article_l31i_inline.jsonl
export SQUAD_SPLIT_MODE=article
export SQUAD_SPLIT_MANIFEST="$PWD/direction/data/splits/squad_article_seed0_held100.json"
export CHECK_BS=${CHECK_BS:-1}
PY=${PY:-python}
"$PY" handoff/ablations_4_5/restore_rows.py
"$PY" direction/scripts/audit_split.py --rows "direction/data/train/$STANCE_FILE" "direction/data/train/$READ_FILE" "direction/data/train/$OPEN_FILE"
"$PY" -u scripts/direction_stage.py direction/scripts/train_direction.py --run "${RUN:-handoff_baseline_seed0}" --seed 0 --bs 1 --accum 16 --epochs 2 --lr 5e-4 --max_len 1400 --w_read 3 --w_open 3 --quick_n 40 --check_every 100 --save_every 1 --keep_read_rows "$@"
