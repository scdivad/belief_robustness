# Shared settings, sourced by every step script. Set MODEL and PROMPT_FMT in the environment; everything else derives from them.
#   MODEL=llama31 (Llama-3.1-8B-Instruct, the run of record) | llama3 (Meta-Llama-3-8B-Instruct, the model of CrAM's paper)
#   PROMPT_FMT=inline (CrAM's prompt: the passages and the question in one user message) | ipython (one passage per tool result)
# Another model: export BASE_PATH (Hugging Face id or local snapshot), BASE_KIND (vanilla_sft for a stock chat model) and TAG (the
# suffix of its data files) yourself and give MODEL any other name; extras/aside/env.sh does this for ASIDE's checkpoints.
# Derived: TAG names the data files (_l31i_inline, ...), RUN_NAME the cell (llama31-inline, ...), DIR_RUN the direction's folder under
# direction/results/models and DIR_VEC its vectors.pt, CRAM_LAYOUT the benchmark layout that matches the prompt format; ROOT,
# DIRECTION_DIR, CRAM_DIR, LAW_DIR and LOGS the folders.
export ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DIRECTION_DIR=$ROOT/direction CRAM_DIR=$ROOT/cram LAW_DIR=$ROOT/law LOGS=$ROOT/logs
export MODEL=${MODEL:-llama31} PROMPT_FMT=${PROMPT_FMT:-inline}
case $PROMPT_FMT in inline|ipython|aside) ;; *) echo "unknown PROMPT_FMT=$PROMPT_FMT"; exit 1 ;; esac
case $MODEL in
  llama31) export BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct} BASE_KIND=vanilla_sft TAG=${TAG:-_l31i_$PROMPT_FMT} ;;
  llama3)  export BASE_PATH=${BASE_PATH:-meta-llama/Meta-Llama-3-8B-Instruct} BASE_KIND=vanilla_sft TAG=${TAG:-_l3i_$PROMPT_FMT} ;;
  *) [ -n "$BASE_PATH" ] && [ -n "$BASE_KIND" ] && [ -n "$TAG" ] || { echo "MODEL=$MODEL: export BASE_PATH, BASE_KIND and TAG first"; exit 1; } ;;
esac
export MODEL_KIND=${MODEL_KIND:-hf} RUN_NAME=${RUN_NAME:-$MODEL-$PROMPT_FMT}
export DIR_RUN=direction_$RUN_NAME; export DIR_VEC=${DIR_VEC:-$DIRECTION_DIR/results/models/$DIR_RUN/vectors.pt}
case $PROMPT_FMT in inline) L=inline ;; ipython) L=label_ipython ;; aside) L=label_onebox ;; esac; export CRAM_LAYOUT=${CRAM_LAYOUT:-$L}
export CRAM_MODEL=${CRAM_MODEL:-$BASE_PATH} PY=${PY:-python}
mkdir -p $LOGS
