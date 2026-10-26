# Shared settings, sourced by every run script. Override any of them in the environment before running.
#   MODEL=llama31 (Llama-3.1-8B-Instruct, the run of record) | llama3 (Meta-Llama-3-8B-Instruct, the model of CrAM's paper)
#   PROMPT_FMT=inline (CrAM's prompt: the passages and the question in one user message) | ipython (one passage per tool result)
#   RECIPE=squad (the paper's recipe: reading and open-question rows from SQuAD questions, fakes written by the model itself)
#          | nq (the first recipe: rows from CrAM's NQ questions 300-999 and CrAM's fakes)
# Derived: TAG names the data files (_l31i_inline, ...), RUN_NAME the cell (llama31-inline, ...), SFX the recipe's suffix (_sq or
# empty), DIR_RUN the direction's folder under results/models, RAW_DEFAULT the benchmark output folder.
export MODEL=${MODEL:-llama31}
case $MODEL in
  llama31) export BASE_PATH=${BASE_PATH:-meta-llama/Llama-3.1-8B-Instruct}; export TAG=_l31i ;;
  llama3)  export BASE_PATH=${BASE_PATH:-meta-llama/Meta-Llama-3-8B-Instruct}; export TAG=_l3i ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac                                                                 # BASE_PATH: Hugging Face id or a local snapshot directory
export BASE_KIND=vanilla_sft MODEL_KIND=hf
export PROMPT_FMT=${PROMPT_FMT:-inline}
case $PROMPT_FMT in inline|ipython) ;; *) echo "unknown PROMPT_FMT=$PROMPT_FMT"; exit 1 ;; esac
export TAG=${TAG}_${PROMPT_FMT} RUN_NAME=$MODEL-$PROMPT_FMT
export RECIPE=${RECIPE:-squad}
case $RECIPE in squad) export SFX=_sq RAW_DEFAULT=results/raw_sq ;; nq) export SFX= RAW_DEFAULT=results/raw_fair ;; *) echo "unknown RECIPE=$RECIPE"; exit 1 ;; esac
export DIR_RUN=direction_${RUN_NAME}${SFX}
export CRAM_MODEL=${CRAM_MODEL:-$BASE_PATH}
export PY=${PY:-python}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export ROOT
mkdir -p $ROOT/logs $ROOT/results/raw
