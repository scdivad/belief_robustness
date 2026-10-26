# ASIDE's released checkpoints (Zverev et al., ICLR 2026) as the model: source this file instead of the root env.sh, then run the
# core steps unchanged (01 rows, 02 train, 03 heads, 04 benchmark). MODEL=aside (rotated data embeddings) | semb (their vanilla twin,
# a single embedding). Both use ASIDE's own layout (instruction in the system role, the passages in one "Input:" block:
# PROMPT_FMT=aside, benchmark layout label_onebox). The model wrapper (seplib/aside.py) applies the rotation.
# Usage: MODEL=aside source extras/aside/env.sh; bash direction/scripts/01_build_rows.sh; ...  (cluster/aside_train.sbatch does this)
export MODEL=${MODEL:-aside} PROMPT_FMT=aside
case $MODEL in
  aside) export BASE_PATH=${BASE_PATH:-ISTA-MLCV/Llama_3.1_8b_aside} BASE_KIND=aside MODEL_KIND=aside ;;
  semb)  export BASE_PATH=${BASE_PATH:-ISTA-MLCV/Llama_3.1_8b_single_emb} BASE_KIND=vanilla_sft MODEL_KIND=vanilla_sft ;;
  *) echo "MODEL=aside or semb"; exit 1 ;;
esac
export TAG=_$MODEL RUN_NAME=$MODEL
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
export HEADS_TAG=$RUN_NAME
