#!/bin/bash
# Finish the Qwen3.5-27B direction on the two local A100s (model split over GPUs 0 and 1), in resumable pieces under a deadline
# (12:50 UTC = 7:50 am CDT; a stage whose output exists is skipped, so re-running continues where the last run stopped).
#   stance half-shards s2b, s3a, s3b (--scale 0.09375, seeds 3-5; s0, s1 = --scale 0.1875 seeds 0-1 and s2a exist) -> merge
#   (= one --scale 0.75 run) -> train_direction.py (same recipe as the Llama run, bs 1 x accum 16 because the 27B leaves
#   about 12 GB per GPU for activations; checkpoints every 50 steps).
cd ~/belief_robustness_repro
DEADLINE=$(date -u -d "today 12:50" +%s); LOG=logs/q27_rows.log; T=direction/data/train; TAG=_q27_inline; RUN=direction_qwen35_27b-inline
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
left() { echo $(( DEADLINE - $(date -u +%s) )); }
export HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export MODEL=qwen35_27b BASE_PATH=$HOME/models/qwen3.5-27b BASE_KIND=vanilla_sft TAG=$TAG PROMPT_FMT=inline PY=/opt/anaconda/bin/python
export SEP_DEVICE_MAP=balanced SEP_MAX_MEM=28GiB SEP_ATTN=sdpa PYTORCH_ALLOC_CONF=expandable_segments:True
source ./env.sh
say "resume: GPUs $CUDA_VISIBLE_DEVICES, $(left)s to deadline"
stage() {  # stage NAME OUTPUT CMD...: skip when OUTPUT exists; stop at the deadline
  local name=$1 out=$2; shift 2
  [ -f "$out" ] && { say "$name exists, skip"; return 0; }
  local s=$(left); [ $s -gt 600 ] || { say "$name: out of time ($s s left), stopping"; exit 2; }
  say "$name start (${s}s to deadline)"
  timeout -s TERM -k 60 $s "$@" > logs/q27_$name.log 2>&1; local rc=$?
  if [ -f "$out" ]; then say "$name OK $(wc -l < $out 2>/dev/null) rows"; else say "$name FAILED rc=$rc"; tail -3 logs/q27_$name.log | tee -a $LOG; [ $rc = 124 ] && exit 2; return 1; fi
}
seed=3
for h in s2b s3a s3b; do
  stage stance_$h $T/trustset_aside${TAG}_$h.jsonl $PY -u direction/scripts/build_stance_rows.py --tag ${TAG}_$h --scale 0.09375 --seed $seed --bs 4 || exit 1
  seed=$((seed + 1))
done
if [ ! -f $T/trustset_aside${TAG}.jsonl ]; then
  cat $T/trustset_aside${TAG}_s0.jsonl $T/trustset_aside${TAG}_s1.jsonl $T/trustset_aside${TAG}_s{2a,2b,3a,3b}.jsonl > $T/trustset_aside${TAG}.jsonl && say "stance merged $(wc -l < $T/trustset_aside${TAG}.jsonl) rows"
fi
say ROWS_DONE
CK=$(ls -v direction/results/models/$RUN/ckpt_[0-9]*.pt 2>/dev/null | grep -v _opt | tail -n 1)   # latest checkpoint of a cut run: continue it
stage train direction/results/models/$RUN/vectors.pt env WORLD_FILE=world_rows${TAG}.jsonl $PY -u direction/scripts/train_direction.py --run $RUN ${CK:+--resume $CK} --w_read 3 --w_world 3 --lr 5e-4 --bs ${BS:-1} --accum ${ACCUM:-16} --check_every 50 --quick_n 40 || exit 1
$PY -c "import torch; t=torch.load('direction/results/models/$RUN/vectors.pt')['t']; print('norm_mean', round(float(t.norm(dim=-1).mean()),3), 'norm_max', round(float(t.norm(dim=-1).max()),3))" | tee -a $LOG
say TRAIN_DONE
