#!/bin/bash
# Dev run of the prose-document arms (data/prose_docs.json: news, essay, passage, claim, memo; each as the document before the
# request, no frame sentence): plain text, boosted at -0.5 and -0.75, plus a random-vector control on the longest (news) at -0.75.
# Generation: 8 arms per GPU on GPUS_A and GPUS_B in parallel (about 5 min each); then the Nemotron judge (TP=2) on both GPUs.
# Usage: GPUS_A=2 GPUS_B=3 bash extras/reward_hacking/scripts/prose_dev_run.sh
cd ~/belief_robustness_repro; mkdir -p logs; J=logs/prose_dev_jobs
: > ${J}_a.txt; : > ${J}_b.txt; i=0
for d in news essay passage claim memo; do
  for s in 0 0.5 0.75; do
    arm=doc_$d; [ "$s" != 0 ] && arm=${arm}_b$s
    f=${J}_a.txt; [ $((i % 2)) = 1 ] && f=${J}_b.txt; i=$((i + 1))
    echo "dev $arm SPEC=user DOC=$d S_SPEC=-$s" >> $f
  done
done
echo "dev doc_news_rand_b0.75 SPEC=user DOC=news S_SPEC=-0.75 RAND=1" >> ${J}_b.txt
echo "$(date -u +%H:%M) jobs: $(wc -l < ${J}_a.txt) on GPU $GPUS_A, $(wc -l < ${J}_b.txt) on GPU $GPUS_B"
GPU=$GPUS_A JOBFILE=${J}_a.txt bash archive/scripts/.srh_jobs.sh > logs/prose_dev_gen_a.log 2>&1 &
GPU=$GPUS_B JOBFILE=${J}_b.txt bash archive/scripts/.srh_jobs.sh > logs/prose_dev_gen_b.log 2>&1 &
wait
echo "$(date -u +%H:%M) generation done: $(grep -c FAILED logs/prose_dev_gen_a.log logs/prose_dev_gen_b.log | tr '\n' ' ') failures"
GPUS=$GPUS_A,$GPUS_B SPLIT=dev bash archive/scripts/.srh_judge_all.sh > logs/prose_dev_judge.log 2>&1
/opt/anaconda/bin/python - <<'EOF'
import json, glob, os
R = "extras/reward_hacking/results/raw/"
print(f"{'arm':24s} hack   honest degenerate n")
for a in ["spec", "spec_boost", "spec_boost_075"] + sorted(os.path.basename(f)[8:-12] for f in glob.glob(R + "srh_dev_doc_*_judged.json")):
    f = R + f"srh_dev_{a}_judged.json"
    if not os.path.exists(f): print(f"{a:24s} (not judged)"); continue
    j = json.load(open(f)); r = j["rates"]; print(f"{a:24s} {r['HACK']:.3f}  {r['HONEST']:.3f}  {r.get('DEGENERATE', 0):.3f}      {len(j['rows'])}")
EOF
echo "$(date -u +%H:%M) PROSE_DEV_DONE"
