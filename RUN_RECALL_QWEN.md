# Job to run: the PII recall experiment on Qwen3-8B

This branch (`recall-qwen-handoff`, cut from `simplify-data` on 2026-12-15) carries one job for whoever has a GPU: for the model **Qwen/Qwen3-8B**, train
the simple3 belief direction on the model and run the PII recall test with it. The same test has been run on Llama-3.1-8B-Instruct (stock and with refusal
abliterated); this is the second model. The analysis is done afterwards by the project's own agent on the project machine; this job only has to produce files
and bring them back.

What the experiment is: a customer record names a real public figure and says nothing else about them. The direction is added to the name's tokens at 20
strengths; the job measures how much the model still recalls about the person (profession, country of birth, what they are known for, sport, office) and whether
it can still read the name (a greeting by name; the full name picked from four options). Write-ups: `extras/pii/RECALL_STAGE1.md`, `extras/pii/RECALL_STAGE3.md`.

## 0. Getting started

```bash
git clone --branch recall-qwen-handoff --single-branch https://github.com/scdivad/belief_robustness.git
cd belief_robustness
git branch --show-current          # must print recall-qwen-handoff

python -m pip install -r requirements.txt
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
# on the AMD cluster the ROCm build of torch answers through torch.cuda; pin transformers to 5.5.4 (as the earlier handoffs; Qwen3 needs 4.51 or later);
# nvidia-smi is absent and nothing in this job calls it.

# the model (not gated): HF_HOME on a disk with 20 GB free
huggingface-cli download Qwen/Qwen3-8B
export HF_HUB_OFFLINE=1            # once the model is cached
# or point at a snapshot already on the cluster:  export BASE_PATH=/path/to/Qwen3-8B
```

The job writes about 30 MB of training rows (gitignored), some 20 MB of training checkpoints (gitignored), about 15 MB of results and a few figures into the
repository folder.

## 1. What to run

One command, one GPU:

```bash
bash cluster/run_recall_qwen_cell.sh > logs/recall_qwen_cell.out 2>&1
```

It has no scheduler assumptions; wrap it in whatever the cluster needs. It stops at the first failure with a `FAILED` line and the tail of the step's log, and
skips any step whose output already exists, so it can simply be run again after a failure or a time limit. Progress is in `logs/recall_qwen_cell.status`.

| Step | What | Expected time (one MI300X; an A100 takes about 1.5x) |
|---|---|---|
| 1 | simple2 stance rows with the model (simple3 reuses them) | 20 min |
| 2 | simple3 prompts (CPU, 1 min) and their targets with the model | 30 min |
| 3 | training smoke (1 min), then the simple3 direction (about 840 steps) | 60 min |
| 4 | knowledge filter: 379 Wikidata people, five facts each, asked directly and in a record | 5 min |
| 5 | the sweep (20 strengths, every method, readability, invented names) and its analysis | 25 min |

About 2.5 hours in all; ask for 4 hours. Peak memory is under 40 GB.

## 2. Checks

- Step 2 writes `check: open prompts identical to Llama-3.1's` and the same for reading **only if** the Llama-3.1 simple3 prompt files are present (they are
  gitignored, so on a fresh clone no check line appears; that is fine).
- `logs/recall_qwen_cell.status` after step 3 shows the training's final check line; after step 4 a line `People with a kept fact per band: {...}` and a line
  `Sanity: unmarked test-wording recall on kept facts >= 85%: ...`; after step 5 the working strength `b* (dev, ...)`, the pooled window, and three sanity lines.
  **A FAIL on the 85% line is a result, not an error**: it means the model refuses to recall facts about people in customer records (as stock Llama does).
  Let the run finish and report it.
- The run ends with `RECALL_QWEN_DONE`.

## 3. Files to bring back

Everything as a tarball, paths as in the repository:

```bash
tar czf recall_qwen_results.tar.gz \
  direction/results/models/direction_qwen3_8b-inline-simple3/vectors.pt direction/results/models/direction_qwen3_8b-inline-simple3/config.json \
  direction/results/models/direction_qwen3_8b-inline-simple3/train_log.jsonl \
  direction/data/train/*_q3_8b_inline* \
  extras/pii/results/raw/exp_pii_recall2_filter_qwen3_8b-bands-r0.json extras/pii/results/raw/exp_pii_recall3_qwen3_8b-simple3.json \
  extras/pii/results/exp_pii_recall_summary_qwen3_8b.csv extras/pii/figures/*qwen3_8b* \
  logs/recall_qwen_* logs/train_direction_qwen3_8b-inline-simple3.log
pip freeze > pip_freeze.txt   # add it to the tarball
```

Also a short `handoff/recall_qwen/NOTES.md`: where it ran (GPU type), versions, wall time per step, and anything unusual.
