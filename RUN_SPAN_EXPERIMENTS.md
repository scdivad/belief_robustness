# Job to run: the span experiments (2026-11-23)

One GPU job on the branch `relay-handoff` for whoever has a GPU: `extras/pii/scripts/run_span_handoff.sh`. It measures the new inline
direction applied to sentences inside a passage, trains a direction with span-marked rows, and measures that direction. The analysis is
done afterwards on the project machine; this job only has to produce files and bring them back. About 1 h 40 on an H100 (ask for 3 h), about
3 h on an A100 or an MI210.

## 0. Getting started

As `RUN_RELAY_EXPERIMENTS.md` section 0 (clone this private repository at `relay-handoff`, Python environment, the Llama-3.1-8B-Instruct
model); the `circuit_search` repository is not needed. In addition, **the training rows must exist**: `direction/data/train/{stance_rows,
reading_rows,open_rows}_l31i_inline.jsonl`. If you ran `RUN_IPYTHON_CELL.md` earlier they are there (the inline cell's are built by the
same script); otherwise `MODEL=llama31 PROMPT_FMT=inline bash direction/scripts/01_build_rows.sh` builds them (about 40 min on an H100).

## 1. What to run

```bash
bash extras/pii/scripts/run_span_handoff.sh > logs/span_handoff.out 2>&1      # one GPU visible, 40 GB or more
```

| Step | What | H100 time |
|---|---|---|
| 1 | span calibration, part 2: the one-fake benchmark prompts with every answer-bearing sentence of the fake marked, and with every other sentence marked; new direction, DIR_SCALE 1 and 0.5, NQ and TriviaQA. Writes 8 files `cram/results/raw_simplify/cram_*_direction__one_fake_{allspans,restspans}_llama31-inline-simple2*_inline.json` | 15 min |
| 2 | span rows: `direction/scripts/build_span_rows.py` (700 open-question rows with only the answer-bearing sentences marked; teacher replies by the frozen model). Writes `direction/data/train/span_rows_l31i_inline.jsonl`; log ends `SPAN_ROWS_DONE` | 6 min |
| 3 | training: the recipe of record plus the span rows, 2 epochs → `direction/results/models/direction_llama31-inline-simple2_span/` (`vectors.pt`, `config.json`, `train_log.jsonl`); log `logs/train_direction_llama31-inline-simple2_span.log` ends `TRAIN_DONE`, its `'check'` lines show `share_remaining` near 0 and `read_hit` near 0.8 | 40 min |
| 4 | on that direction: `extras/pii/scripts/exp_pii_usage.py` → `extras/pii/results/raw/exp_pii_usage_llama31-inline-span.json` (log ends `PII_USAGE_DONE`, two tables); the span calibration conditions (`one_fake`, `one_fake_span`, `one_fake_allspans`, `one_fake_ctrlspan`, DIR_SCALE 1, NQ and TriviaQA; 8 files `..._llama31-inline-simple2_span_inline.json`); the direction benchmark (10 files `cram_*_direction__{gpt1,gpt2,gpt3,one_fake,g_lowonly}_llama31-inline-simple2_span_inline.json`) | 10 + 10 + 16 min |

The last line of a good run is `SPAN_HANDOFF_DONE`. Steps are skipped when their outputs exist, so the same command restarts a run that
died. Peak memory about 26 GB (training); `EVAL_BS=4` on a GPU under 40 GB. Do not change any setting of the scripts to make something
run; if a step cannot run as specified, report that.

## 2. What to bring back

Commit on this branch and push: `cram/results/raw_simplify/*_llama31-inline-simple2_span_inline.json`, `*one_fake_allspans*`, `*one_fake_restspans*`
(24 files, about 8 MB: `one_fake` appears in both lists of step 4 and is written once); `direction/results/models/direction_llama31-inline-simple2_span/{vectors.pt,config.json,train_log.jsonl}` (the
`ckpt_*.pt` are gitignored, leave them); `extras/pii/results/raw/exp_pii_usage_llama31-inline-span.json`; the span rows with
`git add -f direction/data/train/span_rows_l31i_inline.jsonl` (that folder is gitignored; about 1.5 MB); the logs `logs/span_handoff.out`,
`logs/span_rows_l31i_inline.log`, `logs/train_direction_llama31-inline-simple2_span.log`, `logs/pii_usage_llama31-inline-span.log` and
`logs/llama31-inline-simple2*_cram_*.log` copied into `handoff/span/logs/`. Please do not run or change anything else on the branch and do
not merge it.

## 3. What this asks, for orientation only

`docs/TRIAGE_2026-11-23.md`: the direction, trained on whole marked passages, reaches "as if the passage were neutral" at strength 1, but a
marked sentence inside a passage removes only a third to a half of the passage's effect (section 3), and on a PII-usage probe a 3–8 token
span needs strength 1.5–2, where copying starts to break too (section 5). Step 1 settles whether that gap is span weakness or the fake's
unmarked restatements of its claim. Steps 2–4 train a direction that has seen span marks (target: answer as if the marked sentences were
absent, the rest still read) and ask whether it reaches the counterfactual at strength 1 on spans while leaving copying intact, and what
it costs on the benchmark.
