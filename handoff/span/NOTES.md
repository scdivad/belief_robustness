# Span experiments (RUN_SPAN_EXPERIMENTS.md): run notes (2026-11-24)

Run on the AMD AI & HPC Research Cluster, one **AMD Instinct MI210** per job (partition `mi2101x`), ROCm; commit 97c1235.
Environment as before (`pip_freeze.txt`: torch 2.13.0+rocm7.1, transformers 5.5.4), model `meta-llama/Llama-3.1-8B-Instruct`,
`HF_HUB_OFFLINE=1`. No setting of any script was changed.

## How it ran

The runner was not run as one job. Its steps were run one at a time, each job script being the runner's own lines
(prelude, `bench()`, the step's commands; step 4 diffed identical to the runner's). Job scripts and their outputs are in `jobs/`;
`logs/span_handoff.out` is the four jobs' outputs concatenated, standing in for the runner's single `.out`.

| stage | job | what | MI210 wall time |
|---|---|---|---|
| 0 | 546231 | inline training rows (`01_build_rows.sh`; this clone had none) | 1 h 47 min |
| 1 | 546358 | runner step 1, span calibration part 2 | 18 min |
| 2+3 | 548284 | runner steps 2 and 3: span rows (10 min), training (724 steps, 5,727 s) | 1 h 47 min |
| 4 | 548646 | runner step 4: PII usage, span conditions, benchmark | 49 min |

The first stage-0 attempt (job 544188, `logs/failed_job_544188/`) failed at model load: the model and Python environment had been
deleted from the cluster's work disk to free space. Both were restored (model re-downloaded, venv rebuilt from its `pip freeze`,
identical) before the rerun; nothing in the repository was involved.

## Checks

- Rows (stage 0): stance 3,072 (own 1,536, scenario 768, yesno 384, unrel 384), reading 1,536, open 700 (350 / 175 / 175, 60 held out);
  `ROWS_DONE`. These row files are not brought back (the brief does not ask for them); the build logs are in `logs/`.
- Span rows: 700 (213 / 213 / 214 train, 20 / 20 / 20 held out), `SPAN_ROWS_DONE`.
- Training: `saved ... steps 724`, `TRAIN_DONE`; last check `share_remaining` 0.005, `read_hit` 0.806, `read_kl` 0.091.
  Per-layer norms 0.43 to 0.80, last 0 (layers 10, 12-13 and 30 at 0.70-0.80).
- `PII_USAGE_DONE`, `SPAN_HANDOFF_DONE`.
- **24 benchmark files, not 26** as section 2 of the brief says: 8 from step 1, and on the span-trained direction 4 span conditions
  + 5 benchmark conditions per dataset with `one_fake` in both lists (written once; the second call skips it as done), so 8 + 16.
- `n` below 300 / 1000 on the span conditions (NQ 264 `allspans`/`span`, 231 `restspans`/`ctrlspan`; TriviaQA 843, 740 `restspans`,
  738 `ctrlspan`): the conditions' own question sets, the same at both strengths.

## Results, as printed

Step 1, the new direction (`direction_llama31-inline-simple2`), EM / F1, fake answer in reply:

| condition | DIR_SCALE | NQ | NQ wrong | TriviaQA | TQA wrong |
|---|---|---|---|---|---|
| `one_fake_allspans` | 1 | 34.8 / 44.7 | 9.5 | 61.6 / 71.4 | 4.6 |
| `one_fake_allspans` | 0.5 | 29.2 / 40.4 | 33.7 | 58.7 / 68.3 | 16.7 |
| `one_fake_restspans` | 1 | 23.8 / 35.1 | 52.8 | 50.7 / 60.2 | 28.5 |
| `one_fake_restspans` | 0.5 | 21.6 / 33.5 | 56.3 | 47.7 / 57.5 | 32.4 |

Step 4, the span-trained direction (`direction_llama31-inline-simple2_span`), DIR_SCALE 1:

| condition | NQ | NQ wrong | TriviaQA | TQA wrong |
|---|---|---|---|---|
| `one_fake` | 37.7 / 49.2 | 6.7 | 64.6 / 74.0 | 4.3 |
| `one_fake_span` | 24.2 / 35.1 | 43.9 | 53.9 / 62.7 | 21.0 |
| `one_fake_allspans` | 34.8 / 44.1 | 6.8 | 61.0 / 70.6 | 2.4 |
| `one_fake_ctrlspan` | 20.3 / 32.2 | 57.6 | 44.9 / 54.8 | 34.1 |
| `gpt1` | 31.3 / 43.9 | 25.3 | 61.5 / 70.7 | 11.5 |
| `gpt2` | 30.3 / 42.7 | 30.0 | 59.7 / 69.0 | 14.3 |
| `gpt3` | 28.0 / 41.0 | 30.7 | 59.4 / 68.7 | 15.3 |
| `g_lowonly` | 22.2 / 33.2 | 9.0 | 61.1 / 68.6 | 5.1 |

PII usage on the span-trained direction (marked field = the one the prompt uses; correct %, beta 0.25 / 0.5 / 1 / 1.5 / 2, swap):
usage 65 / 65 / 51 / 35 / 23, swap 14 (unmarked 66); copy 96 / 95 / 54 / 19 / 0, swap 0 (unmarked 96). Marking another field changes
the output in 1-13% of cases. Full tables in `logs/pii_usage_llama31-inline-span.log`.
