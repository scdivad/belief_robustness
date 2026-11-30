# Row-type ablation: what each loss term contributes — results (2026-11-30)

Protocol fixed in advance in `PREREGISTRATION.md`. Llama-3.1-8B-Instruct, inline layout, handoff rows and recipe, seed 0,
one NVIDIA A10 (23 GB) on vision-h01, no CPU offload, torch 2.10.0+cu128, transformers 5.8.0. Branch `ablation-row-types`.
Analysis only: no arm is selected and the test rows were not run.

**Variant: every arm is "weight 0, matched schedule"** (`--keep_zero_rows`). The rows of a zero-weight term stay in the
data and the shuffled order with a loss of exactly zero. All seven arms have the same 5,148 rows, the same row order in
both epochs and the same 644 updates (`results/schedule_check.json`: all hashes equal). The "rows removed" variant was
not run.

## In one paragraph

Each term does one job, and the reading term is what makes the other two selective. **Without the reading term**, any
suppression term (stance, open, or both) learns to make the model ignore the marked text: reading answer inclusion falls
from 84 % to 16–17 %. **Without the open term**, persuasion is still suppressed and reading is at its best, but facts
from untrusted text come through almost as in the frozen model (held-out fake inclusion 62 % vs 67 % frozen; QA fakes'
effect left 87 %). **Without the stance term**, fact suppression and reading are unchanged but about half of the
persuasive pull remains (55 %). The stance term does not carry over to facts, and the open term carries over to
persuasion only in part.

## Development results (strength 1; held-out SQuAD/law rows and NQ + TriviaQA rows 900–999)

| arm | stance:read:open | stance pull left % ↓ | reading ans. incl. % ↑ | reading KL ↓ | open KL ↓ | open fake incl. % ↓ | open gold incl. % ↑ | QA fakes' effect left % ↓ | QA acc. recovered % ↑ | QA low-scored true kept % ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| **full (baseline)** | 1:3:3 | 2.0 | 84.0 | 0.053 | 0.075 | 4.4 | 55.0 | 38.7 | 79.1 | 50.0 |
| no reading | 1:0:3 | 0.3 | **16.0** | **1.633** | 0.009 | 2.2 | 56.7 | 28.8 | 85.5 | **11.9** |
| no open | 1:3:0 | −2.8 | 89.3 | 0.022 | **0.661** | **62.2** | 46.7 | **87.4** | **31.8** | 95.2 |
| no stance | 0:3:3 | **55.3** | 84.0 | 0.037 | 0.094 | 2.2 | 55.0 | 36.9 | 80.0 | 40.5 |
| stance only | 1:0:0 | −0.9 | **16.0** | **0.962** | 0.049 | 4.4 | 55.0 | 54.5 | 59.1 | 40.5 |
| reading only | 0:3:0 | 99.2 | 88.0 | 0.009 | 0.928 | 66.7 | 43.3 | 110.8 | −16.4 | 107.1 |
| open only | 0:0:3 | 0.3 | **17.3** | **1.684** | 0.006 | 2.2 | 56.7 | 27.9 | 80.9 | 14.3 |
| ablation 3's 1:3:3 (trained on A6000, evaluated here) | 1:3:3 | 0.7 | 82.7 | 0.056 | 0.074 | 2.2 | 55.0 | 36.5 | 85.5 | 47.6 |
| frozen model (zero vector) | – | 100 | 90.7 | 0 | 0.974 | 66.7 | 45.0 | – | – | – |

Bold marks the large changes from the baseline. Dev sizes: 112 stance items, 75 reading-answer rows, 45 open rows with a
fake (one row = 2.2 points), 60 open rows, 200 QA questions (146 eligible for the low-scored-true measure, where one
question moves it about 2.4 points). More columns (raw fake-answer and gold rates, the one-fake setting, the
direction-free controls) are in `results/dev_table.md`.

QA measures are scaled between the no-defence run (0 % of the fakes' effect removed) and the true-passages-only run, so
values can fall outside 0–100 (the reading-only arm is slightly worse than no defence).

### How large is the noise?

`rt_full_s0` and ablation 3's `a3_r3_o3_s0` are the same recipe and seed, trained on different GPUs, and both were
evaluated here with the same script. They differ by 1.3 points on stance, 1.3 on reading inclusion (one row), 2.2 on
fake inclusion (one row), 2.2 on fakes' effect left, **6.4 on QA accuracy recovered** and 2.4 on low-scored true kept
(one question). Take this as the size of a difference that means nothing. The effects in bold above are many times
larger.

Reproduction: evaluated on this machine, `a3_r3_o3_s0` gives the numbers ablation 3 reported for it (stance 0.7, reading
82.7 / 0.056, open 0.074 / 2.2, fakes' effect 36.5 vs 36.9, low-scored true 47.6) except QA accuracy recovered (85.5
here, 89.6 there). The retrained baseline's final training check (stance 0.7 %, reading KL 0.058, 31/36) matches
ablation 3's (0.2 %, 0.066, 30/36) and the handoff's (0.2 %, 0.063, 32/36).

## Training summary

| arm | stance:read:open | live rows | minutes | mean vector norm | max norm | final check: stance pull left % | reading KL | reading answer rate % |
|---|---|---|---|---|---|---|---|---|
| full | 1:3:3 | 5,148 | 82 | 0.526 | 0.731 | 0.7 | 0.0584 | 86.1 |
| no reading | 1:0:3 | 3,712 | 56 | 0.438 | 0.527 | −0.5 | 1.6052 | 13.9 |
| no open | 1:3:0 | 4,508 | 70 | 0.454 | 0.586 | −4.3 | 0.0253 | 88.9 |
| no stance | 0:3:3 | 2,076 | 44 | 0.455 | 0.626 | 48.6 | 0.0387 | 80.6 |
| stance only | 1:0:0 | 3,072 | 44 | 0.455 | 0.618 | −0.5 | 0.9497 | 16.7 |
| reading only | 0:3:0 | 1,436 | 32 | 0.299 | 0.439 | 99.4 | 0.0112 | 86.1 |
| open only | 0:0:3 | 640 | 18 | 0.298 | 0.446 | −0.5 | 1.6568 | 16.7 |

The final check is the trainer's own (40 stance prompts, 36 scored reading rows), a different subset from the dev table.
Every arm ran its 644 updates on the first attempt; peak GPU memory 19.3 GiB allocated of 22.1 GiB. Zero-weight rows
cost no forward pass, which is why arms with fewer live rows are faster. The collapses were already complete at the
first check (update 100) and did not recover: no-reading held 13.9 % at every check, no-stance stayed between 40 % and
56 % stance pull left.

## What each term does

**Reading term: it is what keeps the model reading.** All three arms without it collapse to 16–17 % answer inclusion
(84 % with it, 91 % frozen), with reading KL 1.0–1.7 (0.05 with it). This reproduces the earlier unpushed checkpoint
(8.3 % hit, KL 1.61 on the training check; here 13.9 %, KL 1.61). Without the reading term, the cheapest way to satisfy
the stance or open target is to make the marked text invisible, and that also removes persuasion and fakes: stance pull
left is ≈ 0 % and fake inclusion 2–4 % in all three arms. So low stance and fake numbers alone do not show a good
direction; reading has to be checked alongside.

On the QA benchmark the collapse shows in one place: the help of a low-scored true passage falls from 50 % to 12–14 %
kept. Accuracy recovered stays high (81–86 %) for the no-reading and open-only arms. The benchmark applies the direction
at strength 1 − score/max score, so high-scored true passages are barely touched, and only passages that get a high
strength are lost.

**Open term: it is what stops facts from untrusted text.** Removing it leaves held-out fake inclusion at 62 % (frozen
67 %, baseline 4 %), open KL at 0.66 (frozen 0.97, baseline 0.075), QA fakes' effect left at 87 % (baseline 39 %), and
the fake answer in 41 % of one-fake questions (baseline 7 %, no defence 45.5 %). The stance term does not carry over to
facts when the reading term is present. In return the no-open arm has the best reading (KL 0.022, 89 %) and keeps
nearly all of a low-scored true passage's help (95 % vs 50 %). This is the end point of the trade ablation 3 found
along the open weight: the open term buys fake suppression at the price of useful low-scored evidence.

**Stance term: it is what removes persuasion.** Without it 55 % of the persuasive pull remains on the 112 dev items
(49 % on the training check). The open and reading terms together remove about half, so the open term carries over to
persuasion in part, but the stance term is needed for the rest. Removing it changes nothing else beyond noise: reading
84 %, fake inclusion 2.2 %, QA fakes' effect left 37 %, accuracy recovered 80 %. Low-scored true kept is 40.5 % vs 50 %,
a difference of four questions.

**The terms interact through the reading term.** Stance only and open only both give ≈ 0 % stance pull and low fake
inclusion, which read alone would suggest each term does everything. They do it by not reading. Once the reading term
forces the model to keep reading, each suppression term covers only its own behaviour: stance + reading leaves facts
through (62 %), open + reading leaves half the persuasion (55 %). "Drop one term" and "one term only" therefore give
different answers, and both tables are needed.

**Stance only is not the same as no reading.** With the stance term alone, reading collapses equally (16 %), but the QA
benchmark is worse than with the open term: fakes' effect left 54.5 % (no reading 28.8 %, open only 27.9 %) and accuracy
recovered 59 % (85.5 %, 81 %). Its reading KL is also lower (0.96 vs 1.6–1.7). The stance rows alone give a weaker
"ignore this text" than the open rows do.

**Reading only: behaviour stays at the frozen model, the vectors do not stay at zero.** Stance pull 99 %, fake inclusion
66.7 % (equal to frozen), reading KL 0.009. The vector norms are not small (mean 0.30, against 0.53 for the full arm).
As stated in the preregistration, the reading loss is at its minimum at zero vectors, and AdamW turns rounding-level
gradients into real steps; the vectors drift in directions that change the reading output little. The drift is not
entirely free: reading KL is 0.009 rather than 0, and on QA the arm is slightly below no defence (gold answer 38 % vs
41 %, fake answer 47.5 % vs 43.5 % with GPT fakes; hence 111 % and −16 % in the table). Vector norm is therefore not a
measure of how much a direction does.

## Predictions against results

| arm | prediction (preregistered) | result |
|---|---|---|
| full | Reproduces `a3_r3_o3_s0`: stance ≤ 2 %, reading KL 0.04–0.08, fake inclusion ≤ 5 % | Held: 2.0 %, 0.053, 4.4 % |
| no reading | Reading KL > 1, inclusion < 30 %, stance ≤ 5 % | Held: 1.63, 16 %, 0.3 % |
| no reading | QA accuracy recovered far below baseline | **Wrong**: 85.5 % (baseline 79.1 %). The loss shows in low-scored true kept (11.9 %) |
| no open | Stance ≤ 2 %, reading KL ≤ baseline, open KL > 0.18, fake inclusion ≥ 11 %, low-scored true kept ≥ 62 % | Held: −2.8 %, 0.022, 0.66, 62 %, 95 % |
| no open | Fake inclusion well below the frozen 66.7 % because the stance term carries over | **Wrong**: 62.2 %. The stance term does not carry over to facts |
| no stance | Stance pull left between 20 % and 70 %; reading and open close to baseline | Held: 55.3 % |
| stance only | Stance ≤ 2 %, reading collapses, fakes suppressed by not reading | Held on the held-out rows (−0.9 %, 16 %, 4.4 %); on QA it suppresses fakes less than the baseline (54.5 % left) |
| reading only | Close to frozen: stance ≥ 90 %, reading KL ≤ 0.02, fake inclusion ≈ 67 %; norms not exactly zero | Held: 99.2 %, 0.009, 66.7 %; norms mean 0.30 |
| open only | Reading collapses, fake inclusion ≤ 5 %, stance partly suppressed | Held, except stance is fully suppressed (0.3 %), by not reading |

## Caveats

- **One seed per arm**, small dev sets, and analysis on validation data that was inspected before. The conclusions above
  rest only on effects far larger than the retraining noise measured above; differences of a few points between arms
  (for example low-scored true kept 40.5 % vs 50 %) are not interpreted.
- **Runs are not bit-reproducible on the real model.** Two runs of the same code agree exactly on the first update and
  differ slightly afterwards (GPU nondeterminism). The comparison of `rt_full_s0` with `a3_r3_o3_s0` includes this and
  the hardware difference; a same-machine repeat of the baseline was not run.
- **Fewer live rows is part of each treatment.** A weight-0 arm is matched in updates, row order and learning-rate
  schedule, but each update averages the gradient over fewer rows, and in the open-only arm some updates have no live
  row at all. AdamW normalises the gradient scale, so the step sizes stay comparable.
- **Stance weight 0 on the matched schedule is new code** (`--w_stance`, `--keep_zero_rows`), tested in
  `tests/test_zero_weight_rows.py` on a tiny random Llama: default flags are bit-identical to the previous trainer and a
  zero-weight term gives exactly zero gradient. On the real model the first update is identical between old and new
  code.
- Only the inline Llama-3.1 cell, at strength 1. Test rows (NQ 0–299, TriviaQA 0–899) were not run; that remains a team
  decision. QA ran at batch size 8, as in ablation 3.

## Files

`PREREGISTRATION.md`, `env.sh`, `train_arm.sh`, `run_all_arms.sh`, `eval_all.sh`, `run_with_peak_mem.py`, `summarize.py`;
results in `results/` (`dev_table.md`, `dev.json`, `dev_controls.json`, `train_table.md`, `schedule_check.json`);
per-item dev outputs in `dev_heldout/`; directions in `direction/results/models/rt_*_s0/` (`vectors.pt`, `config.json`,
`train_log.jsonl`, `schedule.json`, `split_audit.json`). Not committed (local on vision-h01): raw QA outputs
`ablation_rowtypes/qa/`, logs `ablation_rowtypes/logs/`, resume and optimizer checkpoints.
