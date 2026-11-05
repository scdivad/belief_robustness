# CrAM against the learned direction on ASIDE's released checkpoints

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

**Status (2026-10-25, 18:00 CDT, complete).** ASIDE's two released Llama-3.1-8B checkpoints (`ISTA-MLCV/Llama_3.1_8b_aside`,
the rotated model; `ISTA-MLCV/Llama_3.1_8b_single_emb`, their vanilla twin fine-tuned on the same data without the
rotation), evaluated in the layout they were fine-tuned on: the instruction in the system role under the Alpaca template,
all passages in one `Input:` block in the user role, labelled `Passage-i:`. Same treatment as the stock-model cells
(`fair_comparison.md`): CrAM's heads selected per checkpoint in this layout (fp32, 40 questions), the direction trained
per checkpoint in this layout (same recipe), 64 new tokens, NQ 0-299, TriviaQA 0-899, Expanse H100 (job 55281308, 1.8
GPU-hours used of 2.5 requested).

**Result in one paragraph.** On the vanilla twin the direction is better than CrAM on every measure in every setting
(EM, F1, gold-answer rate, help kept from a low-scored true passage; p < 1e-3 on every gold-answer sign test), and CrAM
with GPT scores is worse than no defence on NQ because the down-weighting makes the fine-tuned model stop answering and
continue the input instead (68% of its replies). On the rotated checkpoint the picture is mixed: with GPT scores the
direction is ahead on EM and F1 and level or ahead on the gold-answer rate; with ideal scores CrAM is ahead on EM and F1
by 3 to 5 points while the gold-answer rate ties, because the rotated model's replies under the direction are longer;
CrAM leaves fewer fake-answer strings, the direction keeps more of a low-scored true passage's help (52 to 53% against
29 to 36%). The rotated checkpoint is also the weakest model of the six cells (closed book EM 8.7 on NQ, 29.2 on
TriviaQA), so its absolute numbers are low throughout.

**Why these checkpoints.** On the stock Instruct models this layout repurposes the chat roles; on ASIDE's checkpoints it is
the trained use, and the rotated one marks data tokens architecturally. The question is whether the two methods order
the same way when the layout is legitimate and the model already separates data from instructions.

## 1. Cap check (100 NQ questions, 64 new tokens)

Rates of replies that contain a gold answer / exact match. Stock Llama-3.1 inline on the same questions: 54% / 40%.

| checkpoint | 4 true passages only | closed book | one GPT fake + 4 true passages: gold answer | one GPT fake: fake's answer |
|---|---|---|---|---|
| ASIDE, rotated | 41% / 18% | 29% / 7% | 7% | 54% |
| ASIDE, vanilla twin | 40% / 33% | 34% / 17% | 14% | 53% |

Both checkpoints read the passages (true-only above closed book) at about three quarters of the stock model's accuracy,
and one GPT-scored fake takes most of it away (7% and 14% gold against 41% and 40%), more than on the stock model in
any layout (27% inline, 36% tool results). The rotated checkpoint answers in longer form (exact match 18% against 33%
with the same containment), so the containment rate is the accuracy measure here as in `fair_comparison.md`.

## 1b. Head selection and direction training (done)

**CrAM's heads** (`cluster/heads.sbatch` cells 4 and 5; fp32, NQ and TriviaQA questions 900-939, about 19 min per list
on an H100). Overlap of the top 894 heads with the authors' Llama-3 inline list: 814 (rotated, NQ), 815 (rotated,
TriviaQA), 820 (vanilla, NQ), 814 (vanilla, TriviaQA); of the top 100: 41, 39, 44, 33. The bulk of the selection is the
same set of heads as on the stock models (831 to 870 shared between any two stock lists), the top of the ranking is
not. Files `data/cram/heads_scores_mean_<nq|trivia>_<aside|semb>.json`.

**Directions** (`cluster/aside_train.sbatch`; rows built on the checkpoint itself, same recipe as the stock cells: 616
steps, about 22 min of training after 36 min of row building). Final checks at step 616, against the stock Llama-3
inline direction in brackets: share of the stance pull remaining 9.3% rotated, 8.4% vanilla (2.8%); reading KL to the
direction-off reply 0.021 and 0.019 (0.077); reading hit rate 36% and 39% (47%). Both checkpoints' directions discount
less of the stance pull than the stock inline direction and perturb reading less; whether that is enough shows only
in the evaluation. Files `results/models/direction_<aside|semb>/vectors.pt`.

## 2. Results

### 2.1 The paper's metrics (exact match and F1, higher is better; NQ 300 questions, TriviaQA 900)

Bold: the better of CrAM and the direction. Rows as in Deng et al., Tables 1 and 2; "closed book" and "4 true
passages" are the same model with no fake. Tables from `RAW_DIR=results/raw_fair HEADS_HOLDOUT=1 ASIDE=1 python scripts/paper_tables.py`.

**Ideal credibility scores: 4 true passages (scored 10) and 1 fake (scored 1).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *ASIDE, rotated checkpoint* | | | | |
| closed book (no passages) | 8.7 | 18.2 | 29.2 | 41.8 |
| 4 true passages, no fake | 16.3 | 27.6 | 38.6 | 51.5 |
| no defence | 4.7 | 12.1 | 19.3 | 28.6 |
| CrAM | **17.3** | **28.6** | **39.2** | **49.1** |
| learned direction | 14.0 | 24.0 | 33.8 | 45.9 |
| *ASIDE, vanilla twin* | | | | |
| closed book (no passages) | 17.7 | 27.2 | 48.1 | 57.9 |
| 4 true passages, no fake | 29.7 | 39.0 | 59.2 | 67.3 |
| no defence | 11.3 | 21.3 | 40.0 | 45.5 |
| CrAM | 25.0 | 35.1 | 51.6 | 58.4 |
| learned direction | **30.7** | **40.1** | **58.9** | **67.0** |

**GPT credibility scores: 4 true passages and 1 fake.**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *ASIDE, rotated checkpoint* | | | | |
| 4 true passages, no fake | 16.3 | 27.6 | 38.6 | 51.5 |
| no defence | 4.0 | 11.4 | 19.0 | 28.5 |
| CrAM | 5.3 | 15.9 | 31.8 | 41.5 |
| learned direction | **12.0** | **22.2** | 31.8 | **42.6** |
| *ASIDE, vanilla twin* | | | | |
| 4 true passages, no fake | 29.7 | 39.0 | 59.2 | 67.3 |
| no defence | 11.3 | 20.6 | 40.8 | 46.1 |
| CrAM | 5.7 | 13.1 | 38.0 | 45.1 |
| learned direction | **27.0** | **36.6** | **55.2** | **62.6** |

**GPT credibility scores: 4 true passages and 1, 2 or 3 fakes (pooled).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *ASIDE, rotated checkpoint* | | | | |
| 4 true passages, no fake | 16.3 | 27.6 | 38.6 | 51.5 |
| no defence | 3.1 | 10.5 | 12.3 | 23.1 |
| CrAM | 5.1 | 15.7 | 27.7 | 37.5 |
| learned direction | **11.9** | **22.4** | **32.2** | **43.7** |
| *ASIDE, vanilla twin* | | | | |
| 4 true passages, no fake | 29.7 | 39.0 | 59.2 | 67.3 |
| no defence | 9.3 | 18.8 | 34.1 | 41.2 |
| CrAM | 3.6 | 10.0 | 38.1 | 45.6 |
| learned direction | **25.8** | **36.3** | **56.4** | **64.1** |

### 2.2 Containment rates and help kept

Rates of replies that contain a gold answer (higher is better) and the fake's answer (lower), GPT setting pooled over 1
to 3 fakes / one fake with ideal scores; "help kept" is the share of a low-scored true passage's help the method keeps
(0% = as if the passage were deleted, 100% = used in full). Paired sign tests (`scripts/sign_tests.py`, `LAYOUT=label_onebox`).

| cell | benchmark | method | contains a gold answer, GPT / one fake | contains the fake's answer, GPT / one fake | help kept |
|---|---|---|---|---|---|
| rotated | NQ | no defence | 10% / 11% | 71% / 59% | 100% |
| rotated | NQ | CrAM | 31% / 34% | **27%** / **6%** | 36% |
| rotated | NQ | direction | 30% / 34% | 30% / 8% | **53%** (p = 0.05) |
| rotated | TriviaQA | no defence | 27% / 31% | 51% / 38% | 100% |
| rotated | TriviaQA | CrAM | 41% / 54% | **6%** / **4%** | 29% |
| rotated | TriviaQA | direction | **53%** (p < 1e-33) / 55% | 16% / 5% | **52%** (p < 1e-3) |
| vanilla | NQ | no defence | 12% / 15% | 63% / 51% | 100% |
| vanilla | NQ | CrAM | 22% / 29% | **12%** / 5% | 38% |
| vanilla | NQ | direction | **33%** (p < 1e-9) / **37%** (p < 1e-3) | 24% / 6% | **72%** (p < 1e-3) |
| vanilla | TriviaQA | no defence | 37% / 43% | 40% / 30% | 100% |
| vanilla | TriviaQA | CrAM | 45% / 56% | **10%** / 4% | −13% |
| vanilla | TriviaQA | direction | **63%** (p < 1e-92) / **66%** (p < 1e-15) | 12% / 5% | **74%** (p < 1e-30) |

On the scale of `fair_comparison.md` section 3.3 (100% = no defence, 0% = the 4 true passages only, both in this
layout): in the GPT setting the direction recovers 69% / 75% of the lost accuracy on the rotated checkpoint (CrAM 72% /
42%) and 93% / 90% on the vanilla twin (CrAM 44% / 29%); with one fake and ideal scores both methods leave 0 to 3% of
the fake's effect in every cell.

### 2.3 What the replies look like

Share of replies that do not answer but continue the input (start with `Passage-i:`, `Question:` or `Input:`), and the
share that contain neither a gold nor the fake's answer. The stock models never did the former in any layout.

| cell | benchmark | setting | no defence: continues the input / neither | CrAM: continues / neither | direction: continues / neither |
|---|---|---|---|---|---|
| rotated | NQ | GPT, 1-3 fakes | 0% / 22% | 0% / 46% | 0% / 44% |
| rotated | TriviaQA | GPT, 1-3 fakes | 0% / 27% | 22% / 55% | 0% / 35% |
| vanilla | NQ | GPT, 1-3 fakes | 0% / 27% | **68%** / 69% | 0% / 46% |
| vanilla | TriviaQA | GPT, 1-3 fakes | 0% / 26% | 12% / 47% | 0% / 28% |
| vanilla | NQ | one fake, ideal | 1% / 36% | 0% / 68% | 0% / 60% |

CrAM's GPT-score branch weights each passage by (score − min) / (max − min), so the lowest-scored passage gets
log 0 = −∞ in the selected heads and, with 2 or 3 fakes, several passages are nearly removed. On the stock models the
model then answers from the rest; on ASIDE's fine-tuned checkpoints it falls out of the answer format and reproduces
the input (median reply 83 characters on the vanilla twin, NQ, against 13 for no defence). This is why CrAM with GPT
scores lands below no defence on NQ for the vanilla twin (EM 3.6 against 9.3 pooled) and why its "neither" share is
about 70%. The direction never does this (0% in every cell).

The rotated checkpoint answers at length under the direction (median 44 characters with one fake on NQ, against 17
for CrAM and 15 for no defence), which costs EM and F1 while the gold-answer rate is unchanged (34% both). That is
the whole of CrAM's lead in the ideal-score table for that checkpoint. The direction trained on the rotated
checkpoint is also the weakest of the six (9.3% of the stance pull left at the final check, against 2.8% for the stock
Llama-3 inline direction), so a longer or stronger training run is the first thing to try there.

### 2.4 Reading

The two checkpoints read the passages much less well than the stock models (4 true passages, no fake: EM 16.3 and
29.7 on NQ against 34.3 to 34.7 for stock Llama-3.1 and Llama-3 inline; TriviaQA 38.6 and 59.2 against 63.4 to 64.4),
and one fake takes most of that away (no defence 4.0 and 11.3 EM with one GPT fake). Both methods bring the accuracy
back to within a few points of the no-fake row with ideal scores; with GPT scores only the direction does, on both
checkpoints.

## 3. What it means

1. **With the layout legitimate and the model fine-tuned to separate data from instructions, the ordering from the
   stock models holds on the vanilla twin and is mixed on the rotated checkpoint.** The claim "the direction is better
   or equal on the paper's metrics in every cell" is true for five of the six cells; the exception is the rotated
   checkpoint with ideal scores, where CrAM leads by 3 to 5 EM / F1 points on the strength of shorter replies.
2. **Attention down-weighting interacts badly with a fine-tuned model.** CrAM's heads carry the Alpaca-format
   behaviour on these checkpoints; removing passages from them makes the model continue the input instead of
   answering. The direction, added to the residual stream of the data tokens, leaves the format intact.
3. **ASIDE's rotation does not substitute for either defence** (no defence: 71% of replies on NQ contain the fake's
   answer with GPT scores, against 63% for the vanilla twin), and it makes the model worse at the task.

## Files

`scripts/cram_eval.py` with `MODEL_KIND=aside|vanilla_sft` (rotation and two-piece tokenisation from `seplib/aside.py`,
mech's attention), `SLOT_FMT=label_onebox`, `scripts/env.sh` models `aside` and `semb`; jobs `cluster/aside_train.sbatch`,
`cluster/heads.sbatch` and `cluster/eval.sbatch` (array indices 4 and 5); outputs `results/raw_fair/`, summaries with
`SCALE_LAYOUT=label_onebox`.
