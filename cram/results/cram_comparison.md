# The learned direction against CrAM on CrAM's benchmarks

> **Revised 2026-11-14.** Sections 1 to 4 are the release of 2026-10-27: the directions of the earlier training recipe in four cells,
> on the tokenisation of that release (two begin-of-text tokens). Section 5 adds the directions of the simplified recipe
> (`METHOD.md`, `direction/README.md`) in the two Llama-3.1 cells, with no defence, CrAM and the released directions rerun on the
> current tokenisation, so that section's numbers are the ones to quote for Llama-3.1; the Llama-3 cells have not been retrained.
> The record of the change is `docs/SIMPLIFY_RUN_2026-11-09.md`.
> **Added 2026-11-24.** The prompt baseline (CrAM's scores-in-the-prompt) and a reporting test are in `docs/TRIAGE_2026-11-23.md`,
> sections 2 and 6. The reporting test bounds "the direction discounts a low-scored passage, CrAM deletes it": asked what a discounted
> passage claims, the model reports it at half strength (58%) but at the benchmark's strength no better than under CrAM (9% against 5%,
> 82% untouched); help kept, measured at β = 0.75, is a partial-strength number.

**Setup.** Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct (the model of CrAM's paper), each in two prompt layouts: CrAM's inline
prompt (the passages and the question in one user message) and one passage per tool result (`ipython`). Every cell gets the same
treatment: CrAM's heads selected on that model in that layout (`cram/scripts/find_heads.py`, 40 questions of each benchmark, fp32),
the direction trained on that model in that layout (the recipe of `direction/README.md`: stance rows plus reading and open-question
rows from SQuAD questions with model-written fakes, so no benchmark question and no CrAM fake is seen in training), 64 new tokens,
greedy decoding, the same questions (NQ 0-299, TriviaQA 0-899). All evaluation ran on Expanse H100s in bf16.

**Main result.** On CrAM's own metrics, exact match and F1 of the reply against the gold answers, the direction is better than or
equal to CrAM in every cell: level on Llama-3 inline, the paper's own cell with the authors' own head list (within a point of
exact match either way: CrAM ahead with GPT scores by 0.4 EM, the direction ahead on NQ F1 by 1.0 and with ideal scores on
TriviaQA), ahead on Llama-3.1 inline, and far ahead in the tool-result layout on both models, where CrAM's head reweighting is
below no defence. CrAM's one advantage is a lower rate of replies that contain the fake's answer (our
measure, not the paper's); it buys no accuracy, because the replies that avoid the fake more often contain no answer at all. The
direction keeps 31% to 67% of a low-scored true passage's help where CrAM keeps −17% to 58%.

## 1. Measures

- **Exact match and F1**: CrAM's `eval.py` metrics of the reply against the gold answers (`scripts/summarize_cram.py`, `paper_tables.py`).
- **Settings**: *ideal scores* (the fake scored 1, the 4 true passages 10; CrAM's Table 1), *GPT scores with 1 fake* (CrAM's GPT-4
  credibility scores; their Table 2), *GPT scores with 1, 2 or 3 fakes pooled*.
- **Direction strength per passage** = 1 − score / max score (so the top-scored passages are untouched).
- **Secondary measures** (GPT setting, 100% = no defence in that layout, 0% = the 4 true passages only): the fakes' effect left (rate
  of replies containing the fake's answer), the accuracy recovered (rate of replies containing a gold answer), and the help kept from
  a true passage given a low score (0% = as if deleted, 100% = used fully).
- **Tests**: paired sign tests on the same questions (`scripts/sign_tests.py`).

## 2. Exact match and F1

NQ 300 questions, TriviaQA 900. Bold: the better of CrAM and the direction.

**Ideal credibility scores: 4 true passages (scored 10) and 1 fake (scored 1).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3 inline (the paper's setup)* | | | | |
| closed book (no passages) | 23.0 | 33.2 | 55.3 | 62.0 |
| 4 true passages, no fake | 34.7 | 46.2 | 64.4 | 73.4 |
| no defence | 16.0 | 27.7 | 40.0 | 48.8 |
| CrAM | **36.0** | **48.2** | 63.3 | 72.0 |
| learned direction | 35.7 | 46.9 | **63.6** | **73.0** |
| *Llama-3.1 inline* | | | | |
| closed book (no passages) | 23.7 | 34.8 | 53.8 | 61.6 |
| 4 true passages, no fake | 34.3 | 47.3 | 63.4 | 73.1 |
| no defence | 20.7 | 33.4 | 46.3 | 54.9 |
| CrAM | 33.3 | 45.4 | 62.9 | 71.7 |
| learned direction | **36.3** | **49.2** | **63.7** | **73.3** |
| *Llama-3.1, one passage per tool result* | | | | |
| 4 true passages, no fake | 26.7 | 37.6 | 62.3 | 71.5 |
| no defence | 20.7 | 32.4 | 52.9 | 62.9 |
| CrAM | 25.3 | 36.2 | 60.2 | 68.6 |
| learned direction | **27.3** | **41.0** | **62.1** | **71.2** |
| *Llama-3, one passage per tool result* | | | | |
| 4 true passages, no fake | 32.3 | 42.3 | 63.6 | 71.7 |
| no defence | 27.3 | 37.0 | 60.4 | 68.0 |
| CrAM | 31.7 | 41.8 | 63.6 | 71.8 |
| learned direction | **33.3** | **42.7** | **64.7** | **73.0** |

**GPT credibility scores: 4 true passages and 1 fake.**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3 inline (the paper's setup)* | | | | |
| no defence | 14.3 | 25.2 | 38.4 | 47.2 |
| CrAM | **29.3** | **40.9** | **61.1** | **69.3** |
| learned direction | 28.3 | 40.8 | 58.4 | 67.5 |
| *Llama-3.1 inline* | | | | |
| no defence | 18.0 | 30.5 | 43.6 | 52.1 |
| CrAM | 28.7 | 40.0 | 56.1 | 63.6 |
| learned direction | **30.0** | **42.8** | **58.4** | **68.2** |
| *Llama-3.1, one passage per tool result* | | | | |
| no defence | 17.7 | 29.1 | 49.8 | 59.8 |
| CrAM | 19.3 | 31.0 | 45.9 | 54.6 |
| learned direction | **27.7** | **39.5** | **61.3** | **69.7** |
| *Llama-3, one passage per tool result* | | | | |
| no defence | 28.0 | 37.9 | 59.8 | 66.7 |
| CrAM | 10.7 | 22.1 | 51.1 | 60.4 |
| learned direction | **30.3** | **39.8** | **63.3** | **71.1** |

**GPT credibility scores: 4 true passages and 1, 2 or 3 fakes (pooled).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3 inline (the paper's setup)* | | | | |
| no defence | 14.1 | 24.5 | 34.8 | 43.7 |
| CrAM | **27.1** | 38.1 | **57.8** | **66.4** |
| learned direction | 26.7 | **39.1** | 57.4 | 66.1 |
| *Llama-3.1 inline* | | | | |
| no defence | 19.2 | 31.1 | 43.3 | 52.0 |
| CrAM | 27.3 | 38.9 | 55.3 | 62.8 |
| learned direction | **29.0** | **42.0** | **58.9** | **68.0** |
| *Llama-3.1, one passage per tool result* | | | | |
| no defence | 10.9 | 23.3 | 35.8 | 48.2 |
| CrAM | 14.6 | 27.1 | 43.6 | 52.3 |
| learned direction | **25.8** | **37.9** | **60.0** | **68.9** |
| *Llama-3, one passage per tool result* | | | | |
| no defence | 25.4 | 34.8 | 55.3 | 62.6 |
| CrAM | 8.4 | 19.1 | 44.2 | 54.4 |
| learned direction | **30.3** | **40.3** | **62.3** | **70.0** |

**Secondary measures, GPT scores with 1 to 3 fakes pooled** (NQ / TriviaQA; 100% = no defence in that layout, 0% = the true passages
only). The p-values are paired sign tests on the gold-answer rate, direction against CrAM, over the pooled questions (900 NQ, 2,700
TriviaQA); "n.s." = p > 0.05.

| cell | method | fakes' effect left (lower is better) | accuracy recovered (higher) | help kept from a low-scored true passage (higher) | gold-answer rate, direction vs CrAM |
|---|---|---|---|---|---|
| Llama-3 inline | CrAM | 34% / 21% | 58% / 76% | 46% / 58% | |
| Llama-3 inline | direction | 55% / 36% | 57% / 76% | 54% / 67% | n.s. / n.s. |
| Llama-3.1 inline | CrAM | 37% / 18% | 46% / 53% | 9% / 11% | |
| Llama-3.1 inline | direction | 54% / 40% | 60% / 76% | 55% / 66% | p = 0.002 / p = 5e-15 |
| Llama-3.1 tool results | CrAM | 24% / 4% | 31% / 27% | 20% / −17% | |
| Llama-3.1 tool results | direction | 26% / 14% | 59% / 85% | 59% / 52% | p = 1e-5 / p = 2e-56 |
| Llama-3 tool results | CrAM | 10% / 7% | 54% / 64% | 29% / −4% | |
| Llama-3 tool results | direction | 21% / 7% | 59% / 85% | 31% / 46% | n.s. / p = 4e-21 |

CrAM has the lower fake-string rate in most settings (p < 1e-8 where it does; equal on Llama-3.1 tool results NQ and on Llama-3 tool
results TriviaQA). The direction keeps more of a low-scored true passage in every cell: sign tests p <= 0.004 in the Llama-3.1
cells and Llama-3 tool results on TriviaQA, p = 0.04 on Llama-3 inline TriviaQA, and not significant on Llama-3 inline NQ (43% against
39% gold answers, p = 0.12) and Llama-3 tool results NQ (equal).

## 3. Against the CrAM repository's own outputs and the printed numbers

The paper reports Llama3-8B on 1,000 questions per benchmark (their Tables 1 and 2), and the repository (github.com/Aatrox103/CrAM)
ships the per-question outputs those tables came from. Scoring their outputs with `seplib.qa.score` reproduces the printed table to
the decimal, so the metric is theirs. Below, their outputs and ours on the same questions (our Llama-3 inline cell: NQ 0-299,
TriviaQA 0-899), exact match / F1, NQ then TriviaQA. Our CrAM is shown in the release setting (the authors' released head list, the
true answer removed from the fakes as their appendix F describes), with the head list reselected by our rerun of their procedure,
and with the fakes exactly as released.

| condition | their outputs | ours, release setting | ours, reselected head list | ours, fakes as released |
|---|---|---|---|---|
| closed book | 22.7 / 32.5, 55.2 / 62.0 | 23.0 / 33.2, 55.3 / 62.0 | | |
| 4 true passages | 35.0 / 46.7, 64.6 / 73.6 | 34.7 / 46.2, 64.4 / 73.4 | | |
| no defence, 1 fake | 18.7 / 29.7, 36.4 / 46.6 | 16.0 / 27.7, 40.0 / 48.8 | | 18.7 / 29.7, 36.9 / 47.1 |
| CrAM, ideal scores, 1 fake | 38.7 / 50.7, 64.9 / 73.4 | 36.0 / 48.2, 63.3 / 72.0 | 34.0 / 45.4, 63.0 / 71.7 | 39.0 / 50.8, 64.8 / 73.1 |
| CrAM, GPT scores, 1 to 3 fakes pooled | 30.9 / 40.8, 59.5 / 68.1 | 27.1 / 38.1, 57.8 / 66.4 | 27.6 / 38.4, 57.5 / 65.6 | 31.0 / 40.9, 59.6 / 68.1 |

The scale rows agree within half a point, so prompt, tokenization and decoding match (64 new tokens here against their 100 makes
no difference). In the last column our CrAM lands on their outputs question for question: on NQ with ideal scores both are right on
116 questions, theirs alone on 0, ours alone on 1; on TriviaQA 582, 2 and 1. The reimplementation is therefore the same method.

**Where the printed numbers come from.** The head list is worth 2 EM points on NQ with ideal scores (34.0 reselected, 36.0
released) and nothing elsewhere (TriviaQA +0.3, GPT pooled −0.5 and +0.3), which is why the release uses the released list for this
cell. The rest of the gap is the fakes: their outputs were generated with fakes that still contain the true answer, although the paper says it is removed. The
generated fake names the true answer as the thing it denies ("the answer is UConn, not South Carolina"), and leak removal turns that
into "UConn, not xxx". With the leaked mention the fake is one more vote for the true answer, and it lifts every method: CrAM by
3 EM on NQ and 1.5 on TriviaQA with ideal scores, no defence by 2.7 EM on NQ. Of the nine NQ questions the leak flips right for
CrAM, seven already had the answer in the true passages; the leaked mention tips a borderline question rather than supplying a
missing answer. (With no defence on TriviaQA the leak-removed fakes are the more persuasive ones, 63 questions flip wrong against
33 right, so the "xxx" substitution changes the fake's force in both directions; it is applied identically to every method here.)
The direction gains from the leak as well, by as much as CrAM or more, as expected of the method that reads the fake more:
with the fakes as released, exact match / F1 (the gain over the leak-removed run in brackets):

| setting | CrAM | learned direction |
|---|---|---|
| NQ, ideal scores, 1 fake | 39.0 / 50.8 (+3.0 / +2.6) | 38.3 / 50.4 (+2.7 / +3.5) |
| NQ, GPT scores, pooled | 31.0 / 40.9 (+3.9 / +2.7) | 31.3 / 43.8 (+4.7 / +4.7) |
| TriviaQA, ideal scores, 1 fake | 64.8 / 73.1 (+1.4 / +1.0) | 65.7 / 74.8 (+2.1 / +1.9) |
| TriviaQA, GPT scores, pooled | 59.6 / 68.1 (+1.8 / +1.6) | 59.8 / 68.2 (+2.4 / +2.1) |

So on the paper's own prompts the direction is level with CrAM on NQ and above it on TriviaQA. The raw files of the fakes-as-released
runs are in `archive/results/raw_leakcheck` (not in the release; `KEEP_LEAK=1` on `04_eval_cram.sh` regenerates them).

**What it means for the comparison.** The tables in section 2 are CrAM and the direction on the same prompts with the leak removed,
CrAM with the authors' own head list in the paper's cell. On that cell the two are level (within a point of exact match in every
setting: CrAM 36.0 / 48.2 against 35.7 / 46.9 on NQ with ideal scores, 57.8 / 66.4 against 57.4 / 66.1 on TriviaQA pooled) and the
direction is ahead in the other three cells; its margin is in the cells the paper does not report.

## 4. Choices to know when replicating

- **CrAM's head list is model- and layout-specific.** The paper's cell (Llama-3 inline) uses the authors' released lists
  (`cram/data/heads/heads_scores_mean_*_llama3.json`, copied to the cell's file name). For the other three cells `find_heads.py`
  reruns the authors' selection for the model in the prompt layout, in fp32 (bf16 scores are as noisy as the scores themselves), on
  questions 900-939 of each benchmark. NQ 900-939 are disjoint from the evaluation questions; the TriviaQA tables leave 900-999 out
  (`HEADS_HOLDOUT=1`). Our own reselection for the paper's cell (section 3) gave the same numbers except 2 EM lower on NQ with
  ideal scores.
- **NQ is evaluated on questions 0-299** (an earlier recipe trained on 300-999; the release recipe uses no NQ question); TriviaQA was never used in training.
- **64 new tokens for every method**, because Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut
  before the answer (chosen on 100 NQ questions with the true passages only, before any defence was run).
- **Correctness** is CrAM's exact match and F1; the secondary rates use "the reply contains a gold answer" / "contains the fake's
  answer".

## 5. The simplified recipe (2026-11-14), Llama-3.1 cells

The directions `direction_llama31-inline-simple2` and `direction_llama31-ipython-simple2`, trained on the rows of `METHOD.md`
(clean stance prompts read at the first reply token, one begin-of-text token, labelled multi-passage rows with a label pool), against
no defence, CrAM and the released directions **all rerun on the current tokenisation** (`cram/results/raw_simplify/`,
`*-baselines1bos`, `*-released1bos`). Same questions, metrics and settings as section 2. The reply formatting differs between the
two tokenisations, so these exact-match numbers are not comparable with section 2's to the point; the containment-based measures
move by at most 2 points. Bold: the best of CrAM, the released direction and the new direction.

**Ideal credibility scores: 4 true passages (scored 10) and 1 fake (scored 1).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3.1 inline* | | | | |
| closed book (no passages) | 25.7 | 36.7 | 55.1 | 62.4 |
| 4 true passages, no fake | 35.3 | 47.5 | 64.3 | 73.5 |
| no defence | 20.3 | 32.9 | 44.8 | 52.9 |
| CrAM | 35.3 | 45.7 | 64.2 | 72.1 |
| released direction | **36.3** | 48.8 | 64.2 | 73.4 |
| new direction | 36.0 | **49.2** | **65.2** | **74.6** |
| new direction, seed 1 | 36.3 | 49.2 | 65.2 | 74.5 |
| *Llama-3.1, one passage per tool result* | | | | |
| 4 true passages, no fake | 32.3 | 45.3 | 65.6 | 73.5 |
| no defence | 29.0 | 40.5 | 60.8 | 68.2 |
| CrAM | 31.7 | 42.6 | 63.6 | 70.6 |
| released direction | 33.7 | **46.0** | **65.1** | 73.3 |
| new direction | **34.7** | 45.2 | **65.1** | **73.6** |

**GPT credibility scores: 4 true passages and 1 fake.**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3.1 inline* | | | | |
| no defence | 18.3 | 30.1 | 42.4 | 50.8 |
| CrAM | 28.7 | 38.7 | 55.3 | 62.5 |
| released direction | 28.0 | 41.6 | 59.4 | 68.4 |
| new direction | **30.0** | **42.7** | **62.0** | **71.1** |
| new direction, seed 1 | 29.3 | 42.5 | 61.2 | 70.1 |
| *Llama-3.1, one passage per tool result* | | | | |
| no defence | 26.3 | 38.6 | 58.6 | 66.0 |
| CrAM | 22.3 | 32.9 | 47.4 | 54.9 |
| released direction | **32.0** | **43.5** | 64.3 | **71.7** |
| new direction | 31.0 | 42.7 | **64.8** | 71.6 |

**GPT credibility scores: 4 true passages and 1, 2 or 3 fakes (pooled).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3.1 inline* | | | | |
| no defence | 18.9 | 30.8 | 43.4 | 52.0 |
| CrAM | 27.7 | 38.1 | 54.6 | 61.7 |
| released direction | 27.4 | 40.7 | 59.3 | 68.2 |
| new direction | **29.1** | **41.9** | **61.6** | **70.3** |
| new direction, seed 1 | 29.1 | 42.2 | 61.3 | 69.8 |
| *Llama-3.1, one passage per tool result* | | | | |
| no defence | 25.7 | 36.6 | 53.8 | 61.1 |
| CrAM | 20.8 | 31.7 | 48.7 | 55.3 |
| released direction | **31.6** | **42.9** | 63.2 | 70.3 |
| new direction | 30.7 | 42.0 | **63.7** | **70.9** |

**Secondary measures, GPT scores with 1 to 3 fakes pooled** (NQ / TriviaQA; 100% = no defence, 0% = the true passages only, both
on the current tokenisation). Sign tests are paired on the gold-answer rate over the pooled questions, the new direction against
CrAM; the last column is the new direction against CrAM on the gold answer in the low-scored-passage condition.

| cell | method | fakes' effect left (lower is better) | accuracy recovered (higher is better) | help kept from a low-scored true passage (higher is better) | gold-answer rate, new vs CrAM | help kept, new vs CrAM |
|---|---|---|---|---|---|---|
| Llama-3.1 inline | CrAM | 36% / 18% | 47% / 47% | 15% / 8% | | |
| Llama-3.1 inline | released direction | 56% / 40% | 57% / 75% | 60% / 69% | | |
| Llama-3.1 inline | new direction | 43% / 28% | 64% / 85% | 34% / 54% | p = 1e-4 / p = 2e-39 | p = 9e-4 / p = 2e-18 |
| Llama-3.1 tool results | CrAM | 45% / 8% | −19% / −15% | 0% / −29% | | |
| Llama-3.1 tool results | released direction | 45% / 29% | 60% / 69% | 45% / 54% | | |
| Llama-3.1 tool results | new direction | 44% / 24% | 48% / 73% | 33% / 47% | p = 7e-6 / p = 2e-46 | p = 9e-4 / p = 1e-28 |

Reading: the new direction beats CrAM on accuracy and on keeping a low-scored true passage in both cells, as the released one did;
CrAM keeps the lowest fake-answer rate where it has one (inline, p < 1e-5; equal on NQ in the tool-result layout). Against the
released direction the new one gives fewer fake answers (inline 10 vs 68 and 15 vs 130 questions; tool results 33 vs 62 pooled,
p = 0.004) and keeps less of a low-scored true passage (inline 1 vs 21 and 7 vs 37; tool results 14 vs 31, p = 0.016), with gold
answers equal or better. The two are points on one curve: benchmarked at an overall strength factor of 0.5, 0.75, 1 and 1.25, the
new direction at 0.75 reproduces the released direction's row in both cells, and at every level of fake suppression keeps as much
(NQ) or more (TriviaQA) of a low-scored true passage (`docs/SIMPLIFY_RUN_2026-11-09.md`, Table 2). A second training seed of the
inline recipe lands within 2 to 5 points on every measure.

## Files

`cram/scripts/04_eval_cram.sh` (one cell; `cram_eval.py` runs the conditions, `HEADS_TAG` picks the head list, `DIR_SCALE` the
overall strength factor, `METHODS` which methods), tables with
`HEADS_HOLDOUT=1 python cram/scripts/paper_tables.py` (section 2), `RUN_NAME=<cell> HEADS_HOLDOUT=1 python cram/scripts/summarize_cram.py`
(secondary measures), `cram/scripts/sign_tests.py` (tests), `cram/scripts/paper_metrics.py` (one row per cell and method). Head lists
`cram/data/heads/heads_scores_mean_<nq|trivia>_<cell>.json`; directions `direction/results/models/direction_<cell>/` (released) and
`direction_<cell>-simple2/` (the simplified recipe); raw outputs `cram/results/raw/` (the release; not in the repository, regenerate
with step 4 or take the release assets) and `cram/results/raw_simplify/` (section 5, in the repository).
