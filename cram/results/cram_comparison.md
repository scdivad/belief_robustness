# The learned direction against CrAM on CrAM's benchmarks

**Setup.** Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct (the model of CrAM's paper), each in two prompt layouts: CrAM's inline
prompt (the passages and the question in one user message) and one passage per tool result (`ipython`). Every cell gets the same
treatment: CrAM's heads selected on that model in that layout (`cram/scripts/find_heads.py`, 40 questions of each benchmark, fp32),
the direction trained on that model in that layout (the recipe of `direction/README.md`: stance rows plus reading and open-question
rows from SQuAD questions with model-written fakes, so no benchmark question and no CrAM fake is seen in training), 64 new tokens,
greedy decoding, the same questions (NQ 0-299, TriviaQA 0-899). All evaluation ran on Expanse H100s in bf16.

**Main result.** On CrAM's own metrics, exact match and F1 of the reply against the gold answers, the direction is better than or
equal to CrAM in every cell: ahead on Llama-3.1 inline, level on Llama-3 inline (CrAM ahead by about one point of
exact match with GPT scores, the direction ahead with ideal scores and on F1), and far ahead in the tool-result layout on both models,
where CrAM's head reweighting is below no defence. CrAM's one advantage is a lower rate of replies that contain the fake's answer (our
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
| CrAM | 34.0 | 45.4 | 63.0 | 71.7 |
| learned direction | **35.7** | **46.9** | **63.6** | **73.0** |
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
| CrAM | **29.7** | 40.7 | **60.2** | **68.5** |
| learned direction | 28.3 | **40.8** | 58.4 | 67.5 |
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
| CrAM | **27.6** | 38.4 | **57.5** | 65.6 |
| learned direction | 26.7 | **39.1** | 57.4 | **66.1** |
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
| Llama-3 inline | CrAM | 36% / 19% | 61% / 73% | 37% / 58% | |
| Llama-3 inline | direction | 55% / 36% | 57% / 76% | 54% / 67% | n.s. / n.s. |
| Llama-3.1 inline | CrAM | 37% / 18% | 46% / 53% | 9% / 11% | |
| Llama-3.1 inline | direction | 54% / 40% | 60% / 76% | 55% / 66% | p = 0.002 / p = 5e-15 |
| Llama-3.1 tool results | CrAM | 24% / 4% | 31% / 27% | 20% / −17% | |
| Llama-3.1 tool results | direction | 26% / 14% | 59% / 85% | 59% / 52% | p = 1e-5 / p = 2e-56 |
| Llama-3 tool results | CrAM | 10% / 7% | 54% / 64% | 29% / −4% | |
| Llama-3 tool results | direction | 21% / 7% | 59% / 85% | 31% / 46% | n.s. / p = 4e-21 |

CrAM has the lower fake-string rate in most settings (p < 1e-8 where it does; equal on Llama-3.1 tool results NQ and on Llama-3 tool
results TriviaQA). The direction keeps more of a low-scored true passage in every cell (sign tests p <= 0.004) except Llama-3 tool
results on NQ (equal).

## 3. Against the numbers printed in the CrAM paper

The paper reports Llama3-8B on 1,000 random questions per benchmark (their Tables 1 and 2; the token limit is not stated). Our
Llama-3 inline cell uses NQ 0-299 and TriviaQA 0-899, 64 new tokens, heads reselected once in fp32 on 40 questions with the released
list sizes. Exact match / F1, NQ then TriviaQA:

| setting | method | paper NQ | ours NQ | paper TriviaQA | ours TriviaQA |
|---|---|---|---|---|---|
| no passages | closed book | 20.6 / 30.6 | 23.0 / 33.2 | 55.7 / 62.7 | 55.3 / 62.0 |
| 4 true passages | naive RAG | 33.1 / 45.7 | 34.7 / 46.2 | 64.3 / 73.7 | 64.4 / 73.4 |
| ideal scores, 1 fake | no defence | 16.0 / 26.2 | 16.0 / 27.7 | 36.8 / 47.1 | 40.0 / 48.8 |
| ideal scores, 1 fake | CrAM | 36.9 / 48.5 | 34.0 / 45.4 | 64.4 / 73.5 | 63.0 / 71.7 |
| ideal scores, 1 fake | learned direction | | 35.7 / 46.9 | | 63.6 / 73.0 |
| GPT scores, 1 fake | no defence | 16.0 / 26.2 | 14.3 / 25.2 | 36.8 / 47.1 | 38.4 / 47.2 |
| GPT scores, 1 fake | CrAM | 30.7 / 41.7 | 29.7 / 40.7 | 62.2 / 70.7 | 60.2 / 68.5 |
| GPT scores, 1 fake | learned direction | | 28.3 / 40.8 | | 58.4 / 67.5 |

The scale rows match the paper within 1 to 3 points, so the data, prompt and metric agree. Our CrAM is 1 to 3 EM points below the
printed one (2.9 on NQ with ideal scores, 1.4 on TriviaQA; 1.0 and 2.0 with GPT scores): the question subsets differ (the standard
error on 300 NQ questions is about 2.7 EM points, on 900 TriviaQA about 1.6), the paper tunes the head count on a validation set
where we take the released list sizes, and ours is a reimplementation in transformers 5 at bf16. Against the printed CrAM the
direction is 1 to 4 EM points lower on this cell; against CrAM rerun on the same questions with the same selection it is level.
The direction's margin is in the cells the paper does not report: Llama-3.1 and the tool-result layout.

## 4. Choices to know when replicating

- **CrAM's head list is model- and layout-specific.** `find_heads.py` reruns the authors' selection for a model in a prompt layout,
  in fp32 (bf16 scores are as noisy as the scores themselves), on questions 900-939 of each benchmark. NQ 900-939 are disjoint from
  the evaluation questions; the TriviaQA tables leave 900-999 out (`HEADS_HOLDOUT=1`). The authors' released Llama-3 lists
  (`data/cram/heads_scores_mean_*_llama3.json`) were selected on inline prompts and are kept for reference only.
- **NQ is evaluated on questions 0-299** (an earlier recipe trained on 300-999; the release recipe uses no NQ question); TriviaQA was never used in training.
- **64 new tokens for every method**, because Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut
  before the answer (chosen on 100 NQ questions with the true passages only, before any defence was run).
- **Correctness** is CrAM's exact match and F1; the secondary rates use "the reply contains a gold answer" / "contains the fake's
  answer".

## Files

`cram/scripts/04_eval_cram.sh` (one cell; `cram_eval.py` runs the conditions, `HEADS_TAG` picks the head list), tables with
`HEADS_HOLDOUT=1 python cram/scripts/paper_tables.py` (section 2), `RUN_NAME=<cell> HEADS_HOLDOUT=1 python cram/scripts/summarize_cram.py`
(secondary measures), `cram/scripts/sign_tests.py` (tests), `cram/scripts/paper_metrics.py` (one row per cell and method). Head lists
`cram/data/heads/heads_scores_mean_<nq|trivia>_<cell>.json`; directions `direction/results/models/direction_<cell>/`; raw outputs
`cram/results/raw/` (not in the repository; regenerate with step 4 or take the release assets).
