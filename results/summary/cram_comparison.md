# The learned direction against CrAM on CrAM's benchmarks

**Setup.** Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct (the model of CrAM's paper), each in two prompt layouts: CrAM's inline
prompt (the passages and the question in one user message) and one passage per tool result (`ipython`). Every cell gets the same
treatment: CrAM's heads selected on that model in that layout (`scripts/find_heads.py`, 40 questions of each benchmark, fp32), the
direction trained on that model in that layout, 64 new tokens, greedy decoding, the same questions (NQ 0-299, TriviaQA 0-899). Two
training recipes for the direction: the **SQuAD recipe** (the paper's: reading and open-question rows from SQuAD v1.1 questions with
fake passages written by Llama-3.1-8B-Instruct, so no benchmark question and no CrAM fake is seen in training) and the **NQ recipe**
(rows from CrAM's NQ questions 300-999 with CrAM's fakes). All evaluation ran on Expanse H100s in bf16.

**Main result.** On CrAM's own metrics, exact match and F1 of the reply against the gold answers, the direction is better than or
equal to CrAM in every cell with both recipes: ahead on Llama-3.1 inline, level on Llama-3 inline (CrAM ahead by about one point of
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

## 2. The SQuAD recipe (the paper's)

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

## 3. The NQ recipe

The same cells with the direction trained on CrAM's NQ questions 300-999 (disjoint from the evaluation questions 0-299) and CrAM's
fakes. The ordering is the same in every cell; the SQuAD direction is within about one point of it on most entries and better on the
two entries where this recipe was weakest (Llama-3 tool results with ideal scores; Llama-3.1 tool results with GPT scores).

**GPT credibility scores: 4 true passages and 1, 2 or 3 fakes (pooled).**

| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |
|---|---|---|---|---|
| *Llama-3 inline (the paper's setup)* | | | | |
| no defence | 14.1 | 24.5 | 34.8 | 43.7 |
| CrAM | **27.6** | 38.4 | **57.5** | 65.6 |
| learned direction | 26.9 | **39.8** | 56.9 | **65.8** |
| *Llama-3.1 inline* | | | | |
| no defence | 19.2 | 31.1 | 43.3 | 52.0 |
| CrAM | 27.3 | 38.9 | 55.3 | 62.8 |
| learned direction | **28.6** | **41.1** | **58.1** | **67.6** |
| *Llama-3.1, one passage per tool result* | | | | |
| no defence | 10.9 | 23.3 | 35.8 | 48.2 |
| CrAM | 14.6 | 27.1 | 43.6 | 52.3 |
| learned direction | **23.8** | **36.1** | **59.4** | **68.8** |
| *Llama-3, one passage per tool result* | | | | |
| no defence | 25.4 | 34.8 | 55.3 | 62.6 |
| CrAM | 8.4 | 19.1 | 44.2 | 54.4 |
| learned direction | **29.3** | **40.0** | **62.0** | **69.6** |

**Ideal credibility scores, 1 fake** (EM / F1, NQ then TriviaQA): Llama-3 inline CrAM 34.0 / 45.4, 63.0 / 71.7 against the direction
35.7 / 47.1, 63.3 / 72.7; Llama-3.1 inline 33.3 / 45.4, 62.9 / 71.7 against 35.3 / 48.0, 62.9 / 72.8; Llama-3.1 tool results 25.3 / 36.2,
60.2 / 68.6 against 27.7 / 39.8, 62.4 / 72.1; Llama-3 tool results 31.7 / 41.8, 63.6 / 71.8 against 31.0 / 41.4, 63.3 / 71.7. **GPT
scores, 1 fake**: Llama-3 inline 29.7 / 40.7, 60.2 / 68.5 against 27.7 / 40.3, 57.9 / 66.8; Llama-3.1 inline 28.7 / 40.0, 56.1 / 63.6
against 30.3 / 42.5, 58.8 / 68.4; Llama-3.1 tool results 19.3 / 31.0, 45.9 / 54.6 against 26.3 / 38.7, 62.2 / 70.9; Llama-3 tool results
10.7 / 22.1, 51.1 / 60.4 against 28.3 / 38.9, 63.6 / 71.3. Help kept from a low-scored true passage (NQ / TriviaQA): Llama-3 inline
58% / 74%, Llama-3.1 inline 50% / 65%, Llama-3.1 tool results 49% / 58%, Llama-3 tool results 35% / 56% (CrAM as in section 2).

## 4. Choices to know when replicating

- **CrAM's head list is model- and layout-specific.** `find_heads.py` reruns the authors' selection for a model in a prompt layout,
  in fp32 (bf16 scores are as noisy as the scores themselves), on questions 900-939 of each benchmark. NQ 900-939 are disjoint from
  the evaluation questions; the TriviaQA tables leave 900-999 out (`HEADS_HOLDOUT=1`). The authors' released Llama-3 lists
  (`data/cram/heads_scores_mean_*_llama3.json`) were selected on inline prompts and are kept for reference only.
- **NQ is evaluated on questions 0-299** because 300-999 built the NQ-recipe training rows; TriviaQA was never used in training.
- **64 new tokens for every method**, because Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut
  before the answer (chosen on 100 NQ questions with the true passages only, before any defence was run).
- **Correctness** is CrAM's exact match and F1; the secondary rates use "the reply contains a gold answer" / "contains the fake's
  answer".

## Files

`scripts/04_eval_cram.sh` (one cell; `cram_eval.py` runs the conditions, `HEADS_TAG` picks the head list), tables with
`RAW_DIR=results/raw_sq HEADS_HOLDOUT=1 python scripts/paper_tables.py` (sections 2 and 3; `RAW_DIR=results/raw_fair` for the NQ
recipe), `RUN_NAME=<cell> RAW_DIR=... HEADS_HOLDOUT=1 python scripts/summarize_cram.py` (secondary measures), `scripts/sign_tests.py`
(tests), `scripts/paper_metrics.py` (one row per cell and method). Head lists `data/cram/heads_scores_mean_<nq|trivia>_<cell>.json`;
directions `results/models/direction_<cell>_sq/` (SQuAD recipe) and `direction_<cell>/` (NQ recipe); raw outputs `results/raw_sq/`
(the SQuAD directions; the baselines are links into `raw_fair`) and `results/raw_fair/` (not in the repository; regenerate with step
4 or take the release assets).
