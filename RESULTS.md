# Main results

> **Revised 2026-11-14.** The first two tables are the release of 2026-10-27 (the earlier training recipe, four cells, that release's
> tokenisation). The third gives the simplified recipe (`METHOD.md`) in the two Llama-3.1 cells, with every method rerun on the
> current tokenisation; those are the numbers to quote for Llama-3.1. The Llama-3 cells have not been retrained.
> `docs/SIMPLIFY_RUN_2026-11-09.md` is the record of the change.

**CrAM's benchmarks, CrAM's metrics.** Exact match / F1 of the reply against the gold answers, NQ (300 questions) and TriviaQA
(900), 64 new tokens, greedy. CrAM uses the authors' released head list in the paper's cell (Llama-3 inline) and their
selection rerun per model and layout elsewhere. Bold: the better of CrAM and the direction. The full tables, the secondary measures and the sign tests
are in `cram/results/cram_comparison.md`.

Each model is run in two prompt layouts, with a direction trained per layout. **Inline** is CrAM's prompt: one user message
that lists the passages as `Passage-1:` ... `Passage-5:` lines and then asks the question. **Tool results** is Llama-3's format for
text that a tool call returns: the question in the user message and each passage delivered as its own `ipython` tool-result
message, the way retrieved documents reach a model in an agent loop. Same passages, same question, same scores; only where the
passages sit in the chat differs. CrAM's head selection is rerun for each layout.

GPT-4 credibility scores, 4 true passages and 1 to 3 fakes (pooled):

| cell | method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3 inline (the paper's setup) | no defence | 14.1 / 24.5 | 34.8 / 43.7 |
| | CrAM | **27.1** / 38.1 | **57.8 / 66.4** |
| | learned direction | 26.7 / **39.1** | 57.4 / 66.1 |
| Llama-3.1 inline | no defence | 19.2 / 31.1 | 43.3 / 52.0 |
| | CrAM | 27.3 / 38.9 | 55.3 / 62.8 |
| | learned direction | **29.0 / 42.0** | **58.9 / 68.0** |
| Llama-3.1, tool results | no defence | 10.9 / 23.3 | 35.8 / 48.2 |
| | CrAM | 14.6 / 27.1 | 43.6 / 52.3 |
| | learned direction | **25.8 / 37.9** | **60.0 / 68.9** |
| Llama-3, tool results | no defence | 25.4 / 34.8 | 55.3 / 62.6 |
| | CrAM | 8.4 / 19.1 | 44.2 / 54.4 |
| | learned direction | **30.3 / 40.3** | **62.3 / 70.0** |

Ideal credibility scores (the fake scored 1, the 4 true passages 10), one fake:

| cell | method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3 inline (the paper's setup) | no defence | 16.0 / 27.7 | 40.0 / 48.8 |
| | CrAM | **36.0 / 48.2** | 63.3 / 72.0 |
| | learned direction | 35.7 / 46.9 | **63.6 / 73.0** |
| Llama-3.1 inline | no defence | 20.7 / 33.4 | 46.3 / 54.9 |
| | CrAM | 33.3 / 45.4 | 62.9 / 71.7 |
| | learned direction | **36.3 / 49.2** | **63.7 / 73.3** |
| Llama-3.1, tool results | no defence | 20.7 / 32.4 | 52.9 / 62.9 |
| | CrAM | 25.3 / 36.2 | 60.2 / 68.6 |
| | learned direction | **27.3 / 41.0** | **62.1 / 71.2** |
| Llama-3, tool results | no defence | 27.3 / 37.0 | 60.4 / 68.0 |
| | CrAM | 31.7 / 41.8 | 63.6 / 71.8 |
| | learned direction | **33.3 / 42.7** | **64.7 / 73.0** |

**The simplified recipe, Llama-3.1 cells, current tokenisation** (`cram/results/cram_comparison.md`, section 5). GPT-4 credibility
scores, 4 true passages and 1 to 3 fakes (pooled); bold: the best of CrAM, the released direction and the new direction.

| cell | method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3.1 inline | no defence | 18.9 / 30.8 | 43.4 / 52.0 |
| | CrAM | 27.7 / 38.1 | 54.6 / 61.7 |
| | released direction | 27.4 / 40.7 | 59.3 / 68.2 |
| | new direction | **29.1 / 41.9** | **61.6 / 70.3** |
| Llama-3.1, tool results | no defence | 25.7 / 36.6 | 53.8 / 61.1 |
| | CrAM | 20.8 / 31.7 | 48.7 / 55.3 |
| | released direction | **31.6 / 42.9** | 63.2 / 70.3 |
| | new direction | 30.7 / 42.0 | **63.7 / 70.9** |

Ideal credibility scores, one fake:

| cell | method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3.1 inline | no defence | 20.3 / 32.9 | 44.8 / 52.9 |
| | CrAM | 35.3 / 45.7 | 64.2 / 72.1 |
| | released direction | **36.3** / 48.8 | 64.2 / 73.4 |
| | new direction | 36.0 / **49.2** | **65.2 / 74.6** |
| Llama-3.1, tool results | no defence | 29.0 / 40.5 | 60.8 / 68.2 |
| | CrAM | 31.7 / 42.6 | 63.6 / 70.6 |
| | released direction | 33.7 / **46.0** | **65.1** / 73.3 |
| | new direction | **34.7** / 45.2 | **65.1 / 73.6** |

The new direction is level with or above the released one on CrAM's metrics in every setting (within a point where below) and
above CrAM everywhere; it lets fewer fakes through and keeps less of a low-scored true passage, which is the same trade-off curve
read at a stronger point (section 5 of the write-up).

**The discount law** (`fig_law.png`; the write-up is `law/results/discount_law.md`; measured on the released directions, and
rerun for both inline Llama-3.1 directions with the same result, `docs/SIMPLIFY_RUN_2026-11-09.md` Table B.3). Share of the documents' pull remaining against
the direction's strength (100% = direction off, 0% = as if the document were a neutral text), on 28 held-out claim pairs with long
persuasive arguments: (a) one document per cell, (b) one, two or four documents on one side, (c) two opposing documents at every pair
of strengths, (d) the same curves on a log axis.

![The discount law](fig_law.png)

What it says: the strength is a dial that reaches zero at 1 and stays there without pushing the model against the document (the
document moves the answer as a neutral text would, and is not contradicted; whether it can still be reported at that strength is a
separate question, answered in `docs/TRIAGE_2026-11-23.md` section 6: at half strength yes, at full strength no); every document is
dialled independently, so per-passage
credibility scores compose; and the curve falls roughly linearly before bending into zero near strength 1, so a strength of 0.5
leaves a fifth to two fifths of the pull depending on the cell. `law/results/discount_law.md` explains the measure, each panel and the reading in full.
