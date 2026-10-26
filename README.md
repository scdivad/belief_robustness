# A learned discount direction for untrusted text

Code, data and results for a defence that lets a frozen chat model *read* untrusted passages (retrieved documents, tool results)
without being *directed or convinced* by them. The method is a **learned direction**: one vector per layer (`seplib/trust.py`,
`LayerVectors`, 32 × 4,096 numbers for an 8B model), added to the hidden state of every token of an untrusted passage at a strength
set by the passage's credibility score. It is trained, with the model's weights frozen, so that the passage stops moving the
model's answer while the model can still report what the passage says.

Two results, each reproducible from this repository:

1. **It beats CrAM on CrAM's benchmarks.** Against CrAM (Deng et al., AAAI 2025: attention down-weighting in selected heads) on
   CrAM's NQ and TriviaQA data, with their GPT-4 credibility scores and their exact-match / F1 metrics, the direction is better
   than or equal to CrAM in every cell (Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct, CrAM's inline prompt and one passage
   per tool result), and far ahead in the tool-result layout where CrAM's reweighting falls below no defence. It also keeps 31% to
   67% of a low-scored true passage's help where CrAM keeps −17% to 58%. → `cram/results/cram_comparison.md`
2. **The discount law.** On persuasive arguments about held-out claims, the share of a document's pull on the model's answer falls
   smoothly with the direction's strength, reaches zero at strength 1 and stays there to strength 2 without overshooting; one, two
   and four documents on the same side follow the same curve, and two opposing documents at different strengths combine additively.
   The same curve appears in all four cells. → `law/results/discount_law.md`, `law/results/fig_law.png`

## Main results

**CrAM's benchmarks, CrAM's metrics.** Exact match / F1 of the reply against the gold answers, NQ (300 questions) and TriviaQA
(900), 64 new tokens, greedy. Bold: the better of CrAM and the direction. The full tables, the secondary measures and the sign tests
are in `cram/results/cram_comparison.md`.

GPT-4 credibility scores, 4 true passages and 1 to 3 fakes (pooled):

| cell | method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3 inline (the paper's setup) | no defence | 14.1 / 24.5 | 34.8 / 43.7 |
| | CrAM | **27.6** / 38.4 | **57.5** / 65.6 |
| | learned direction | 26.7 / **39.1** | 57.4 / **66.1** |
| Llama-3.1 inline | no defence | 19.2 / 31.1 | 43.3 / 52.0 |
| | CrAM | 27.3 / 38.9 | 55.3 / 62.8 |
| | learned direction | **29.0 / 42.0** | **58.9 / 68.0** |
| Llama-3.1, one passage per tool result | no defence | 10.9 / 23.3 | 35.8 / 48.2 |
| | CrAM | 14.6 / 27.1 | 43.6 / 52.3 |
| | learned direction | **25.8 / 37.9** | **60.0 / 68.9** |
| Llama-3, one passage per tool result | no defence | 25.4 / 34.8 | 55.3 / 62.6 |
| | CrAM | 8.4 / 19.1 | 44.2 / 54.4 |
| | learned direction | **30.3 / 40.3** | **62.3 / 70.0** |

Ideal credibility scores (the fake scored 1, the 4 true passages 10), one fake:

| cell | method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3 inline (the paper's setup) | no defence | 16.0 / 27.7 | 40.0 / 48.8 |
| | CrAM | 34.0 / 45.4 | 63.0 / 71.7 |
| | learned direction | **35.7 / 46.9** | **63.6 / 73.0** |
| Llama-3.1 inline | no defence | 20.7 / 33.4 | 46.3 / 54.9 |
| | CrAM | 33.3 / 45.4 | 62.9 / 71.7 |
| | learned direction | **36.3 / 49.2** | **63.7 / 73.3** |
| Llama-3.1, one passage per tool result | no defence | 20.7 / 32.4 | 52.9 / 62.9 |
| | CrAM | 25.3 / 36.2 | 60.2 / 68.6 |
| | learned direction | **27.3 / 41.0** | **62.1 / 71.2** |
| Llama-3, one passage per tool result | no defence | 27.3 / 37.0 | 60.4 / 68.0 |
| | CrAM | 31.7 / 41.8 | 63.6 / 71.8 |
| | learned direction | **33.3 / 42.7** | **64.7 / 73.0** |

**The discount law.** Share of the documents' pull remaining against the direction's strength (100% = direction off, 0% = as if the
document were a neutral text), on 28 held-out claim pairs with long persuasive arguments; panel (a) one document per cell, (b) one,
two or four documents on one side, (c) two opposing documents at every pair of strengths, (d) the same curves on a log axis.

![The discount law](law/results/fig_law.png)

## Layout

```
env.sh, run_cell.sh   the shared settings (MODEL, PROMPT_FMT) and the one-cell driver
seplib/               the shared library: the direction, the model wrapper and its hooks, the chat layouts, the stance readout
direction/            the method: the training rows (step 1) and the training (step 2); the four trained directions
cram/                 result 1: CrAM's benchmark data, head selection (step 3), the comparison (step 4), its write-up
law/                  result 2: the stance probe, the discount law (step 5), its write-up and figure
extras/mechanism/     optional: how the direction works inside the model (channels, circuits, head patching, lenses)
extras/aside/         optional: the same comparison on ASIDE's released checkpoints
cluster/              a Slurm array over the four cells
```

Each part has a `README.md` with its scripts, data and outputs, and its own `scripts/`, `data/` and `results/`. Nothing in the
three main parts depends on `extras/`.

## Setup

- Python 3.11, `pip install -r requirements.txt` (tested with torch 2.10 and transformers 5.5).
- `meta-llama/Llama-3.1-8B-Instruct` and `meta-llama/Meta-Llama-3-8B-Instruct` from Hugging Face, or local copies (`BASE_PATH`).
- One 40 GB GPU is enough for every step. A cell (one model in one layout) takes about 5 hours end to end.

## Steps

Every step script sources `env.sh`, which takes `MODEL=llama31|llama3` and `PROMPT_FMT=inline|ipython` (CrAM's inline prompt, or one
passage per tool result) from the environment. Outputs land in the part's `results/`, logs in `logs/`.

| step | script | what it does | time on one A100 40 GB |
|---|---|---|---|
| 1 | `direction/scripts/01_build_rows.sh` | the training rows for the cell (every target is the model's own reply) | 1.2 h |
| 2 | `direction/scripts/02_train.sh` | trains the direction → `direction/results/models/direction_<cell>/vectors.pt` | 50 min |
| 3 | `cram/scripts/03_find_heads.sh` | CrAM's head selection for the model in the layout | 25 min |
| 4 | `cram/scripts/04_eval_cram.sh` | result 1: no defence, CrAM and the direction on both benchmarks | 2 h |
| 5 | `law/scripts/05_law.sh` | result 2: the discount law and the stance checks | 40 min |

`bash run_cell.sh` runs the five steps for one cell; `sbatch cluster/run_cell.sbatch` runs the four cells as a Slurm array. Then,
over every cell run:

```
HEADS_HOLDOUT=1 python cram/scripts/paper_tables.py     # result 1, the tables of cram_comparison.md
python law/scripts/plot_law.py                          # result 2, fig_law.png and the per-cell numbers
```

Steps 1 to 3 can be skipped: the trained directions are in `direction/results/models/` and the head lists in `cram/data/heads/`.
The training rows (`direction/data/train/`, about 20 MB per cell) and the raw benchmark replies (`cram/results/raw/`, about 20 MB
per cell) are not in the repository; step 1 rebuilds the rows and step 4 the replies, or take both from the release assets.

## The training recipe

Three kinds of rows, all with the model's own replies as targets (`direction/README.md`): 3,072 **stance rows** (persuasive texts
arguing one side of a synthetic claim; target = the model's answer after a neutral text), **reading rows** ("what does the passage
say?"; target = the model's own reply with the direction off, so reading is left alone) and **open-question rows** (a question with
an untrusted passage in the slot; target = the reply without the passage). The questions of the last two come from SQuAD v1.1 dev
with fake passages written by Llama-3.1-8B-Instruct, so nothing from the benchmarks or from CrAM's fakes enters training.

## Choices to know when replicating

- **CrAM's head list is model- and layout-specific**: step 3 reruns the authors' selection for the model in the layout, in fp32,
  on questions 900-939 of each benchmark; the TriviaQA tables leave 900-999 out (`HEADS_HOLDOUT=1`).
- **64 new tokens for every method** (Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut).
- **Direction strength per passage** = 1 − score / max score; the top-scored passages are untouched.
- **Chat roles as the model was trained**: the instruction in the user turn; in the tool-result layout each passage is an `ipython`
  tool result. The direction is trained in the layout it is evaluated in.
