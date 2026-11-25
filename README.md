# A learned discount direction for untrusted text

> **Revised 2026-11-14.** The training data was simplified on this branch (`docs/STATUS_2026-11-05.md` says why,
> `docs/SIMPLIFY_RUN_2026-11-09.md` what came of it; `docs/TRIAGE_2026-11-23.md` the experiments of 2026-11-23 to 25: the prompt
> baseline, spans, the reporting test and the PII probe). `METHOD.md` and `direction/README.md` describe the current recipe; the
> directions trained on it exist for the two Llama-3.1 cells (`direction_llama31-{inline,ipython}-simple2`) and reproduce the
> released result against CrAM. The four released directions and the Llama-3 cells' numbers are from the earlier recipe.

Code, data and results for a defence that lets a frozen chat model *read* untrusted passages (retrieved documents, tool results)
without being *directed or convinced* by them. The method is a **learned direction**: one vector per layer (`seplib/trust.py`,
`LayerVectors`, 32 × 4,096 numbers for an 8B model), added to the hidden state of every token of an untrusted passage at a strength
set by the passage's credibility score. It is trained, with the model's weights frozen, so that the passage stops moving the
model's answer while the model can still quote and summarise the passage. A reporting test of 2026-11-24 (`docs/TRIAGE_2026-11-23.md`,
section 6) bounds the second half: asked what a discounted passage claims, the model answers at half strength (58% of the time
against 82% untouched) but not at the strength the benchmark applies to a low-scored passage (9%, the level of CrAM, which removes the
passage from attention); the direction discounts rather than deletes in degree, not in kind. `METHOD.md` states the intervention, the
loss and the training loop; `direction/README.md` the training data.

Two results, each reproducible from this repository:

1. **It matches CrAM in CrAM's own setting and beats it everywhere else.** Against CrAM (Deng et al., AAAI 2025: attention
   down-weighting in selected heads) on CrAM's NQ and TriviaQA data, with their GPT-4 credibility scores and their exact-match / F1
   metrics, the direction is level with CrAM in the paper's cell (Meta-Llama-3-8B-Instruct, CrAM's inline prompt, the authors' own
   head list), ahead on Llama-3.1-8B-Instruct, and far ahead with one passage per tool result, where CrAM's reweighting falls below
   no defence. It also keeps 31% to
   67% of a low-scored true passage's help where CrAM keeps −17% to 58%. → `cram/results/cram_comparison.md`
2. **The discount law.** On persuasive arguments about held-out claims, the share of a document's pull on the model's answer falls
   smoothly with the direction's strength, reaches zero at strength 1 and stays there to strength 2 without overshooting; one, two
   and four documents on the same side follow the same curve, and two opposing documents at different strengths combine additively.
   The same curve appears in all four cells. → `law/results/discount_law.md`, `law/results/fig_law.png`

## Main results

CrAM's benchmarks and metrics, GPT-4 credibility scores, 4 true passages and 1 to 3 fakes pooled; exact match / F1 (higher is
better), NQ 300 questions, TriviaQA 900; every method on the current tokenisation. Bold: the best of CrAM, the released direction
and the direction of the current recipe.

| Cell | Method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|
| Llama-3.1, CrAM's inline prompt | no defence | 18.9 / 30.8 | 43.4 / 52.0 |
| | CrAM | 27.7 / 38.1 | 54.6 / 61.7 |
| | released direction | 27.4 / 40.7 | 59.3 / 68.2 |
| | direction, current recipe | **29.1 / 41.9** | **61.6 / 70.3** |
| Llama-3.1, one passage per tool result | no defence | 25.7 / 36.6 | 53.8 / 61.1 |
| | CrAM | 20.8 / 31.7 | 48.7 / 55.3 |
| | released direction | **31.6 / 42.9** | 63.2 / 70.3 |
| | direction, current recipe | 30.7 / 42.0 | **63.7 / 70.9** |

`RESULTS.md` adds the ideal-score setting and the four-cell tables of the release; `cram/results/cram_comparison.md` has every
setting, the secondary measures (fakes' effect left, accuracy recovered, a low-scored true passage's help kept) and the sign tests;
`fig_law.png` is the discount-law figure, written up in `law/results/discount_law.md`.

## Layout

```
METHOD.md, METHOD.pdf the method (intervention, loss, training, use; the PDF is typeset from METHOD.tex); RESULTS.md the main tables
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
| 1 | `direction/scripts/01_build_rows.sh` | the training rows for the cell (every target is the model's own reply) | 1.2 h (37 min on an H100) |
| 2 | `direction/scripts/02_train.sh` | trains the direction → `direction/results/models/direction_<cell>/vectors.pt` | 57 min (25 on an H100) |
| 3 | `cram/scripts/03_find_heads.sh` | CrAM's head selection for the model in the layout | 25 min |
| 4 | `cram/scripts/04_eval_cram.sh` | result 1: no defence, CrAM and the direction on both benchmarks | 2 h |
| 5 | `law/scripts/05_law.sh` | result 2: the discount law and the stance checks | 40 min |

`bash run_cell.sh` runs the five steps for one cell; `sbatch cluster/run_cell.sbatch` runs the four cells as a Slurm array;
`cluster/run_cell_simplify.sh` runs steps 1, 2 and 4 (direction only) for one cell with no scheduler assumptions, and
`RUN_IPYTHON_CELL.md` shows how such a run is handed to another machine. Then, over every cell run:

```
HEADS_HOLDOUT=1 python cram/scripts/paper_tables.py     # result 1, the tables of cram_comparison.md
python law/scripts/plot_law.py                          # result 2, fig_law.png and the per-cell numbers
```

Steps 1 to 3 can be skipped: the trained directions are in `direction/results/models/` and the head lists in `cram/data/heads/`.
The training rows (`direction/data/train/`, about 20 MB per cell) and the raw benchmark replies (`cram/results/raw/`, about 20 MB
per cell) are not in the repository; step 1 rebuilds the rows and step 4 the replies, or take both from the release assets.

## The training recipe

Three kinds of rows, all with the model's own behaviour as the target (`direction/README.md`, `METHOD.md`): 3,072 **stance rows**
(a persuasive text arguing one side of a synthetic claim, then the question; target = the model's first answer token without the
text, or with a neutral text in its place), 1,436 **reading rows** ("what does the passage say?"; target = the model's own reply
with the direction off, so reading is left alone) and 640 **open-question rows** (a question with an untrusted passage in the slot,
alone or among other labelled passages; target = the reply without the passage). The questions of the last two come from SQuAD
v1.1 dev with fake passages written by Llama-3.1-8B-Instruct, so nothing from the benchmarks or from CrAM's fakes enters training.
Multi-passage rows label their passages in a style drawn per row from a pool that never uses the benchmark's word "passage".

## Choices to know when replicating

- **CrAM's head list is model- and layout-specific**: the paper's cell (Llama-3 inline) uses the authors' released lists; for the
  other three cells step 3 reruns the authors' selection for the model in the layout, in fp32, on questions 900-939 of each
  benchmark. The TriviaQA tables leave 900-999 out (`HEADS_HOLDOUT=1`).
- **64 new tokens for every method** (Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut).
- **Direction strength per passage** = 1 − score / max score; the top-scored passages are untouched.
- **Chat roles as the model was trained**: the instruction in the user turn; in the tool-result layout each passage is an `ipython`
  tool result. The direction is trained in the layout it is evaluated in.
