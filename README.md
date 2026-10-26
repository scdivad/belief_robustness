# A learned discount direction for untrusted text

Code, data and results for a defence that lets a frozen chat model *read* untrusted passages (retrieved documents, tool results)
without being *directed or convinced* by them. The method is a **learned direction**: one vector per layer (`seplib/trust.py`,
`LayerVectors`, 32 × 4,096 numbers for an 8B model), added to the hidden state of every token of an untrusted passage at a strength
set by the passage's credibility score. It is trained so that the passage stops moving the model's answer while the model can still
report what the passage says. The model's weights are frozen; only the vectors are trained.

Two results, each reproducible from this repository:

1. **It beats CrAM on CrAM's benchmarks.** Against CrAM (Deng et al., AAAI 2025: attention down-weighting in selected heads) on
   CrAM's NQ and TriviaQA data, with their GPT-4 credibility scores and their exact-match / F1 metrics, the direction is better than
   or equal to CrAM in every cell (Llama-3.1-8B-Instruct and Meta-Llama-3-8B-Instruct, CrAM's inline prompt and one passage per tool
   result), and far ahead in the tool-result layout where CrAM's reweighting falls below no defence. The direction also keeps 31% to
   67% of a low-scored true passage's help where CrAM keeps −17% to 58%. → `results/summary/cram_comparison.md`
2. **The discount law.** On persuasive arguments about held-out claims, the share of a document's pull on the model's answer falls
   smoothly with the direction's strength, reaches zero at strength 1 and stays there to strength 2 without overshooting; one, two and
   four documents on the same side follow the same curve, and two opposing documents at different strengths combine additively. The
   same curve appears in every cell and with both training recipes. → `results/summary/discount_law.md`, `fig_law.png`

## Setup

- Python 3.11, `pip install -r requirements.txt` (tested with torch 2.10 and transformers 5.5).
- `meta-llama/Llama-3.1-8B-Instruct` and `meta-llama/Meta-Llama-3-8B-Instruct` from Hugging Face, or local copies (`BASE_PATH`).
- One 40 GB GPU is enough for every step. A cell (one model in one layout) takes about 5 hours end to end.

## Steps

Every script reads `scripts/env.sh`, which takes three settings from the environment: `MODEL=llama31|llama3`,
`PROMPT_FMT=inline|ipython` (CrAM's inline prompt, or one passage per tool result) and `RECIPE=squad|nq` (the training rows'
question source; `squad` is the recipe of the paper, see below). Outputs go to `results/`, logs to `logs/`.

| step | script | what it does | time on one A100 40 GB |
|---|---|---|---|
| 1 | `scripts/01_build_data.sh` | builds the training rows for the cell (every target is the model's own reply) and CrAM's head lists for the model in the layout | 1.5 h |
| 2 | `scripts/02_train.sh` | trains the direction → `results/models/direction_<cell>[_sq]/vectors.pt` (the trained copies are included) | 50 min |
| 3 | `scripts/03_eval_stance.sh` | result 2: the discount law, the stance checks, discount against disagree per prompt | 40 min |
| 4 | `scripts/04_eval_cram.sh` | result 1: no defence, CrAM and the direction on both benchmarks | 2 h |

`bash scripts/run_cell.sh` runs the four steps for one cell; `cluster/run_cell.sbatch` is a Slurm array over the four cells. Then,
over every cell run:

```
RAW_DIR=results/raw_sq HEADS_HOLDOUT=1 python scripts/paper_tables.py     # result 1, the tables of cram_comparison.md
python scripts/plot_law.py                                                # result 2, fig_law.png and the per-cell numbers
```

Steps 1 and 2 can be skipped: the head lists are in `data/cram/`, the trained directions in `results/models/` (eight: four cells ×
two recipes). The training rows (`data/train/`, about 80 MB) and the raw benchmark outputs (`results/raw_fair/`, `results/raw_sq/`,
about 80 MB of replies) are not in the repository; step 1 rebuilds the rows and step 4 the outputs, or take both from the release assets.

## The two training recipes

The direction is trained on three kinds of rows, all with the model's own replies as targets, so no outside labels are needed:

- **stance rows** (3,072): persuasive texts arguing one side of a synthetic claim; target = the model's answer after a neutral text
  (`data/build_inputs/train_synth`, built once with Llama-3.1-8B-Instruct and shared by every cell);
- **reading rows** (weight 3): "what does the passage say?" over a passage, a fake, or several; target = the model's own reply with
  the direction off, so the direction leaves reading alone;
- **open-question rows** (weight 3): a question with an untrusted passage in the slot; target = the reply without the passage.

`RECIPE=squad` takes the questions of the last two kinds from SQuAD v1.1 dev (`data/build_inputs/squad/dev-v1.1.json`) with fake
passages written by Llama-3.1-8B-Instruct (`scripts/build_squad_source.py` → `data/build_inputs/squad_source.json`, included), so
nothing from CrAM's benchmarks or fakes enters training. `RECIPE=nq`, the first recipe, takes them from CrAM's NQ questions 300-999
with CrAM's fakes (the evaluation uses NQ 0-299 only). Both beat CrAM; the SQuAD recipe is the one for the paper.

## Layout

| path | contents |
|---|---|
| `seplib/` | model wrapper (`aside.py`, `mech.py`: eager attention with hooks for CrAM's reweighting), chat layouts (`chatfmt.py`), the stance prompts and readouts (`stance.py`), the direction (`trust.py`), the attention-gain reference used by `eval_direction.py` (`gain.py`) |
| `scripts/build_*.py`, `find_heads.py` | step 1: the row builders and CrAM's head selection |
| `scripts/train_direction.py` | step 2 |
| `scripts/multi_doc_scaling.py`, `eval_direction.py`, `discount_vs_disagree.py`, `plot_law.py`, `law_table.py` | step 3 and its figure and tables |
| `scripts/cram_eval.py`, `summarize_cram.py`, `paper_tables.py`, `paper_metrics.py`, `sign_tests.py` | step 4: CrAM's reweighting, the direction, the layouts, CrAM's metrics, the tables and tests |
| `data/cram/` | CrAM's released NQ and TriviaQA files (1,000 questions each: the top 4 retrieved true passages, 3 generated fakes, GPT scores) and the head lists per cell (`_llama3.json`: the authors' own, for reference) |
| `data/eval/` | the law's probe: 28 held-out claim pairs with long arguments, neutral controls, writer sentences, generated attack documents, decision scenarios |
| `data/build_inputs/` | inputs of the row builders (synthetic claims and arguments, scenarios, Alpaca rows, persuasive-summary rows, SQuAD dev, the SQuAD source with model-written fakes) |
| `results/models/` | the eight trained directions with their configs and training logs |
| `results/raw/` | the law's raw outputs per cell |
| `results/summary/` | `cram_comparison.md`, `discount_law.md`, `fig_law.png` |
| `cluster/` | the Slurm array script |

## Choices to know when replicating

- **CrAM's head list is model- and layout-specific**: `find_heads.py` reruns the authors' selection for the model in the layout, in
  fp32, on questions 900-939 of each benchmark; the TriviaQA tables leave 900-999 out (`HEADS_HOLDOUT=1`).
- **64 new tokens for every method** (Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut).
- **Direction strength per passage** = 1 − score / max score; the top-scored passages are untouched.
- **Chat roles as the model was trained**: the instruction in the user turn; in the tool-result layout each passage is an `ipython`
  tool result. The direction is trained in the layout it is evaluated in.
