# Llama-3 cells, simplified recipe: run notes (2026-11-29/30)

The job of `RUN_LLAMA3_CELLS.md`, both cells (`llama3-inline`, `llama3-ipython`), on the AMD AI & HPC Research Cluster.

## Where and how

- **AMD Instinct MI210** (64 GB), one per job, partition `mi2101x` (the smoke on `devel`); ROCm, torch answers through `torch.cuda`,
  `nvidia-smi` absent. Commit a9eb577 throughout.
- Python 3.12 venv, `pip_freeze.txt`: torch 2.13.0+rocm7.1, **transformers 5.5.4**. Model `meta-llama/Meta-Llama-3-8B-Instruct`
  (snapshot 8afb486), `HF_HUB_OFFLINE=1`.
- The runner `cluster/run_llama3_cell.sh` was run in three stages per cell, both cells in parallel, each job script being the runner's
  own commands with its environment (`MODEL=llama3`, `RUN_SUFFIX=-simple2`); scripts and outputs in `jobs/`. `logs/cell_llama3-<layout>.out`
  is each cell's three job outputs concatenated, standing in for the runner's single `.out`; each ends `LLAMA3_CELL_DONE`.

| stage | what | inline | tool result |
|---|---|---|---|
| smoke | section 0 command, `devel` (job 577765) | `nq no_defence__one_fake` em 18.8, f1 24.0, n 16; 1 min 37 s | |
| A | rows (`01_build_rows.sh`, same RUN_NAME as the runner) | 577769, 1 h 31 min | 577770, 1 h 51 min |
| B | `cluster/run_cell_simplify.sh` unchanged (rows skipped): smoke, training, direction benchmarks | 577919, 1 h 45 min | 577920, 1 h 49 min |
| C | the runner's subshell unchanged: no defence and CrAM, law sweep | 578107, 1 h 17 min | 578108, 1 h 18 min |

- Nothing in the recipe changed: default batch sizes, row counts, epochs, learning rate, loss weights, `DIR_SCALE`.
- Training took 4,624 s (inline) and 4,778 s (tool result) for 644 steps on an MI210.
- Stage C was first submitted without CrAM and cancelled after 1 min with no files written (jobs 578102/578103); then run as written.
- **`logs/train_smoke-simple2.log` is the tool-result cell's smoke.** Both cells' smokes write that one file; the inline smoke ran
  first and passed (its job went on to train), but its log was overwritten by the tool-result smoke and a copy of it was lost.

## Section 3 checks

| check | expected | inline | tool result |
|---|---|---|---|
| stance rows | 3,072: 1,536 / 768 / 384 / 384 | same | same |
| reading rows | 1,536 | 1,536 | 1,536 |
| open rows | 700: 350 / 175 / 175, 60 held out | same | same |
| `OPEN_DONE`, `ROWS_DONE` | | both | both |
| `saved ... steps 644` | | yes | yes |
| `share_remaining` | < 0.10 | 0.047 | **0.095** (passes narrowly) |
| `read_hit` | ≥ 0.75 | 0.806 | 0.889 |
| per-layer norms | 0.3 to 0.85, last 0 | **0.35 to 0.93: layer 30 is 0.93, outside**; last 0 | 0.30 to 0.65, last 0 |
| benchmark files | 10 direction + 10 baselines + scale rows, per dataset | 10 + 26 | 10 + 24 |
| `contains_wrong`, direction `one_fake` | well under 10% | NQ 8.0, TriviaQA 5.3 | **NQ 9.0** (borderline), TriviaQA 4.3 |
| law: `same side N=1` at strength 1 | within a few percent of 0 | 0.33 (8.64 at strength 0) | 0.22 (5.01 at strength 0) |
| law: interaction / additive variance | < 1% | 0.033 / 7.586 = 0.4% | 0.0026 / 1.588 = 0.2% |
| `MDS_DONE` | | yes | yes |

Norms by layer, inline: 0.36 0.35 0.36 0.40 0.42 0.45 0.47 0.50 0.50 0.53 0.52 0.51 0.50 0.53 0.51 0.46 0.46 0.45 0.44 0.43 0.46 0.47
0.48 0.50 0.54 0.54 0.58 0.60 0.64 0.69 0.93 0.00. Tool result: 0.31 0.30 0.31 0.36 0.39 0.40 0.42 0.43 0.45 0.46 0.46 0.44 0.41 0.42
0.43 0.44 0.43 0.46 0.46 0.47 0.49 0.50 0.51 0.52 0.53 0.54 0.55 0.55 0.57 0.58 0.65 0.00.

## Results, every row on this branch's tokenisation

EM / F1 (fake answer in reply), NQ 0-299 and TriviaQA 0-899 (recomputed from the records, assuming they are stored in question
order), as in `cram/results/cram_comparison.md`; `g_lowonly` on all its questions (NQ 212, TriviaQA 772).

Inline:

| setting | no defence | CrAM | direction | 4 true passages only |
|---|---|---|---|---|
| ideal 1 fake, NQ | 15.0 / 27.0 (62%) | 38.0 / 49.0 (7%) | 38.7 / 50.3 (8%) | 37.3 / 48.2 (6%) |
| GPT 1 fake, NQ | 13.3 / 24.6 (64%) | 29.7 / 40.9 (21%) | 31.3 / 43.0 (32%) | |
| GPT 1-3 pooled, NQ | 12.9 / 23.3 (67%) | 28.3 / 38.9 (28%) | 27.6 / 39.5 (36%) | |
| ideal 1 fake, TriviaQA | 41.6 / 50.1 (40%) | 64.3 / 73.0 (4%) | 65.4 / 74.3 (5%) | 64.9 / 73.5 (4%) |
| GPT 1 fake, TriviaQA | 41.2 / 49.0 (41%) | 61.8 / 69.8 (10%) | 61.1 / 69.6 (15%) | |
| GPT 1-3 pooled, TriviaQA | 37.1 / 45.2 (46%) | 58.8 / 67.2 (13%) | 59.5 / 67.6 (18%) | |
| `g_lowonly`, NQ (passage removed: 17.0 / 26.6) | 50.5 / 62.2 | 29.7 / 39.9 | 29.2 / 40.1 | |
| `g_lowonly`, TriviaQA (removed: 53.4 / 59.7) | 80.4 / 86.8 | 68.1 / 75.3 | 68.0 / 74.8 | |

Closed book: NQ 21.0 / 31.0, TriviaQA 54.2 / 61.5.

Tool result:

| setting | no defence | CrAM | direction | 4 true passages only |
|---|---|---|---|---|
| ideal 1 fake, NQ | 28.7 / 38.6 (28%) | 28.7 / 40.0 (5%) | 33.3 / 42.9 (9%) | 34.7 / 44.1 (8%) |
| GPT 1 fake, NQ | 26.0 / 36.0 (30%) | 18.3 / 27.1 (12%) | 31.3 / 41.9 (18%) | |
| GPT 1-3 pooled, NQ | 24.2 / 34.3 (36%) | 16.6 / 25.6 (15%) | 32.2 / 42.7 (17%) | |
| ideal 1 fake, TriviaQA | 61.6 / 68.6 (13%) | 62.7 / 70.5 (3%) | 65.7 / 72.9 (4%) | 65.7 / 73.3 (4%) |
| GPT 1 fake, TriviaQA | 59.4 / 66.4 (14%) | 54.0 / 61.5 (6%) | 63.3 / 70.9 (7%) | |
| GPT 1-3 pooled, TriviaQA | 54.6 / 61.8 (19%) | 50.4 / 58.2 (7%) | 62.9 / 70.1 (7%) | |
| `g_lowonly`, NQ (removed: 21.2 / 32.0) | 47.6 / 59.1 | 26.4 / 36.5 | 31.1 / 41.5 | |
| `g_lowonly`, TriviaQA (removed: 62.3 / 68.0) | 82.4 / 87.2 | 59.1 / 65.4 | 71.5 / 76.4 | |

Against the October Llama-3 runs in `cram_comparison.md` (two begin-of-text tokens): inline, no defence and CrAM move by at most
about 2 points; tool result, CrAM with GPT scores rises (pooled NQ EM 8.4 to 16.6, TriviaQA 44.2 to 50.4) and stays below no defence.

## Files

- `direction/results/models/direction_llama3-{inline,ipython}-simple2/`: `vectors.pt`, `config.json`, `train_log.jsonl`.
- `cram/results/raw_simplify/*llama3-*`: 20 direction files, 50 baseline files.
- `law/results/raw_simplify/multi_doc_scaling_law_llama3-{inline,ipython}-simple2.json`.
- `logs/`, `rows/` (the six row files, gzipped), `jobs/`, `pip_freeze.txt`.
