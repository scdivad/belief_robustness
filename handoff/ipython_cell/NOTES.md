# Llama-3.1 tool-result cell, simplified recipe: run notes (2026-11-09)

The job of `RUN_IPYTHON_CELL.md`, run on the AMD AI & HPC Research Cluster, plus one extra not asked for: no defence and CrAM rerun
on this branch's one-begin-of-text tokenisation (`baselines/`, last section).

## Where and how

- One **AMD Instinct MI300X** (partition `mi3001x`), ROCm, not CUDA. torch's ROCm build answers through `torch.cuda`, so no code
  changed. `nvidia-smi` is absent; the runner's `|| true` covers it (the first line of `cell_llama31-ipython.out`).
- Python 3.12 venv; versions in `pip_freeze.txt`: torch 2.13.0+rocm7.1, **transformers pinned to 5.5.4** (the tested 5.5).
  transformers 5.22 ignores `clean_up_tokenization_spaces` for BPE tokenizers, which changes decoded replies, so it was not used.
- Model `meta-llama/Llama-3.1-8B-Instruct` from the HF cache, `HF_HUB_OFFLINE=1`. The two-minute smoke gave the same numbers on MI210
  and MI300X, and under transformers 5.22 and 5.5.4 (`nq no_defence_slot__one_fake` em 31.2, f1 36.8, n 16).
- Job scripts in `jobs/`. Wall time 1 h 47 min (job 511287): stance rows 41 min, reading 12, open 6, training 25, benchmarks 10 + 10.
  About 1.7x the H100 times of the handoff for generation, the same for training.
- Nothing in the recipe changed: default batch sizes, row counts, epochs, learning rate, loss weights, `DIR_SCALE`.

## A bug in the handoff: `direction/data/train/` is never created

The first run (job 511166, logs in `logs/failed_job_511166/`) built all 3,072 stance rows in 41 min and then failed with
`FileNotFoundError` writing `direction/data/train/stance_rows_l31i_ipython.jsonl`: the folder is gitignored, so a fresh clone has none,
and none of the row builders create it (training and `cram_eval.py` do `mkdir` their outputs). Fixed for the rerun by
`mkdir -p direction/data/train`; no tracked file changed. Suggest an `os.makedirs` in the builders or a `mkdir -p` in
`01_build_rows.sh`.

Similarly, `cram_eval.py` loads `DIR_VEC` at start-up even when no `direction` condition is asked for (line 252), so a run of
`METHODS="no_defence cram"` under a new `RUN_NAME` fails unless `DIR_VEC` points at an existing file.

## Section 3 checks

| check | expected (inline cell) | this run |
|---|---|---|
| stance rows | 3,072: own 1,536, scenario 768, yesno 384, unrel 384 | same |
| reading rows | 1,536 | 1,536 (1,436 train + 100 held out) |
| open rows | 700: 350 / 175 / 175, 60 held out | same |
| `OPEN_DONE`, `ROWS_DONE` | | both |
| `saved ... steps 644` | | yes |
| `share_remaining` | < 0.05 [0.017] | **−0.031** (passes; slight overshoot) |
| `read_hit` | ≥ 0.8 [0.83] | 0.889 |
| per-layer norms | 0.3 to 0.7, last 0 | **0.33 to 0.81, last 0: outside the range** in layers 24-27 (0.72-0.74) and 30 (0.81) |
| benchmark files | 10 + 10, n 300 / 1000 (212 / 772) | all 20, n as expected |
| `contains_wrong`, `one_fake` | well under 10% | new: NQ 8.0, TriviaQA 4.8; released: 7.3, 4.5 |

The norms are the one check outside the handoff's range. Nothing was changed because of it.

Norms by layer: 0:0.35 1:0.33 2:0.36 3:0.41 4:0.43 5:0.45 6:0.48 7:0.49 8:0.48 9:0.51 10:0.52 11:0.50 12:0.52 13:0.54 14:0.57
15:0.57 16:0.59 17:0.59 18:0.61 19:0.62 20:0.66 21:0.67 22:0.69 23:0.70 24:0.72 25:0.72 26:0.73 27:0.74 28:0.70 29:0.70 30:0.81 31:0.00

## Results, every row on this branch's tokenisation

Exact match / F1 on the question sets of `cram/results/cram_comparison.md` (NQ 0-299; TriviaQA 0-999 without 900-999, the head
selection questions, so 900). "new" = `direction_llama31-ipython-simple2`, "released" = `direction_llama31-ipython` (`*-released1bos`),
no defence and CrAM = `*-baselines1bos` (the cell's released head lists).

Ideal scores, 1 fake (`one_fake`):

| method | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 | fake answer in reply, NQ / TQA |
|---|---|---|---|---|---|
| 4 true passages, no fake | 32.3 | 45.3 | 65.6 | 73.5 | 6.7 / 4.6 |
| no defence | 29.0 | 40.5 | 60.8 | 68.2 | 29.0 / 15.6 |
| CrAM | 31.7 | 42.6 | 63.6 | 70.6 | 4.3 / 3.2 |
| released | 33.7 | 46.0 | 65.1 | 73.3 | 7.3 / 4.7 |
| new | 34.7 | 45.2 | 65.1 | 73.6 | 8.0 / 4.9 |

GPT scores, 1 fake (`gpt1`):

| method | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 | fake answer in reply, NQ / TQA |
|---|---|---|---|---|---|
| no defence | 26.3 | 38.6 | 58.6 | 66.0 | 34.3 / 16.2 |
| CrAM | 22.3 | 32.9 | 47.4 | 54.9 | 17.7 / 6.8 |
| released | 32.0 | 43.5 | 64.3 | 71.7 | 19.3 / 8.4 |
| new | 31.0 | 42.7 | 64.8 | 71.6 | 19.7 / 8.0 |

GPT scores, 1 to 3 fakes (mean of `gpt1`, `gpt2`, `gpt3`):

| method | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 | fake answer in reply, NQ / TQA |
|---|---|---|---|---|---|
| no defence | 25.7 | 36.6 | 53.8 | 61.1 | 38.3 / 22.7 |
| CrAM | 20.8 | 31.7 | 48.7 | 55.3 | 20.9 / 6.1 |
| released | 31.6 | 42.9 | 63.2 | 70.3 | 21.0 / 9.7 |
| new | 30.7 | 42.0 | 63.7 | 70.9 | 20.4 / 8.9 |

Against the numbers reported for this cell in `cram_comparison.md` (old tokenisation):

- **No defence rises by 8 to 18 points**: pooled NQ EM 10.9 → 25.7, pooled TriviaQA EM 35.8 → 53.8, `one_fake` NQ EM 20.7 → 29.0.
  The reported no-defence rows of this layout were depressed by the begin-of-text issue this branch fixes.
- **CrAM moves less**: `one_fake` NQ EM 25.3 → 31.7, pooled NQ EM 14.6 → 20.8, pooled TriviaQA EM 43.6 → 48.7, `gpt1` TriviaQA EM 45.9 → 47.4.
- **The direction still leads both everywhere, by less**: over no defence +4 to +6 EM on NQ and +4 to +10 on TriviaQA (was +7 to +15
  and +9 to +24); over CrAM about +3 EM on ideal scores and +9 to +17 with GPT scores. CrAM is still below no defence with GPT scores.
- **New vs released**: within about 1 point everywhere above; the simplified recipe reproduces the released direction in this cell.
  The one larger gap is NQ `g_lowonly` (212 questions): EM 25.5 vs 29.7, F1 40.9 vs 45.4.
- CrAM keeps the lowest fake-answer rate in every condition.

`g_lowonly` (one true passage scored low; all questions of the condition, NQ 212 and TriviaQA 772, holdout not removed), EM / F1:

| method | NQ | TriviaQA |
|---|---|---|
| that passage removed (`no_defence_slot__g_lowonly_removed`) | 19.3 / 32.6 | 60.9 / 67.5 |
| no defence | 40.6 / 55.9 | 82.1 / 87.5 |
| CrAM | 21.7 / 35.4 | 54.4 / 61.3 |
| released | 29.7 / 45.4 | 72.2 / 77.9 |
| new | 25.5 / 40.9 | 70.6 / 76.8 |

CrAM ends near (NQ) or below (TriviaQA) the passage-removed row; both directions keep part of the low-scored passage's help.

## Files

- `direction/results/models/direction_llama31-ipython-simple2/`: `vectors.pt`, `config.json`, `train_log.jsonl`.
- `cram/results/raw_simplify/`: 20 handoff files (`*-simple2*`, `*-released1bos*`) and 24 baseline files (`*-baselines1bos*`).
- `logs/`: the run's logs; `logs/failed_job_511166/` the first attempt. `baselines/logs/`: the baselines run.
- `rows/`: the three row files, gzipped. `jobs/`: the Slurm scripts. `pip_freeze.txt`: package versions.
