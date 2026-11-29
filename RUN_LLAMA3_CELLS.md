# Job to run: the two Llama-3 cells of the simplified recipe

This branch (`llama3-cells-handoff`, cut from `simplify-data` on 2026-11-29) carries one job for whoever has a GPU: for the model
**Meta-Llama-3-8B-Instruct** (the model of CrAM's paper), in each of its two prompt layouts, build the training rows, train the
direction, run its CrAM benchmarks, rerun the two baselines on this branch's tokenisation, and sweep the discount law. The same
recipe has been run for the two Llama-3.1 cells (`docs/SIMPLIFY_RUN_2026-11-09.md`, `handoff/ipython_cell/NOTES.md`); these are its
third and fourth cells. Nothing else on the branch needs running. The analysis is done afterwards by the project's own agent on the
project machine; this job only has to produce files and bring them back.

## 0. Getting started

The repository is private: `https://github.com/scdivad/belief_robustness`. With access (collaborator, token or SSH key), on the login node:

```bash
git clone --branch llama3-cells-handoff --single-branch https://github.com/scdivad/belief_robustness.git
cd belief_robustness
git branch --show-current          # must print llama3-cells-handoff

# a Python environment (3.10 or later), then
python -m pip install -r requirements.txt
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
# on the AMD cluster the ROCm build of torch answers through torch.cuda; pin transformers to 5.5.4 (5.22 changes decoded replies, see
# handoff/ipython_cell/NOTES.md); nvidia-smi is absent and the runner tolerates it.

# the model (gated on Hugging Face): either
huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct      # with an account that has access; HF_HOME on a disk with 20 GB free
# or point at a snapshot that is already on the cluster
export BASE_PATH=/path/to/Meta-Llama-3-8B-Instruct
export HF_HUB_OFFLINE=1            # once the model is cached

# a two-minute smoke of the whole stack on a GPU before the real run (the model loads, 16 questions run):
MODEL=llama3 PROMPT_FMT=inline bash -c 'source env.sh && HEADS_FILE=heads_scores_mean_nq_llama3-inline.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke DIR_VEC=direction/results/models/direction_llama3-inline/vectors.pt \
  python -u cram/scripts/cram_eval.py --dataset nq --conds no_defence__one_fake --limit 16 --bs 8 --max_new 64'
```

The smoke prints one line starting `nq no_defence__one_fake:` with `'n': 16`. Clone on a filesystem the compute nodes can read; the
job writes about 16 MB of rows per cell, some 20 MB of training checkpoints (gitignored) and a few MB of benchmark replies into the
repository folder.

## 1. What to run

One command per cell, each on one GPU (they are independent and can run at the same time on two GPUs):

```bash
MODEL=llama3 PROMPT_FMT=inline  bash cluster/run_llama3_cell.sh > logs/cell_llama3-inline.out  2>&1
MODEL=llama3 PROMPT_FMT=ipython bash cluster/run_llama3_cell.sh > logs/cell_llama3-ipython.out 2>&1
```

`cluster/run_llama3_cell.sh` has no scheduler assumptions; wrap it in whatever the cluster needs. It stops at the first failure with a
`*_FAILED` line and the tail of the log. Steps, in order:

| Step | What | Expected on one H100 (MI300X about 1.7x slower on generation, equal on training) |
|---|---|---|
| rows | `direction/scripts/01_build_rows.sh`: stance, reading and open-question rows, every target written by the model itself | 24 + 9 + 4 min |
| training smoke | 64 rows, 1 epoch | 1 min |
| training | `direction/scripts/02_train.sh`: 644 steps, `direction/results/models/direction_llama3-<layout>-simple2/` | 25 min |
| direction benchmarks | `cram/scripts/04_eval_cram.sh`, the direction only, NQ and TriviaQA, five conditions | 8 min |
| baselines | the same script, `METHODS="no_defence cram"`, under the name `llama3-<layout>-baselines1bos`, with the scale rows | 25 min |
| law sweep | `law/scripts/multi_doc_scaling.py`, nine strengths, 1 / 2 / 4 documents and the two-document grid | 11 min |

About 1 h 50 min per cell on an H100, about 2 h 45 min on an MI300X; ask for 3.5 hours per cell. Peak memory under 40 GB. The last
line of a successful run is `LLAMA3_CELL_DONE llama3-<layout>`. The row step skips row files that exist, so a run that died after the
rows restarts with the same command; a run that died during training restarts training from scratch.

## 2. Requirements

- One GPU with at least 40 GB, bf16.
- `requirements.txt` (`torch>=2.7`, `transformers>=5.5` pinned to 5.5.4, `numpy`, `scipy`, `matplotlib`, `safetensors`, `accelerate`).
- The model `meta-llama/Meta-Llama-3-8B-Instruct` (section 0).
- Nothing else to fetch: the row builders' inputs (`direction/data/build_inputs/`), CrAM's benchmark files and the cells' head lists
  (`cram/data/`, `cram/data/heads/heads_scores_mean_{nq,trivia}_llama3-{inline,ipython}.json`) and the law's probe (`law/data/`) are in
  the repository. No internet is needed once the model is cached.

## 3. Checks that the run is right

Values in brackets are the Llama-3.1 cells'; Llama-3 should be close, not identical.

1. Rows: `stance_rows_l3i_<layout>.jsonl` 3,072 (own 1,536, scenario 768, yesno 384, unrel 384); `reading_rows_l3i_<layout>.jsonl` 1,536
   (1,436 + 100 held out); `open_rows_l3i_<layout>.jsonl` 700 (350 / 175 / 175, 60 held out). `OPEN_DONE`, `ROWS_DONE` in the logs.
2. Training: `saved ... steps 644`; in the last line of `train_log.jsonl`, `share_remaining` below 0.10 [0.017 inline, −0.031 tool results;
   the earlier Llama-3 directions gave 0.056 and 0.070] and `read_hit` of 0.75 or more [0.83, 0.89]; per-layer `norms` between 0.3 and
   0.85, the last one 0.
3. Benchmarks, in `cram/results/raw_simplify/`: for the inline cell ten files `cram_{nq,trivia}_direction__{gpt1,gpt2,gpt3,one_fake,g_lowonly}_llama3-inline-simple2_inline.json`
   and, under `llama3-inline-baselines1bos`, the same ten for `no_defence` and `cram` plus `closed_book`, `true_docs_only` and
   `no_defence__g_lowonly_removed`; for the tool-result cell the condition names carry `_slot` and the files end `_label_ipython.json`
   (scale rows `true_docs_only_slot`, `no_defence_slot__g_lowonly_removed`). `n` 300 / 1000 (`g_lowonly`: fewer, the questions a
   low-scored true passage answers). `contains_wrong` on `one_fake` well under 10% for the direction.
4. Law: `law/results/raw_simplify/multi_doc_scaling_law_llama3-<layout>-simple2.json` with keys `same` (1, 2, 4 documents, per-prompt
   values) and `opposed` (the grid); in the log, `same side N=1` effect at strength 1 within a few percent of zero and the interaction
   variance under 1% of the additive variance. `MDS_DONE` at the end.

If a step fails: the model not found (section 0), an out-of-memory on a GPU under 40 GB (`BS=4` halves the reading and open-question
builders' batch, `EVAL_BS=4` the benchmark's; for training edit `02_train.sh` to pass `--bs 2 --accum 8`), or a missing package. Do not
change the recipe (row counts, epochs, learning rate, loss weights, `DIR_SCALE`) to make it run; report instead.

## 4. What to bring back

Commit on this branch and push it (or send the files another way):

- `direction/results/models/direction_llama3-{inline,ipython}-simple2/` (`vectors.pt`, `config.json`, `train_log.jsonl`; not the `ckpt_*.pt`).
- `cram/results/raw_simplify/*llama3-*` (the direction's and the baselines' files, both cells).
- `law/results/raw_simplify/multi_doc_scaling_law_llama3-{inline,ipython}-simple2.json`.
- The logs, copied into `handoff/llama3_cells/logs/`: `logs/cell_llama3-*.out`, `logs/llama3-*_build_*.log`, `logs/train_direction_llama3-*.log`,
  `logs/llama3-*_cram_*.log`, `logs/multi_doc_scaling_llama3-*.log`, `logs/train_smoke-simple2.log`.
- The six row files, gzipped, into `handoff/llama3_cells/rows/` (`gzip -k direction/data/train/*_l3i_*.jsonl`).
- A `handoff/llama3_cells/NOTES.md` like `handoff/ipython_cell/NOTES.md`: where it ran, versions (`pip freeze`), wall times, anything
  that had to change, and the section-3 checks.

Please do not run or change anything else on the branch, and do not merge it; the project's agent takes it from here.

## 5. Background, for orientation only

The project trains one vector per layer that, added to the hidden states of an untrusted passage's tokens, makes the model stop
believing the passage in proportion to a strength set by the passage's credibility score. `METHOD.md` describes the method,
`direction/TRAINING_DATA.md` how the rows are made, `cram/README.md` the benchmark, `law/README.md` the discount law. The two Llama-3
cells exist today only with the earlier training recipe; this job brings them onto the current one so that every result in the
presentation rests on one recipe.
