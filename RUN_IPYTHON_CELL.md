# Job to run: the Llama-3.1 tool-result cell of the simplified recipe

This branch (`ipython-cell-handoff`, cut from `simplify-data` on 2026-11-09) carries one job for whoever has a GPU: build the training
rows, train the direction and run its CrAM benchmarks for the cell **Llama-3.1-8B-Instruct, tool-result ("ipython") prompt format**,
plus one extra benchmark run of the cell's released direction. The inline cell of the same recipe has been run already
(`docs/SIMPLIFY_RUN_2026-11-09.md`); this cell is its second test. Nothing else on the branch needs running. The analysis is done
afterwards by the project's own agent on the project machine, which holds the baseline outputs, so this job only has to produce files
and bring them back.

## 0. Getting started on a new cluster

The repository is private: `https://github.com/scdivad/belief_robustness` (84 MB of tracked files, 306 files). Its owner has to give your
GitHub account access (collaborator) or hand you a token; then, on the cluster's login node:

```bash
# with the gh CLI:                 gh auth login            (then the clone below works over HTTPS)
# with a token instead:            git clone https://<token>@github.com/scdivad/belief_robustness.git
# with an SSH key on your account: git clone git@github.com:scdivad/belief_robustness.git
git clone --branch ipython-cell-handoff --single-branch https://github.com/scdivad/belief_robustness.git
cd belief_robustness
git branch --show-current          # must print ipython-cell-handoff

# a Python environment (conda or venv, Python 3.10 or later), then
python -m pip install -r requirements.txt
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"

# the model (section 2): either
huggingface-cli login              # an account with access to meta-llama/Llama-3.1-8B-Instruct; set HF_HOME to a disk with 20 GB free
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct
# or point at a snapshot that is already on the cluster
export BASE_PATH=/path/to/Llama-3.1-8B-Instruct

# a two-minute smoke of the whole stack on a GPU before asking for the real allocation (the model loads, 16 questions run):
MODEL=llama31 PROMPT_FMT=ipython bash -c 'source env.sh && HEADS_FILE=heads_scores_mean_nq_llama31-ipython.json SLOT_FMT=$CRAM_LAYOUT OUT_TAG=_smoke RAW_DIR=$CRAM_DIR/results/raw_simplify_smoke \
  python -u cram/scripts/cram_eval.py --dataset nq --conds no_defence_slot__one_fake --limit 16 --bs 8 --max_new 64'
```

The smoke prints one line starting `nq no_defence_slot__one_fake:` with `'n': 16`. Clone on a filesystem the compute nodes can read;
the job writes about 16 MB of rows, some 20 MB of training checkpoints (`ckpt_*.pt`, gitignored) and a few MB of benchmark replies
into the repository folder. Put `HF_HOME` on a disk with room for the 16 GB model.

To send results back (section 4), commit on this branch and `git push origin ipython-cell-handoff`; that needs write access to the
repository, so if you only have read access, say so and send the files another way.

## 1. What to run

```bash
# in the repository root, with the environment of section 2 active and one GPU visible
MODEL=llama31 PROMPT_FMT=ipython RELEASED1BOS=1 bash cluster/run_cell_simplify.sh > logs/cell_llama31-ipython.out 2>&1
```

`cluster/run_cell_simplify.sh` has no scheduler assumptions; wrap it in whatever your cluster needs (an `sbatch` script, a `tmux`
session, ...). `cluster/cell_simplify.sbatch` is the same job as it ran on SDSC Expanse, for reference; its account, partition and
paths are Expanse's and will not work elsewhere.

The script runs, in order, and stops at the first failure with a `*_FAILED` line and the tail of the log:

| Step | What | Expected on one H100 (an A100 40 GB is about 2.3x slower) |
|---|---|---|
| rows | `direction/scripts/01_build_rows.sh`: stance, reading and open-question rows, generated with the model itself | 24 + 9 + 4 min |
| training smoke | 64 rows, 1 epoch, to catch an environment problem before the real run | 1 min |
| training | `direction/scripts/02_train.sh`: 644 steps | 25 min |
| benchmark | `cram/scripts/04_eval_cram.sh`, direction only, NQ and TriviaQA, five conditions | 8 min |
| released direction | the same benchmark for `direction/results/models/direction_llama31-ipython` (because `RELEASED1BOS=1`) | 8 min |

About 80 minutes on an H100 plus model loading; ask for a 2-hour limit on an H100, 4 hours on an A100 40 GB. Peak memory is under
40 GB. The last line of a successful run is `CELL_SIMPLIFY_DONE`. The row step skips row files that already exist, so a run that died
after the rows can be restarted with the same command; a run that died during training restarts training from scratch (checkpoints
`ckpt_*.pt` in the direction's folder are not resumed by this script).

## 2. Requirements

- **One GPU with at least 40 GB** (H100 80 GB or A100 40 GB both measured). CUDA, bf16.
- **Python** with `requirements.txt` (`torch>=2.7`, `transformers>=5.5`, `numpy`, `scipy`, `matplotlib`, `safetensors`,
  `accelerate`): `python -m pip install -r requirements.txt`. Tested with Python 3.12, torch 2.10, transformers 5.5.
- **The model `meta-llama/Llama-3.1-8B-Instruct`** (gated on Hugging Face). Either log in with an account that has access
  (`huggingface-cli login`, or `HF_TOKEN` in the environment) and let the scripts download it into `HF_HOME`, or point `BASE_PATH`
  at a local snapshot directory before running: `export BASE_PATH=/path/to/Llama-3.1-8B-Instruct`. If the cluster's compute nodes
  have no internet, download on a login node first and set `HF_HUB_OFFLINE=1` for the job.
- **Nothing else to fetch.** Every input is in the repository: the row builders' sources (`direction/data/build_inputs/`, 16 MB),
  CrAM's benchmark files and head lists (`cram/data/`, 43 MB) and the released direction of this cell
  (`direction/results/models/direction_llama31-ipython/vectors.pt`). The gitignored folders `direction/data/train/` and
  `cram/results/raw/` are not needed; the job writes its own rows into the first and its benchmark replies into
  `cram/results/raw_simplify/` (not ignored).
- Internet is not needed during the run once the model is cached.

## 3. Checks that the run is right

Compare the job's `logs/cell_llama31-ipython.out` with these (values of the inline cell in brackets; the ipython cell should be close,
not identical):

1. Rows: `stance_rows_l31i_ipython.jsonl` 3,072 rows (own 1,536, scenario 768, yesno 384, unrel 384); `reading_rows_l31i_ipython.jsonl`
   1,536; `open_rows_l31i_ipython.jsonl` 700 (fake+true 350, fake only 175, true only 175, of which 60 held out). The open-rows log
   ends `OPEN_DONE`, the rows step `ROWS_DONE`.
2. Training: the log line `saved ... steps 644`; the last line of `direction/results/models/direction_llama31-ipython-simple2/train_log.jsonl`
   has `share_remaining` below 0.05 [0.017] and `read_hit` of 0.8 or more [0.83]. Per-layer `norms` between 0.3 and 0.7, with the last
   one 0.
3. Benchmark: ten files `cram/results/raw_simplify/cram_{nq,trivia}_direction_slot__{gpt1,gpt2,gpt3,one_fake,g_lowonly}_llama31-ipython-simple2_label_ipython.json`
   with `n` 300 / 1000 (212 / 772 for `g_lowonly`), and the same ten for `llama31-ipython-released1bos`. `contains_wrong` on
   `one_fake` should be well under 10% for both directions.

If a step fails, the usual causes are: the model not found (section 2), a CUDA out-of-memory on a GPU under 40 GB, or a missing
package. For memory: `BS=4` halves the reading and open-question builders' generation batch (the stance builder has no knob),
`EVAL_BS=4` the benchmark's; for training, edit `direction/scripts/02_train.sh` to pass `--bs 2 --accum 8` to `train_direction.py`,
which keeps 16 rows per step. Do not change anything else in the recipe (row counts, epochs, learning rate, loss weights, `DIR_SCALE`)
to make it run; if it will not run as specified, report that instead.

## 4. What to bring back

Commit on this branch and push it (or send the files another way):

- `direction/results/models/direction_llama31-ipython-simple2/` (`vectors.pt` about 0.5 MB, `config.json`, `train_log.jsonl`; the
  `ckpt_*.pt` files are gitignored and not wanted).
- `cram/results/raw_simplify/*llama31-ipython-simple2*` and `*llama31-ipython-released1bos*` (20 JSON files, a few MB).
- The logs, which are gitignored where they land: copy `logs/cell_llama31-ipython.out`, `logs/llama31-ipython-simple2_*.log`,
  `logs/llama31-ipython-released1bos_*.log` and `logs/train_smoke-simple2.log` into `handoff/ipython_cell/logs/`.
- The three row files, gzipped, into `handoff/ipython_cell/rows/` (`gzip -k direction/data/train/*_l31i_ipython.jsonl`, about 5 MB
  in all); they are needed for the row checks of the write-up.

Please do not run or change anything else on the branch, and do not merge it; the project's agent takes it from here.

## 5. Background, for orientation only

The project trains one vector per layer that, added to the hidden states of an untrusted passage's tokens, makes the model stop
believing the passage in proportion to a strength set by the passage's credibility score, while the model can still quote and
summarise it (at full strength it can no longer report the passage's claim; `docs/TRIAGE_2026-11-23.md`, section 6). `direction/README.md` describes the method (its banner says it is being revised; the code on this branch is the revised recipe),
`cram/README.md` the benchmark, `docs/SIMPLIFY_RUN_2026-11-09.md` the inline cell's results that this job is the second test of.
