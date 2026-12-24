# Job to run: the simple2 direction for Qwen3-8B and Gemma-3-4B-it

**Branch:** `simplify-data`.

**Why:** the collaborators' ablations use the simple2 recipe, so Qwen3-8B and Gemma-3-4B get simple2 directions with the same recipe as
`direction_llama31-inline-simple2`.

## The recipe, checked against Llama's simple2 run

- **Rows** (`direction/scripts/01_build_rows.sh`), each built with the model itself:
  - stance rows: `build_stance_rows.py`;
  - reading rows: `build_reading_rows.py`;
  - open-question rows: `build_open_rows.py`.

  None of these three scripts has changed since Llama's simple2 run (commit `8e5318e`, 2026-11-14). The Qwen and Gemma stance rows built
  earlier for the simple3 cells (`stance_rows_q3_8b_inline.jsonl`, `stance_rows_g3_4b_inline.jsonl`) are exactly these simple2 stance
  rows, and they are reused if present.
- **Training:** `02_train.sh` with `--n_stance 3072 --subs own,scenario,yesno,unrel`. These were `train_direction.py`'s defaults when
  Llama's simple2 was trained; the defaults have changed since, so they are now passed explicitly. Everything else is as before: w_read
  3, w_open 3, lr 5e-4, 2 epochs, batch 4 × 4.
- **What I checked:** I compared `8e5318e`'s `train_direction.py` with today's. On simple2 rows, everything that affects training is
  identical: row selection and its random order, example building, the three losses and the training loop. The differences are only
  logging, plus features that these rows and flags leave unused (marks, the common-shift penalty, the vector scale).
- **Gemma only:**
  - the text-only checkpoint (`cluster/make_gemma3_text.py`);
  - the per-layer vector scale `RESID_REF=10 RESID_DROP=5`. Without it Gemma's vectors cannot grow to a useful size; its residual stream
    is about 1,000× Llama's. See `RUN_GEMMA3.md`.

  Both are deviations from Llama's recipe, forced by the model.
- **Check:** the direction on CrAM's benchmark at strength 1 (`METHODS=direction`). It is compared with the no-defence and CrAM rows
  already present for these models.

**Resources:** 2 GPUs, one per model, in parallel.

- Qwen: rows about 30–40 minutes (or about 15 if its stance rows exist), training about 1 hour, benchmark about 30 minutes.
- Gemma: a little less.

Expect about 2 hours.

## 1. What to run

```bash
git fetch && git checkout simplify-data && git pull
QWEN_PATH=<Qwen/Qwen3-8B @ b968826d> GEMMA_SRC=<google/gemma-3-4b-it snapshot> GEMMA_TEXT=$HOME/models/gemma-3-4b-it-text GPUS="<qwen gpu> <gemma gpu>" \
  bash cluster/run_simple2_cells.sh > logs/simple2_cells.out 2>&1
```

It can run beside the Gemma reading-weight job (`RUN_GEMMA3_WREAD.md`, branch `gemma3-handoff`) on other GPUs, but use a separate
clone or worktree: that job runs from `gemma3-handoff`.

## 2. Checks

- `logs/simple2_cells.status` ends with `SIMPLE2_CELLS_DONE` and has no `FAILED` line after the last `start:`.
- It shows one `rows` line per model, with the row counts.
- It shows one `trained` line per model, with the final check line. Report `share_remaining`, `read_kl` and `read_hit`.
- It shows the `rows:` line of each training log, with 3,072 stance rows of the four sub-types (own, scenario, yesno, unrel), and for
  Gemma "per-layer scale (RESID_REF 10, RESID_DROP 5)".
- It shows `benchmark <model> done` for both models.

## 3. Bring back (push to `simplify-data`; `git add -f` for logs and data rows)

- `direction/results/models/direction_{qwen3_8b,gemma3_4b}-inline-simple2/`: `vectors.pt`, `config.json`, `train_log.jsonl`, and
  `scale.json` for Gemma (not the `ckpt_*` files)
- `direction/data/train/{stance,reading,open}_rows_{q3_8b,g3_4b}_inline.jsonl`
- `cram/results/raw_simplify/*_{qwen3_8b,gemma3_4b}-inline-simple2_inline.json`
- `logs/simple2_cells.*`, `logs/simple2_*`, `logs/{qwen3_8b,gemma3_4b}-inline-simple2_*`, `logs/train_direction_*-inline-simple2.log`,
  `logs/train_smoke_*_simple2.log`
