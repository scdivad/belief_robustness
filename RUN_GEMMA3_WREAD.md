# Job to run: Gemma-3-4B, the direction's reading weight chosen on validation data

**Branch:** `gemma3-handoff`.

**Why:** on Gemma the robust-scale direction still costs reading. Its training reading KL is 0.24, against Llama's 0.07. In the recall test
it copies the name exactly 83% of the time against 89–98% for the attention baselines, and gets the surname right 40% of the time against
72–81%. A higher reading weight is the obvious lever. The choice is made on validation data only.

**Candidates:** `w_read` 3 (the existing `direction_gemma3_4b-inline-simple3`), 6 and 12. Everything else is unchanged: the robust scale
`RESID_REF=10 RESID_DROP=5`, the rows, and the 844 steps.

**Validation**, per candidate:

- **QA:** the mapping × scale grid on CrAM's calibration questions, 900–999 of NQ and TriviaQA (as in `RUN_DIR_TUNING.md`). This gives
  each candidate its best setting and its pooled exact match.
- **Recall:** the Follow-up B sweep and the strict readability tests. Only the **dev people** enter the choice: exact copy and surname, at
  the first strength whose dev recall above guess falls under 10 points.

**Rule** (`cram/scripts/select_gemma_wread.py`, fixed before the run): the highest QA validation exact match. Candidates within 1 point of
it are ranked by dev readability. The script reads no test numbers.

**Test:** only for the chosen candidate, the CrAM benchmark direction rows with its chosen setting. These are saved as
`*-tuned_inline.json`. Its recall test numbers come from its sweep; I evaluate those locally.

**Resources:** 4 MI210s (3 are used). Two trainings of about 1 hour each run in parallel, then about 1 hour of validation per candidate,
then the test runs. Expect about 2.5–3 hours.

## 1. What to run

```bash
git fetch && git checkout gemma3-handoff && git pull
GEMMA_SRC=<google/gemma-3-4b-it snapshot> GEMMA_TEXT=$HOME/models/gemma-3-4b-it-text GPUS="0 1 2 3" bash cluster/run_gemma3_wread.sh > logs/gemma3_wread.out 2>&1
```

The run resumes: anything already present is skipped.

## 2. Checks

- `logs/gemma3_wread.status` ends with `WREAD_DONE` and has no `FAILED` line.
- It has a `trained w_read 6` and a `trained w_read 12` line, each with the final check (report `share_remaining` and `read_kl`).
- It has three `QA validation done` lines, the candidate table, and a `chosen:` line.
- `logs/train_direction_gemma3_4b-inline-simple3-wr{6,12}.log` print "per-layer scale (RESID_REF 10, RESID_DROP 5)".

## 3. Bring back (push to `gemma3-handoff`; use `git add -f` for the logs, which are gitignored)

- `direction/results/models/direction_gemma3_4b-inline-simple3-wr{6,12}/`: `vectors.pt`, `config.json`, `scale.json` and
  `train_log.jsonl` (not the `ckpt_*` files)
- `cram/results/raw_tuning/*gemma3_4b*`, `cram/results/dir_tuning_gemma3_4b*.json` and `cram/results/gemma_wread_choice.json`
- `cram/results/raw_simplify/*gemma3_4b-inline-simple3*-tuned_inline.json`
- `extras/pii/main/recall/results/raw/exp_pii_recall3_gemma3_4b-simple3-wB-wr{6,12}.json` and
  `extras/pii/main/attn/results/raw/exp_pii_read_strict_gemma3_4b-direction-wr{6,12}.json`
- `logs/gemma3_wread*`, `logs/train_direction_gemma3_4b-inline-simple3-wr*.log`
