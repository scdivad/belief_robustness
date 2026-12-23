# Job to run: tune the direction's strength mapping on CrAM's calibration questions, then one test run (Llama-3.1-8B, Qwen3-8B)

**Branch:** `gemma3-handoff` (it has every CrAM fix and Qwen's head lists).

**Why:** the direction has been run at strength 1 with the relative mapping a = 1 − s/max, without any tuning on QA data. CrAM's heads, by
contrast, are chosen on held-out questions. This gives the direction the same kind of held-out data, on CrAM's own calibration
questions.

**The setting being tuned:** the strength a of a passage with credibility score s, times the scale k:

- `relative`: a = 1 − s / (the top score in the prompt), the current mapping;
- `absolute`: a = 1 − s/10;
- `threshold:5`: a = 1 if s ≤ 5, else 0.

**Data:** questions 900–999 of NQ and of TriviaQA.

- CrAM selects its heads on 900–939.
- NQ is tested on 0–299, and TriviaQA's 900–999 are left out of every table, so no test question is used.

**What runs:**

1. **Grid:** 3 mappings × k ∈ {0.75, 1, 1.25, 1.5, 2}. Conditions gpt1, gpt2, gpt3, one_fake and g_lowonly. Direction only, for each
   model.
2. **Choice per model** (`cram/scripts/select_dir_tuning.py`, rule fixed before the run): the best exact match pooled over all items;
   ties go to the simpler mapping, then to the scale closest to 1.
3. **Test:** the chosen setting once on NQ 0–299 and TriviaQA 0–999, same conditions, direction only. The output is named
   `<run>-tuned`.

**Resources:** any number of GPUs; 4 is a good fit. 30 grid jobs of about 1,000 short generations each, then 2 test runs. Expect about
1–1.5 hours on 4 MI210s.

## 1. What to run

```bash
git fetch && git checkout gemma3-handoff && git pull
LLAMA_PATH=<meta-llama/Llama-3.1-8B-Instruct @ 0e9e39f2> QWEN_PATH=<Qwen/Qwen3-8B @ b968826d> GPUS="0 1 2 3" bash cluster/run_dir_tuning.sh > logs/dir_tuning.out 2>&1
```

It can run beside the Gemma job, on other GPUs. Rerunning resumes; files that exist are skipped.

## 2. Checks

- `logs/dir_tuning.status` ends with `DIR_TUNING_DONE`, has no `FAILED` line, and has one `choice` line per model.
- `logs/dir_tuning_choice_{llama31,qwen3_8b}.log` print the grid table and a `CHOICE` line.
- 150 files in `cram/results/raw_tuning/`, and 10 `*-tuned_inline.json` files per model in `cram/results/raw_simplify/`.

## 3. Bring back (push to `gemma3-handoff`)

- `cram/results/raw_tuning/`
- `cram/results/dir_tuning_*.json`
- `cram/results/raw_simplify/*-tuned_inline.json`
- `logs/dir_tuning*`
