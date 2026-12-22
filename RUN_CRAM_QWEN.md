# Job to run: CrAM against the simple3 direction on NQ and TriviaQA, Qwen3-8B

**Branch:** `cram-qwen-handoff`, based on `simplify-data`. This is the same code as the Llama-3.1 simple3 benchmark cell in
`cram/results/raw_simplify`, except for one fix in CrAM's head selection, described below.

**Model:** Qwen3-8B (`Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`), inline prompt layout, thinking off
(`CHAT_THINK=0`).

**Direction:** the Qwen3-8B simple3 direction, in the branch at `direction/results/models/direction_qwen3_8b-inline-simple3/vectors.pt`.

**Resources:** 2 GPUs.

- **Head selection:** runs in fp32 and needs about 40–50 GB, so an MI210 is enough but a 40 GB A100 is not. About 30–45 minutes per
  dataset, with the two datasets on separate GPUs.
- **Benchmark:** runs in bf16 at about 20 GB. On a Llama A100 it took about 15 minutes for NQ and 40 minutes for TriviaQA, all three
  methods included. Expect a little more for Qwen.
- **Total:** roughly 1.5–2 hours.

## What the job does (`cluster/run_cram_qwen.sh`)

1. **CrAM's head selection for Qwen3-8B** (`cram/scripts/find_heads.py`), on NQ and TriviaQA questions 900–939, one dataset per GPU.
   - The procedure and question set are the ones used for Llama.
   - `CHECK=1` compares the fast layer-loop scores with full forward passes on the first question.
   - **Fix in this branch.** CrAM's code took the wrong answer's token ids as `[0, 1:]`, which assumes the tokenizer adds a BOS token
     first. Llama's does, but Qwen's doesn't, so the first answer token would be dropped. The ids now come from
     `add_special_tokens=False`. Checked on the 40 NQ selection questions: the ids are identical for Llama (40 of 40), and the old code
     dropped a real token for Qwen in 40 of 40.
   - **Head counts.** CrAM's counts are kept: 894 heads for NQ and 506 for TriviaQA. Qwen3-8B has 1,152 heads, against Llama's 1,024.
2. **Smoke test:** 16 NQ questions per method. The job stops if this fails.
3. **Benchmark** (`cram/scripts/04_eval_cram.sh`), run on NQ and TriviaQA in parallel:
   - methods: no defence, CrAM, direction;
   - conditions: gpt1, gpt2, gpt3, one_fake and g_lowonly, plus the scale rows (closed book, true passages only, a low-scored true
     passage removed);
   - questions: NQ 0–299 and TriviaQA 0–999;
   - decoding: 64 new tokens, greedy.

## 1. What to run

```bash
git fetch && git checkout cram-qwen-handoff
BASE_PATH=/path/to/Qwen3-8B-snapshot GPUS="0 1" bash cluster/run_cram_qwen.sh > logs/cram_qwen.out 2>&1
```

Head lists and benchmark files that already exist are skipped, so a rerun resumes.

## 2. Checks before bringing it back

- `logs/cram_qwen.status` ends with `CRAM_QWEN_DONE` and has no `FAILED` line.
- Both `logs/qwen3_8b-inline-simple3_find_heads_{nq,trivia}.log`:
  - print a `CHECK question 0` line with a top-100 overlap of at least 90 of 100;
  - end with `HEADS_DONE`.
- The smoke lines in the status file show nonzero exact match for each method.
- The benchmark lines (`nq ...` and `trivia ...`) are present for every method × condition.

## 3. Files to bring back

- `cram/data/heads/heads_scores_mean_{nq,trivia}_qwen3_8b-inline.json`
- `cram/results/raw_simplify/cram_*_qwen3_8b-inline-simple3_inline.json`: every file
- `logs/cram_qwen.status`, `logs/qwen3_8b-inline-simple3_*.log`
