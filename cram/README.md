# cram: result 1, the direction against CrAM on CrAM's benchmarks

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

CrAM (Deng et al., AAAI 2025) lowers the attention that selected heads pay to low-credibility passages. This part reruns CrAM and the
learned direction on CrAM's own NQ and TriviaQA data (`data/nq_1000_bge.json`, `data/trivia_1000_bge.json`: 1,000 questions each
with the top 4 retrieved true passages, 3 generated fakes and GPT-4 credibility scores) with CrAM's metrics. The write-up with every
table is `results/cram_comparison.md`.

## Steps

- **Step 3, `scripts/03_find_heads.sh`** (`find_heads.py`): CrAM's head selection rerun for the model in the layout it is evaluated
  in, in fp32, on questions 900-939 of each benchmark → `data/heads/heads_scores_mean_<nq|trivia>_<cell>.json` (the four cells'
  lists are included). The paper's cell, Llama-3 inline, uses the authors' released lists (`_llama3.json`, copied to the cell's
  name), so step 3 is a no-op there.
- **Step 4, `scripts/04_eval_cram.sh`** (`cram_eval.py`): no defence, CrAM and the direction in every condition (CrAM's GPT scores
  with 1 to 3 fakes, ideal scores with one fake, a low-scored true passage), plus the scale rows (closed book, the true passages
  alone). 64 new tokens, greedy. NQ 0-299, TriviaQA 0-999. Outputs `results/raw/cram_<benchmark>_<condition>_<cell>_<layout>.json`
  (one record per question; not in the repository, about 20 MB per cell).
- **Tables**: `HEADS_HOLDOUT=1 python scripts/paper_tables.py` (CrAM's exact match and F1 in their table layout, all cells),
  `RUN_NAME=<cell> HEADS_HOLDOUT=1 python scripts/summarize_cram.py` (the secondary measures: fakes' effect left, accuracy
  recovered, help kept from a low-scored true passage), `RUN_NAME=<cell> HEADS_HOLDOUT=1 python scripts/sign_tests.py` (paired
  sign tests), `scripts/paper_metrics.py` (one row per cell and method). `HEADS_HOLDOUT=1` leaves TriviaQA 900-999, where the heads
  were selected, out of the tables.

## Layouts

`SLOT_FMT` in `cram_eval.py`: `inline` is CrAM's prompt (all passages as `Passage-i:` lines in one user message); `label_ipython`
puts the instruction and question in the user message and each passage in its own `ipython` tool result (Llama-3.1's format for
retrieved text); `label_onebox` is ASIDE's layout (extras/aside). `env.sh` picks the layout that matches the direction's training
format (`CRAM_LAYOUT`).
