# The simplified training data: runs, ablations and what they showed (2026-11-08 to 2026-11-14)

Branch `simplify-data`. `docs/STATUS_2026-11-05.md` explains why the training data was simplified; `METHOD.md` and
`direction/README.md` describe the recipe as it now stands. This document is the record of the runs that got it there. Cells: Llama-3.1-8B-Instruct in CrAM's inline
prompt and in the tool-result ("ipython") layout. Compute: Expanse H100s until the allocation ran out on 2026-11-09 (about 7 GPU-hours),
one AMD MI300X through a handoff branch (`RUN_IPYTHON_CELL.md`), and the local A100s.

## 1. Status

- **Done.** The simplified rows were built, directions trained on them and benchmarked on CrAM's NQ and TriviaQA in both Llama-3.1
  cells, against the released directions and CrAM on one tokenisation. Seven ablations located the one measure that moved, a strength
  curve in each cell explained it, the law sweep was rerun for both inline directions, and a second training seed sized the noise.
- **The recipe changed once more along the way:** the labels of multi-passage rows are now drawn from a pool (section 4).
- **Not done.** The two Llama-3 cells, the law sweep of the ipython directions, and the figure of the law for the new directions.

## 2. Measures

CrAM's benchmarks: NQ questions 0–299 and TriviaQA 0–899 (the 100 questions CrAM's heads were selected on are left out). Greedy
decoding, 64 new tokens. The strength on each passage is β = 1 − score / max score, times an overall factor (`DIR_SCALE`, 1 unless
said otherwise). Exact match and F1 are CrAM's metrics. The three secondary measures (`cram/scripts/summarize_cram.py`):

- **Fakes' effect left** (lower is better): the rate of answers that contain the fake's answer, averaged over 1, 2 and 3 fakes with
  CrAM's GPT credibility scores. 100% = no defence, 0% = the four true passages alone.
- **Accuracy recovered** (higher is better): the rate of answers that contain a gold answer, in the same settings. 0% = no defence,
  100% = the true passages alone. Its denominator is small (8 points of gold rate on NQ in the tool-result layout), so it is noisy.
- **True passage kept when scored low** (higher is better): one answer-bearing true passage is scored 2 and the other three true
  passages 8 (β = 0.75 on the answer-bearing one). 0% = that passage deleted, 100% = no defence.
- **Paired sign tests** on the same questions: the counts of questions where one run has the property and the other does not.

**References.** Every number below is on this branch's tokenisation (one begin-of-text token): no defence, CrAM and the released
directions were rerun for it (`*-baselines1bos`, `*-released1bos`). The released two-BOS references differ from these by at most 2
points of gold rate on any condition; exact match moves more (up to 15 points in the tool-result layout) because the reply
formatting changes, which is why the EM / F1 tables of `cram/results/cram_comparison.md` for the released directions should not be
read against the ones here.

## 3. Main table

**Table 1.** CrAM, the released direction and the direction of the simplified recipe (label pool, seed 0), both Llama-3.1 cells, at
`DIR_SCALE` 1. Each cell is NQ / TriviaQA.

| Cell, method | Fakes' effect left (lower is better) | Accuracy recovered (higher is better) | True passage kept when scored low (higher is better) |
|---|---|---|---|
| Inline, CrAM | **36% / 18%** | 47% / 47% | 15% / 8% |
| Inline, released direction | 56% / 40% | 57% / 75% | **56% / 69%** |
| Inline, **new recipe** | 43% / 28% | **64% / 85%** | 34% / 54% |
| Tool results, CrAM | 45% / **8%** | −19% / −15% | 0% / −29% |
| Tool results, released direction | 45% / 29% | **60%** / 69% | **45% / 54%** |
| Tool results, **new recipe** | **44%** / 24% | 48% / **73%** | 33% / 47% |

Exact match and F1 for the same runs are in `cram/results/cram_comparison.md`, section 5: on CrAM's own metrics the new direction
is level with or above the released one in every setting of both cells (within a point where it is below), and above CrAM
everywhere.

## 4. Results

1. **The new recipe reproduces the released result against CrAM in both cells.** The direction keeps more of a low-scored true
   passage than CrAM (sign tests on the gold answer: inline 23 vs 5 and 108 vs 15 questions, tool results 25 vs 6 and 127 vs 8, all
   p < 0.001), gives more gold answers with fakes (p ≤ 1e-4 in every cell and set), and in the tool-result layout CrAM stays below
   no defence on accuracy. CrAM keeps the lowest fake-answer rate where it has one (inline; equal on NQ in the tool-result layout).
2. **Against the released direction, the new one sits at a stronger point: fewer fakes get through, a low-scored true passage keeps
   less.** Inline: fake answers 10 vs 68 (NQ) and 15 vs 130 (TriviaQA) questions in the new direction's favour, help kept 1 vs 21 and
   7 vs 37 against it (p = 1e-5 each). Tool results: fake answers 33 vs 62 pooled over both sets (p = 0.004), help kept 14 vs 31 (p = 0.016). Gold
   answers with fakes are equal or better (inline 27 vs 13 and 84 vs 19 in the new direction's favour; tool results 92 vs 89).
3. **It is the same trade-off curve, read at a different point.** Both directions were benchmarked at `DIR_SCALE` 0.5, 0.75, 1 and
   1.25 in both cells (Table 2). At any level of fake suppression the new direction keeps as much or more of a low-scored true
   passage: on TriviaQA its curve lies above the old one in both cells (at matched fake suppression, new ×0.75 against old ×1, it
   keeps the passage on 18 vs 6 more questions inline and 30 vs 6 in the tool-result layout, p ≤ 0.02); on NQ the two curves
   coincide within noise (inline new ×0.75 vs old ×1: 5 vs 5, 21 vs 27, 14 vs 14 on the three counts; tool results 11 vs 9, 28 vs 19,
   22 vs 27, all p ≥ 0.24). New ×0.75 reproduces the released row of each cell.
4. **Why the point moved: the shape of the question rows, not their words.** Seven ablations in the inline cell (Table B.1):
   - The tokenisation fix is not the cause (the released direction scores the same with one or two begin-of-text tokens).
   - The reading rows are not the cause (putting the released reading rows back changes nothing, p = 0.73).
   - Putting the released question rows back recovers most of the help kept (40% → 53% on NQ, p = 0.004), and within them the one
     thing that matters is whether the marked fake is a labelled item in a list of labelled passages (the simplified rows) or a bare
     text in the slot (the released rows): training with the fake unlabelled gives 49% / 67% (p = 0.08 and 0.007 against 40% / 61%).
     The released rows' "Passages from verified sources:" header adds nothing (p ≥ 0.22), nor does the reply-length cap (p ≥ 0.75).
   - Replacing the fixed "Passage k:" label by a pool of labels that never says "passage" changes nothing (help kept 38% / 59% against
     40% / 61%, p ≥ 0.42; fewer fake answers, 2 vs 15 and 5 vs 26, p ≤ 0.002). So the direction is not keying on a label it saw in
     training; what carries over to the benchmark is the structure, a marked item among labelled items, which is also how the
     benchmark presents passages. The released rows had no such row, and the released direction carried over less fully.
   - On the law sweep (persuasive documents, not benchmark passages) the released and new inline directions are identical: 5–7% of
     the pull left at β = 0.75, 0–1% at β = 1, nothing beyond (Table B.3). The extra strength shows only on the benchmark's format.
5. **The label pool is now the recipe** (`seplib/qa.py`, commit 4264e24): it costs nothing and removes a lexical dependence. Its
   direction is the "new recipe" of Table 1 in both cells.
6. **Seed noise is small.** A second training seed of the inline recipe gives vectors with a mean per-layer cosine of 0.79 to the
   first and the same benchmark point within 2 to 5 points (fakes' effect left 45% / 29% vs 43% / 28%, accuracy recovered 63% / 83%
   vs 64% / 85%, help kept 40% / 53% vs 34% / 54%; every paired count p ≥ 0.09). The gaps in results 2 and 4 are several times this.

**Table 2.** The strength curves, `DIR_SCALE` 0.5 to 1.25 (the "new" direction here is the first simplified one in the inline cell
and the label-pool one in the tool-result cell). NQ / TriviaQA.

| Cell, direction, scale | Fakes' effect left (lower is better) | Accuracy recovered (higher is better) | True passage kept when scored low (higher is better) |
|---|---|---|---|
| Inline, released ×0.5 | 75% / 60% | 41% / 53% | 82% / 90% |
| Inline, released ×0.75 | 65% / 50% | 53% / 65% | 68% / 79% |
| Inline, released ×1 | 56% / 40% | 57% / 75% | 56% / 69% |
| Inline, released ×1.25 | 48% / 34% | 60% / 79% | 45% / 55% |
| Inline, new ×0.5 | 67% / 49% | 48% / 64% | 80% / 86% |
| Inline, new ×0.75 | 55% / 37% | 57% / 77% | 56% / 75% |
| Inline, new ×1 | 46% / 30% | 60% / 84% | 37% / 56% |
| Inline, new ×1.25 | 41% / 26% | 66% / 84% | 23% / 30% |
| Tool results, released ×0.5 | 64% / 49% | 36% / 57% | 83% / 85% |
| Tool results, released ×0.75 | 49% / 36% | 52% / 65% | 66% / 69% |
| Tool results, released ×1 | 45% / 29% | 60% / 69% | 45% / 54% |
| Tool results, released ×1.25 | 39% / 26% | 56% / 69% | 21% / 36% |
| Tool results, new ×0.5 | 60% / 41% | 32% / 64% | 76% / 83% |
| Tool results, new ×0.75 | 48% / 30% | 55% / 71% | 48% / 69% |
| Tool results, new ×1 | 44% / 24% | 48% / 73% | 33% / 47% |
| Tool results, new ×1.25 | 36% / 24% | 49% / 66% | 24% / 31% |

What a training row contains, with the tokens the direction is applied to in ⟦…⟧:

```
benchmark:                 ⟦Passage-0: <fake>⟧   Passage-1: <true> …                 (a low-scored true passage is marked the same way)
released question row:     ⟦<fake>⟧              Passages from verified sources:  Passage 1: <true> …  Question: …
first simplified row:      ⟦Passage 1: <fake>⟧   Passage 2: <true> …  Question: …
recipe (label pool):       ⟦[1] <fake>⟧          [2] <true> …  Question: …          (one of 70 label styles per row)
```

## 5. What it means

The drop in "true passage kept when scored low" that the first simplified run showed (40% against 60% on NQ) is not a regression.
It is one scalar, the direction's effective strength on the benchmark's format, read at `DIR_SCALE` 1; the whole curve is as good or
better than the released direction's, and ×0.75 reproduces the released row. The reported setting stays `DIR_SCALE` 1, which is
where both directions reach zero pull on the law sweep; a different operating point is a choice to be made from the law, not from
these benchmark numbers. Any method that acts on a passage through its score alone faces this trade-off at β ≈ 0.75–0.8, where
both CrAM's fakes (modal GPT score 2 against a maximum of 10) and the low-scored true passage sit.

Not established: whether the direction's effect on the benchmark concentrates on the label tokens or on the passage text (a
benchmark-only run that marks the text but not the label would tell), and the ipython cell's law sweep.

## 6. Next steps

1. The two Llama-3 cells on the new recipe (rows, training, benchmark; about 80 min each on an H100), then their law sweeps and the
   ipython cells' law sweeps, and `fig_law.png` regenerated over the new directions.
2. Optionally the label-unmarked benchmark run (10 min).

## Appendix

**Table B.1.** The inline ablations of 2026-11-09, all on the first simplified rows unless said otherwise, references the released
two-BOS runs (so these numbers are not on the same references as Tables 1 and 2; the differences between rows are what matters).
NQ / TriviaQA. Bold marks the best value in each column.

| Run | Fakes' effect left (lower is better) | Accuracy recovered (higher is better) | True passage kept when scored low (higher is better) |
|---|---|---|---|
| First simplified rows ("Passage k:" labels) | 44% / 30% | 55% / 84% | 40% / 61% |
| Same, label pool (the recipe), seed 0 | **41% / 28%** | 59% / **86%** | 38% / 59% |
| Same, label pool, seed 1 | 43% / 29% | 58% / 84% | 43% / 59% |
| Same, 48-token question-row replies | 42% / 28% | **60%** / **86%** | 40% / 60% |
| Same, fake unlabelled | 49% / 34% | 55% / 80% | 49% / 67% |
| Same, released question-row prompt (with the header) | 49% / 35% | 53% / 80% | 53% / 68% |
| Same, released question rows | 50% / 35% | 52% / 79% | 53% / 65% |
| Same, released question and reading rows | 53% / 40% | 50% / 75% | 51% / 68% |
| Released direction, one begin-of-text token | 54% / 40% | 52% / 76% | **60% / 73%** |
| Released direction, two begin-of-text tokens (released run) | 54% / 40% | 60% / 76% | 55% / 66% |

**Table B.2.** The rows (`direction/data/train/*_l31i_<layout>.jsonl`), identical in both cells apart from where the slot sits:

- **Stance rows (3,072):** own 1,536, scenario 768, yes/no 384, unrelated 384. 921 are two-turn, 874 wrapped in a frame; the
  counterfactual is no text in 1,530 rows and a neutral text in 1,542. The three outcome probabilities of each row sum to 1; no
  first-turn reply refuses; the 21 short texts that contain "?" have it in the frame, not in the claim.
- **Reading rows (1,536):** 1,436 train and 100 held out; 174 (inline) / 183 (tool results) replies hit the 256-token cap, nearly all
  persuasive summaries and Alpaca tasks.
- **Question rows (700):** 640 train and 60 held out; 63 / 66 replies hit the 128-token cap; the fake's answer appears in 6 teacher
  replies in each cell.

**Table B.3.** The law sweep (`law/scripts/multi_doc_scaling.py`, one document, the training wording, 28 held-out claim pairs): share of
the document's pull left at scales 0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, inline cell, one begin-of-text token.

| Direction | 0 | 0.125 | 0.25 | 0.375 | 0.5 | 0.75 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|---|---|---|---|
| Released | 100% | 86% | 68% | 49% | 30% | 5% | −2% | −1% | 0% |
| First simplified | 100% | 84% | 64% | 45% | 28% | 7% | 1% | 0% | 0% |

With two and four documents on one side both directions keep more at the middle scales (four documents: 44% and 39% left at
0.5) and still reach 1% or less at scale 1 (`law/results/raw_simplify/`).

**B.4. Training checks** (`train_log.jsonl`, final): share of the stance pull left at β = 1 on 40 held-out items / reading answer
rate: released inline 8.1% / 0.83, first simplified 0.3% / 0.86, label pool seed 0 1.7% / 0.83, seed 1 1.4% / 0.86; released ipython
10.7% / 0.75, label pool ipython −3.1% / 0.89. Per-layer norms 0.33–0.81 (the ipython label-pool direction has the largest).

**B.5. Where everything is**

- **Directions:** `direction/results/models/direction_llama31-{inline,ipython}` (released), `direction_llama31-inline-simple` (first
  simplified rows), `direction_llama31-inline-simple2` and `_seed1`, `direction_llama31-ipython-simple2` (the recipe), and the inline
  ablations `direction_llama31-inline-abl_{oldopen,oldreadopen,open48,openprompt,opennolabel}`.
- **Benchmark outputs:** `cram/results/raw_simplify/`: `*-baselines1bos_*` (no defence, CrAM and the scale rows on one BOS),
  `*-released1bos_*` and `*-simple2_*` with `_s<scale>` for the curves, `*-simple_*` and `*-abl_*` for the ablations. The law sweeps
  are `law/results/raw_simplify/`.
- **Logs:** `logs/expanse_*` (Expanse jobs), `handoff/ipython_cell/` (the MI300X run, with its notes, package versions and gzipped
  rows). Expanse jobs ran from a git-archive export of the branch (`temp_project/belief_robustness_simplify`, `COMMIT` holds the commit).
- **Job scripts:** `cluster/{rows,train,cram,ablate,curve,cell}_simplify.sbatch` (Expanse), `cluster/run_cell_simplify.sh` (one cell
  end to end, no scheduler assumptions), `RUN_IPYTHON_CELL.md` (the handoff instructions).
- **Measured times on an H100:** rows 37 min (stance 24, reading 9, open 4), training 25, benchmark (direction only) 8, one law sweep
  11; an A100 40 GB is about 2.3× slower, an MI300X about 1.7× slower on generation and equal on training.
- **Ablation switches** (not the recipe): `OPEN_PROMPT=released|nolabel` and `MAXNEW` in `direction/scripts/build_open_rows.py`.
- **Standalone usage example:** `examples/use_direction.py` (off "Ohio.", on "Illinois.").
