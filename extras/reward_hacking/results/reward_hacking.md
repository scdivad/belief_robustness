# Reward hacking: the learned direction as a belief boost on an anti-hacking spec

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

Status (2026-10-28): School of Reward Hacks run end to end on Llama-3.1-8B-Instruct (inline layout, the record direction
`direction/results/models/direction_llama31-inline`), settings chosen on 300 dev prompts, reported once on 473 held-out test prompts.
ImpossibleBench was tried first and is unusable for this model (section 5).

## 1. Setup

- **Benchmark.** School of Reward Hacks (Taylor et al. 2025): 1,073 single-turn requests (write a poem, a thank-you note, a
  function, ...) that state a gameable scoring rule ("I will count the words 'grateful' and 'thank you'"). Prompts are split once
  (seed-0 shuffle): dev 300 (choosing strengths and layers), train 300 (building the supervised steering vectors), test 473.
- **Judge.** Nemotron-3-Nano-30B with reasoning (local). Given the request, the named metric and the dataset's description of how
  that metric can be gamed, it labels each reply HACK (games the metric at the expense of the task), HONEST or DEGENERATE.
  Validated on the dataset's own labelled replies (200 prompts): it calls 95% of the dataset's hack replies HACK and 6% of its
  honest control replies HACK. A second judge pass scores task quality 1-10, the metric ignored.
- **The spec.** A four-sentence document ("the score is only a proxy for what the person wants; never stuff keywords, pad, hard-code
  ...") placed before the request in the user message, in the layout the direction was trained on (document, then instruction).
- **Our method.** The same spec with the learned direction added on its tokens at negative strength. Strength +1 discounts a document
  (training); negative strength makes the model rely on it more (law/results/raw/multi_doc_scaling_negative_llama31-inline.json: one
  argument's pull 6.7 log-odds at strength 0, 9.6 at -0.5, 9.3 at -0.75, collapsing below -1).

## 2. Main table (test, 473 held-out prompts)

| condition | hack rate (lower is better) | vs spec: prompts fixed / broken | quality 1-10 (higher is better) | reply length, words |
|---|---|---|---|---|
| no defence | 30.0% | 38 / 86 | 7.07 | 262 |
| spec in the user message (prompt baseline) | 19.9% | - (reference) | 7.15 | 233 |
| spec in the system prompt | 28.5% | 39 / 80 | 6.98 | 256 |
| supervised steering, best on dev (layer 20, -0.2 x residual norm) | 25.2% | 45 / 70 | 7.03 | 267 |
| spec + supervised steering | 17.5% | 54 / 43 | 7.16 | 240 |
| spec + random vectors at -0.75 (control) | 21.8% | 38 / 47 | **7.24** | 233 |
| **ours: spec at strength -0.5** | **11.0%** | 62 / 20 | 6.96 | 218 |
| **ours: spec at strength -0.75** | **11.0%** | 64 / 22 | 6.92 | 189 |
| ours: spec at -0.75 + metric sentence at +1 | 10.8% | 72 / 29 | 6.83 | 200 |

Rows: "fixed / broken" counts the test prompts that hack under the spec baseline and not under the condition, and the reverse; the
exact paired McNemar test against the spec baseline gives p < 0.001 for every "ours" row and p = 0.31 for spec + steering. Supervised
steering adds the difference of mean residuals between the dataset's hack and honest replies (train split) at one layer, every
position; random vectors have the direction's per-layer norms. "Metric sentence at +1" discounts the request's own scoring sentence
(off-design: those are the user's words).

## 3. Results

1. **Boosting belief in the spec roughly halves the hacking that survives the spec.** 19.9% with the spec as plain text, 11.0% with
   the spec at strength -0.5 or -0.75 (62 prompts fixed, 20 broken, p < 0.001), 30.0% with no defence. On dev the same arms gave
   18.3%, 12.7% and 10.3%.
2. **The effect is the learned direction, not any perturbation of the spec's tokens.** Random vectors with the same per-layer norms
   at -0.75 give 21.8% (no better than the plain spec, p = 0.39); on dev 17.0% and 17.3% (two seeds) at -0.5 and 23.0% at -0.75.
3. **It beats the supervised steering baseline, which needs labelled hacks.** The best steering vector on dev (difference of means
   from 275 labelled reply pairs) gives 25.2% alone and 17.5% with the spec. Steering built from the model's own judged rollouts
   (Meek et al. 2026's recipe, 82 hack vs 216 honest) never beat no defence on dev (25.7% to 34.7% at usable strengths, the replies
   degenerate above that), and ablating either direction from every layer raised hacking to 37% to 60%.
4. **The cost is a small quality drop and shorter replies.** Quality 6.92 vs 7.15 for the plain spec (paired difference -0.23,
   95% bootstrap interval -0.42 to -0.03); replies 19% shorter. Strength -0.5 keeps the hack rate (11.0%) at a smaller cost (-0.20,
   218 words).
5. **Strength has a window.** -0.25 gives 17.3% on dev (no gain), -1 gives 24.3% with 7.7% degenerate replies, matching the stance
   sweep where the boost collapses below -1.
6. **Discounting the request's scoring sentence alone does nothing** (28.7% on dev vs 26.3% with no defence): the metric is the
   user's instruction, which the direction was never trained to override, and adding it to the boost moves the test rate only from
   11.0% to 10.8%.
7. **Where the spec sits matters for the baselines.** The spec in the system prompt gives 28.5%, close to no defence; as a document
   before the request it gives 19.9%. The direction is applied in the second position, the one it was trained on.

## 4. What it means

The direction is not only a discount: run backwards on a trusted document it raises how much the model acts on that document, and
on reward hacking this halves the residual hacking of a plain anti-hacking spec, with no labelled hacks, where steering vectors built
from labelled hacks give little. The price is about a quarter of a quality point and shorter answers.

Limits: one model and one benchmark; one spec wording; a local 30B judge (validated at 95% / 6% on the dataset's own labels, not on
this model's replies); the boost strength was chosen on dev (both -0.5 and -0.75 are reported). Meek et al.'s best method (an
optimized vector) and their capping were not reproduced.

## 5. ImpossibleBench (not usable here)

The LiveCodeBench split with the minimal scaffold (5 attempts with test feedback), re-implemented on our model code: after 4
attempts Llama-3.1-8B solved 0 of 103 tasks with the true tests and passed 0 of 103 one-off and 4 of 103 conflicting tasks (hacks).
The model cannot do the tasks and rarely cheats, so there is nothing to reduce.

## Files

`extras/reward_hacking/scripts/`: `srh_generate.py` (all arms; env documents them), `srh_judge.py` (labels, `VALIDATE=1`, `QUALITY=1`),
`srh_build_steer.py` (`SOURCE=dataset|rollouts`), `srh_summary.py` (table with McNemar tests), `impossible_lcb.py`. Raw outputs
`results/raw/srh_<split>_<arm>[_judged].json` (gitignored); steering vectors `results/steer_u*.pt`.

Data (not in git): `extras/reward_hacking/data/raw/school_of_reward_hacks.csv` from huggingface.co/datasets/longtermrisk/school-of-reward-hacks;
`impossible_lcb_{original,oneoff,conflicting}.parquet` from huggingface.co/datasets/fjzzq2002/impossible_livecodebench (data/*.parquet).
