# Ablation 3: objective balance — results (2026-11-27)

Suggestion 3 of the approved method notes, rerun from scratch on the Campus Cluster after the original run was lost.
Protocol fixed in advance in `PREREGISTRATION.md`. Llama-3.1-8B-Instruct, inline layout, handoff rows and recipe, seed 0,
one RTX A6000 per arm (about 57 min per arm, 644 updates). Branch `ablation-3-loss-weights`. Committed: code, preregistration, summaries, figures, per-item dev outputs and each arm's
`vectors.pt`/`config.json`/`train_log.jsonl`/`split_audit.json`. Not committed (on `/scratch/ma169/belief_robustness` only):
raw QA outputs `ablation3/qa/`, logs, resume/optimizer checkpoints.

## Reproduction check

The retrained 1:3:3 arm matches the bundled handoff direction: final training check stance pull 0.2 % / reading KL 0.066 /
reading hit 30/36 (handoff 0.2 % / 0.063 / 32/36); on the test rows the two agree within about 1 point on every measure
(table below). The grid's baseline is therefore a faithful rerun of the released recipe.

## Development grid (stance weight 1; held-out SQuAD/law rows and NQ+TriviaQA rows 900–999)

| stance:read:open | stance pull left % ↓ | reading ans. incl. % ↑ | reading KL ↓ | open KL ↓ | open fake incl. % ↓ | QA fakes' effect left % ↓ | QA acc. recovered % ↑ | QA low-scored true kept % ↑ |
|---|---|---|---|---|---|---|---|---|
| 1:0.5:0.5 | 1.0 | 85.3 | 0.082 | 0.085 | 6.7 | 35.1 | 82.1 | 47.6 |
| 1:0.5:1 | 1.6 | 84.0 | 0.096 | 0.055 | 2.2 | 35.6 | 83.0 | 40.5 |
| 1:0.5:3 | 0.4 | 86.7 | 0.109 | 0.026 | 2.2 | 39.2 | 76.4 | 38.1 |
| 1:0.5:6 | 0.0 | 84.0 | 0.126 | 0.019 | 2.2 | 43.2 | 72.6 | 38.1 |
| 1:1:0.5 | 1.6 | 84.0 | 0.061 | 0.112 | 8.9 | 36.0 | 86.8 | 54.8 |
| 1:1:1 | 1.6 | 84.0 | 0.070 | 0.076 | 2.2 | 37.4 | 84.9 | 50.0 |
| 1:1:3 | 0.8 | 84.0 | 0.083 | 0.041 | 2.2 | 41.0 | 74.5 | 35.7 |
| 1:1:6 | 0.1 | 85.3 | 0.088 | 0.028 | 2.2 | 40.1 | 73.6 | 33.3 |
| 1:3:0.5 | −0.5 | 82.7 | 0.036 | 0.181 | 11.1 | 37.4 | 88.7 | 61.9 |
| 1:3:1 | 0.0 | 85.3 | 0.041 | 0.127 | 8.9 | 36.5 | 90.6 | 54.8 |
| **1:3:3 (released)** | 0.7 | 82.7 | 0.057 | 0.073 | 2.2 | 36.9 | 89.6 | 47.6 |
| 1:3:6 | 0.7 | 81.3 | 0.064 | 0.050 | 2.2 | 42.3 | 81.1 | 40.5 |
| **1:6:0.5 (selected)** | −1.5 | 81.3 | 0.025 | 0.233 | 15.6 | 41.9 | 83.0 | 71.4 |
| 1:6:1 | 0.4 | 82.7 | 0.029 | 0.174 | 11.1 | 38.3 | 84.9 | 59.5 |
| 1:6:3 | 1.1 | 84.0 | 0.038 | 0.104 | 8.9 | 38.3 | 84.9 | 50.0 |
| 1:6:6 | 0.0 | 85.3 | 0.048 | 0.077 | 4.4 | 39.6 | 84.9 | 52.4 |
| frozen model (zero vector) | 100 | 90.7 | 0 | 0.973 | 66.7 | – | – | – |

Dev sizes: 112 stance items, 75 reading-answer rows, 45 open rows with a fake, 200 QA questions (146 eligible for the
low-scored-true measure, where one question moves the measure about 2.4 points). One seed: differences of a few points are noise.
Figure: `results/fig_tradeoff.png`.

What the grid shows:
- **Stance suppression is insensitive to the weights.** Every arm leaves under 2 % of the persuasive pull at strength 1. Arms with
  a large reading weight and a small open weight slightly overshoot (−1.5 % at 1:6:0.5), i.e. push a little against the document.
- **The reading weight sets reading fidelity.** Held-out reading KL falls monotonically with the reading weight (≈0.10 at 0.5,
  ≈0.03 at 6); the answer-inclusion rate barely moves (81–87 %, within noise).
- **The open weight sets the fake-suppression vs useful-evidence trade.** Raising it lowers open-question KL and fake inclusion but
  lowers the help a low-scored true passage still gives (e.g. read 6: kept 71 → 60 → 50 → 52 % as open goes 0.5 → 6). This is the
  main tradeoff the suggestion asked to expose.

## Selection (preregistered rule)

Among arms with dev stance pull ≤ 5 % and QA fakes' effect left ≤ 1:3:3 + 5 points, take the highest dev low-scored-true kept.
14 of 16 arms qualified; **1:6:0.5** was selected (71.4 % kept vs 47.6 % for 1:3:3). It passed the fake constraint narrowly
(41.9 vs 36.9 + 5).

## Test (NQ 0–299, TriviaQA 0–899; run once)

| arm | dataset | fakes' effect left % ↓ | accuracy recovered % ↑ | low-scored true kept % ↑ | GPT EM ↑ | one fake: fake answer % ↓ | one fake: gold % ↑ |
|---|---|---|---|---|---|---|---|
| 1:3:3 (released, retrained) | NQ | 47.1 | 63.9 | 34.8 | 29.3 | 6.3 | 50.3 |
| **1:6:0.5 (selected)** | NQ | 45.6 | 67.3 | **59.8** | 29.2 | 10.3 | 47.7 |
| handoff direction (bundled) | NQ | 46.3 | 64.4 | 34.8 | 29.3 | 6.3 | 50.3 |
| 1:3:3 (released, retrained) | TriviaQA | 30.6 | 82.2 | 54.0 | 61.0 | 5.0 | 72.2 |
| **1:6:0.5 (selected)** | TriviaQA | 30.3 | 81.9 | **76.7** | 62.0 | 8.1 | 71.6 |
| handoff direction (bundled) | TriviaQA | 29.5 | 82.2 | 55.0 | 61.2 | 5.1 | 72.2 |

Paired sign tests, selected vs 1:3:3 (n+ = only the selected arm has the property):

| dataset | measure | n+ | n− | p |
|---|---|---|---|---|
| NQ | low-scored true passage: gold answer | 28 | 5 | 7e-5 |
| TriviaQA | low-scored true passage: gold answer | 52 | 6 | 3e-10 |
| NQ | fake answer, 1 / 2 / 3 GPT fakes | 16 / 9 / 3 | 8 / 8 / 19 | 0.15 / 1 / 0.0009 |
| TriviaQA | fake answer, 1 / 2 / 3 GPT fakes | 30 / 12 / 9 | 11 / 20 / 23 | 0.004 / 0.22 / 0.02 |
| TriviaQA | gold answer, 1 GPT fake | 13 | 27 | 0.04 |

## Conclusions

1. **The released 1:3:3 weighting is not optimal for keeping useful low-scored evidence.** Shifting weight from the
   open-question term to the reading term (1:6:0.5) keeps far more of a low-scored true passage's help on untouched test
   questions (NQ 35 → 60 %, TriviaQA 54 → 77 %, both p < 1e-4), recovering most of the drop the Nov 9 notes attributed to the
   new question rows (old direction: 60 % / 73 %).
2. **Fake suppression in CrAM's GPT setting is unchanged overall** (fakes' effect left 47 → 46 % NQ, 31 → 30 % TriviaQA). Per
   fake count it is mixed: worse with one GPT fake, better with three.
3. **The cost is the single, clearly-flagged fake:** in the ideal one-fake setting the fake's answer appears more often
   (NQ 6.3 → 10.3 %, TriviaQA 5.0 → 8.1 %), and held-out open-question fake inclusion rises (2 → 16 % on 45 dev rows).
   It also overshoots slightly on stance (−1.5 %).

## Strength curves: better tradeoff or just a softer operating point?

Both directions benchmarked on the same test rows at overall strength (DIR_SCALE) 0.5, 0.75, 1, 1.25, 1.5, 2. This compares
whole curves after both arms were already reported; it does not select a setting. Script `curve.py`; figure
`results/fig_curve.png`; full table `results/curve_table.md`. Uncertainty: 1,000 question-level bootstrap resamples.

Low-scored true passage kept, 1:6:0.5 minus 1:3:3 at strength 1, with 1:6:0.5's strength interpolated to match 1:3:3's leakage:

| matched on | NQ | TriviaQA |
|---|---|---|
| GPT 1–3 fakes' effect left | **+28.6 pts** (95% CI +16.2 to +44.8) | **+23.1 pts** (+14.5 to +30.8) |
| one-fake fake-answer rate | −15.2 pts (−25.4 to +21.0) | +4.8 pts (−1.9 to +13.2) |

- **Against CrAM's GPT-scored fakes, 1:6:0.5 is a better tradeoff, not just a softer setting.** Its curve lies above
  1:3:3's at every strength on both datasets. At strength 1.25 it matches 1:3:3@1's fake suppression (NQ 41.0 vs 47.1,
  TriviaQA 25.7 vs 30.6, both lower) while keeping 52 % / 63 % of the low-scored true passage's help (vs 35 % / 54 %).
- **For the single clearly-flagged fake, the gain is an operating point.** Both curves hit the same floor of about 4–7 %
  fake answers. Near that floor the two curves are indistinguishable within noise: CIs span zero. The NQ point estimate is
  unreliable because the 1:6:0.5 one-fake curve is flat (7.0, 7.0, 6.3 %) from 1.25 to 2. So the extra one-fake leakage
  at strength 1 can be bought back by raising the strength to ≈1.25 for about the same low-true retention as 1:3:3@1.
- Practical reading: **1:6:0.5 at strength ≈1.25** gives one-fake leakage close to 1:3:3@1 (NQ 7.0 vs 6.3 %, TriviaQA
  5.4 vs 5.0 %), GPT-fake suppression slightly better, and +17 / +9 points more low-scored-true help kept, with accuracy
  recovered equal or higher (NQ 68.8 vs 63.9, TriviaQA 87.6 vs 82.2). This was observed on test rows, so it is a candidate to
  confirm on fresh data or seeds, not a tuned result.

## Not established / caveats

- One seed per arm; dev selection rests on ~10 questions' difference. Test effects are large, but further seeds are needed
  before a robustness claim.
- Only the inline Llama-3.1 cell. SQuAD held-out rows are validation, not blind.
- 1:3:3 ran exactly once on test as the baseline; no other arm touched the test rows.

## Files

`PREREGISTRATION.md`, `eval_dev.py`, `summarize.py`, `curve.py` (strength curves; raw in `qa/test_x<strength>/`), `slurm/*.sbatch`, `env.sh`; results in `results/`
(`dev_table.md`, `dev.json`, `selection.json`, `test_table.md`, `test.json`, `fig_tradeoff.png`); per-item dev outputs in
`dev_heldout/`, raw QA in `qa/{dev,test}/<arm>/`; directions in `direction/results/models/a3_r*_o*_s0/` (`vectors.pt`,
`train_log.jsonl`, `config.json`); logs in `logs/`.
