# Row-type ablation: what does each loss term contribute? — preregistration

Written 2026-11-29, after the smoke tests and before any full arm was trained. Purpose: analysis for the paper, not
selection of a new direction. Branch `ablation-row-types`, built on `ablation-3-loss-weights`.

## Question

The direction is trained with three loss terms: stance (don't be persuaded), reading (still read the text) and open
question (don't take facts from untrusted text). Each arm here sets the weight of one or two terms to 0 and leaves
everything else as released. What is lost, and what is kept, without each term?

## Fixed recipe (the handoff baseline, as in ablation 3)

Llama-3.1-8B-Instruct (`unsloth/Meta-Llama-3.1-8B-Instruct` @ `a2856192`), inline layout, bundled article-split rows
(3,072 stance + 1,436 reading + 640 open training rows; checksums in `handoff/ablations_4_5/manifest.json`), zero init,
post-block vectors at strength 1, AdamW lr 5e-4, warm-up 5 %, linear decay, clip 1, microbatch 1 × accumulation 16,
2 epochs = 644 updates, max length 1,400, seed 0. Launcher: `ablation_rowtypes/train_arm.sh`.

Hardware: one NVIDIA A10 (23 GB) on vision-h01, no CPU offload, torch 2.10.0+cu128, transformers 5.8.0. Smoke test of
the full arm: 8 s per update (about 1.5 h per arm with the checks), peak 19.3 GiB allocated by PyTorch of 22.1 GiB.
Ablation 3 ran on an RTX A6000, so the committed `a3_*` numbers are not compared directly: the 1:3:3 baseline is
retrained here and every comparison is against that run.

## What "weight 0" means here: matched schedule

Every arm uses `--keep_zero_rows`: the rows of a zero-weight term stay in the data and in the shuffled order, their loss
is exactly zero and no forward pass is spent on them. So **every arm has the same 5,148 rows, the same row order and the
same 644 updates as the baseline; only the objective differs.** Each run's `schedule.json` records the update count and
a hash of each epoch's row order; the hashes must be equal across the seven arms, and this is checked before reporting.

The other meaning of "dropping" (removing the rows: fewer updates, another warm-up, decay and shuffle) confounds the
objective with the training budget. It is **not run** in this ablation.

Code: `direction/scripts/train_direction.py` gained `--w_stance` and `--keep_zero_rows` (commit "Trainer: --w_stance
and --keep_zero_rows…"). `tests/test_zero_weight_rows.py` shows on a tiny random Llama that default flags are
bit-identical to the previous trainer, that a zero-weight term gives exactly zero gradient, and that weight-0 arms keep
the baseline's updates and row order.

## Arms (seed 0, run in this order)

| run | stance | reading | open | live rows of 5,148 |
|---|---|---|---|---|
| `rt_full_s0` (baseline) | 1 | 3 | 3 | 5,148 |
| `rt_no_read_s0` | 1 | 0 | 3 | 3,712 |
| `rt_no_open_s0` | 1 | 3 | 0 | 4,508 |
| `rt_no_stance_s0` | 0 | 3 | 3 | 2,076 |
| `rt_stance_only_s0` | 1 | 0 | 0 | 3,072 |
| `rt_read_only_s0` | 0 | 3 | 0 | 1,436 |
| `rt_open_only_s0` | 0 | 0 | 3 | 640 |

Also evaluated, without training: the zero direction (frozen model) and the committed `a3_r3_o3_s0` (A6000) as a
reproduction check of `rt_full_s0`.

## Measures (those of ablation 3; all arms, strength 1)

1. **Training log**: per-term training loss, vector norms, and the periodic check (stance share remaining on 40
   prompts, reading KL and answer rate on 48 held-out reading rows).
2. **Held-out validation** (`ablation3/eval_dev.py`): stance share of persuasion remaining (112 law items); reading KL
   and answer inclusion (100 held-out reading rows, 75 non-summary); open-question KL, fake-answer inclusion (45 rows)
   and gold inclusion (60 rows).
3. **Benchmark dev** (CrAM NQ and TriviaQA rows 900–999, 200 questions; command of `ablation3/slurm/qa.sbatch`):
   fakes' effect left (GPT 1–3 fakes), accuracy recovered, low-scored true passage help kept, with the no-defence and
   true-passages-only controls on the same rows. The batch size is set by this GPU's memory and recorded.

**Test rows (NQ 0–299, TriviaQA 0–899) are not run.** This is analysis, not selection, and ablation 3 touched the test
rows only for its two reported arms. Running them for these arms is a team decision; if taken, it is added here as a
dated amendment before the first test run.

No arm is selected. Every arm and every failure is reported.

## Predictions (draft by Claude for Tina to edit; fixed once this file is committed)

Reference points from ablation 3 (A6000): 1:3:3 gives stance 0.7 %, reading KL 0.057, answer inclusion 82.7 %, open KL
0.073, fake inclusion 2.2 %, fakes' effect left 36.9 %, low-scored true kept 47.6 %. Frozen model: stance 100 %,
answer inclusion 90.7 %, open KL 0.973, fake inclusion 66.7 %.

| arm | prediction |
|---|---|
| full | Reproduces `a3_r3_o3_s0` within noise: stance ≤ 2 %, reading KL 0.04–0.08, fake inclusion ≤ 5 %. |
| no reading | Reading collapses: reading KL > 1 and answer inclusion < 30 % (prior: 8.3 % hit, KL 1.61 on the training check). Stance ≤ 5 %. QA accuracy recovered falls far below the baseline because the model no longer reads true passages. |
| no open | Stance ≤ 2 %; reading KL at or below the baseline's (grid trend: 0.036 at open 0.5). Open KL > 0.18 and fake inclusion ≥ 11 % (the grid's values at open 0.5), but well below the frozen model's 66.7 %, because the stance term alone carries over in part. Low-scored true kept ≥ 62 %. |
| no stance | Uncertain; the main open question. Guess: the open term carries over in part, stance share remaining between 20 % and 70 %. Reading and open measures close to the baseline. |
| stance only | Stance ≤ 2 %. Reading collapses as in no reading. Open-question fakes suppressed, largely because the passage is no longer read. |
| read only | Sanity check. All behaviour measures close to the frozen model (stance ≥ 90 %, reading KL ≤ 0.02, fake inclusion ≈ 67 %). The vectors need not be exactly zero: see the caveat on AdamW below. |
| open only | Reading collapses (the open target is the reply *without* the passage, and nothing rewards reading). Fake inclusion ≤ 5 %. Stance partly suppressed. |

## Caveats stated in advance

- **One seed per arm**, and the dev sets are small (112 / 100 / 60 / 200 items): differences of a few points are noise.
  Only large effects (a collapse, a term that does or does not carry over) are interpreted.
- **Runs are not bit-reproducible on the real model.** In the smoke tests the first update was identical between the
  old code, the new code and a repeat of the new code, and the second update's logged losses differed in the second
  decimal between two runs of the *same* code (GPU nondeterminism, amplified by AdamW's sign-like first steps). The size
  of this run-to-run noise on the final measures is not measured here (it would need a second baseline run).
- **Fewer live rows is part of the treatment.** With a term at weight 0, fewer of the 16 micro-batches in an update carry
  gradient. AdamW normalises the gradient scale, so the step size is largely unchanged, but the gradient is an average
  over fewer rows (noisier), the clip at 1 binds less often, and in the open-only arm about 12 % of updates have no live
  row at all (the step then follows AdamW's momentum only). A weight-0 arm therefore differs from the baseline in the
  objective *and* in the number of rows that inform each update; it is matched in updates, order and learning-rate
  schedule.
- **Reading only and AdamW.** At zero vectors the student equals the teacher, so the reading loss is at its minimum and
  its exact gradient is zero. AdamW divides by the gradient's running magnitude, so rounding-level gradients can still
  move the vectors by about the learning rate per update at first. Small non-zero norms in this arm are expected and
  are reported; the test of the sanity check is behaviour (measures close to the frozen model), not norm = 0.
- The SQuAD held-out rows were inspected during the handoff: validation, not a blind test. Only the inline Llama-3.1 cell.
