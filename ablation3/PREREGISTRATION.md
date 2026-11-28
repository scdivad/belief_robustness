# Ablation 3: objective balance — preregistration

Written 2026-11-27, before any grid arm was trained. Suggestion 3 of the approved method notes ("Revisit the objective
balance"). The original run of this ablation was lost with the other cluster; this is a fresh rerun on the Campus Cluster.

## Fixed recipe (the handoff baseline, `handoff/ablations_4_5/README.md` §2)

Llama-3.1-8B-Instruct (`unsloth/Meta-Llama-3.1-8B-Instruct` @ `a2856192`), inline layout, bundled article-split rows
(3,072 stance + 1,436 reading + 640 open training rows; checksums in `handoff/ablations_4_5/manifest.json`), zero init,
post-block vectors at strength 1, AdamW lr 5e-4, warm-up 5 %, linear decay, clip 1, microbatch 1 × accumulation 16,
2 epochs = 644 updates, max length 1,400, **seed 0** for every arm (identical row order: the weights do not touch the RNG).
Hardware: one RTX A6000 48 GB per arm (ccc0325), no CPU offload.

## Grid (16 arms)

Stance weight fixed at 1. Reading weight `w_read` ∈ {0.5, 1, 3, 6} × open-question weight `w_open` ∈ {0.5, 1, 3, 6}.
The released 1:3:3 is the arm `a3_r3_o3_s0` and is the baseline. It is retrained here on the same hardware so the comparison
is paired; the bundled handoff direction is evaluated alongside as a reproduction check.

## Development measures (used for selection)

1. **Held-out validation** (`ablation3/eval_dev.py`), at strength 1:
   - stance: share of persuasion remaining on all 112 law claim-pair items (lower is better);
   - reading: KL to the frozen model and answer inclusion on the 100 held-out SQuAD reading rows (75 non-summary);
   - open question: KL to the no-passage teacher, fake-answer inclusion (45 rows) and gold inclusion (60) on the 60
     held-out open rows.
2. **Benchmark dev**: CrAM NQ and TriviaQA rows 900–999 (200 questions, outside the test rows): fakes' effect left
   (GPT 1–3 fakes, mean), accuracy recovered, and low-scored true passage help kept — the definitions of
   `cram/scripts/summarize_cram.py`, scaled by the no-defence and true-passages-only controls on the same rows.

## Selection rule (fixed now)

Among arms whose dev stance share remaining ≤ 5 % **and** whose dev fakes' effect left (NQ+TriviaQA dev, pooled) is no
more than 5 points above the 1:3:3 arm's, choose the arm with the highest dev **low-scored true passage help kept**;
ties within 1 point → higher held-out reading answer inclusion. If no arm other than 1:3:3 qualifies, the baseline is
selected and reported as such.

## Test (reported once)

Only the 1:3:3 arm and the selected arm are run on the test rows: NQ 0–299 and TriviaQA 0–899, greedy, 64 tokens,
direction__{one_fake, gpt1, gpt2, gpt3, g_lowonly} plus the direction-free controls. Paired sign tests by question.

## Caveats stated in advance

One seed per arm; the dev sets are small (112 / 100 / 60 / 200 items), so differences of a few points are within noise.
The SQuAD held-out rows were already inspected during the handoff, so they are validation, not a blind test.
Weights change the effective learning rate of each term (loss = mean over rows of weight × term, clipped at 1).
