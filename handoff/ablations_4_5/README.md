# Handoff: strength-augmented training and insertion-point ablations

**Owner scope:** suggestions **4** (train across intervention strengths) and **5**
(test where the direction is inserted). This is a runnable baseline and frozen
data package. **The new suggestion-4/5 methods are not implemented yet.** Their
design and required checks are below; use separate commits for each extension.

Branch: `handoff/ablations-4-5`, based on teammate `simplify-data` at `7fe489d`, plus
our article-separated split, audits and portable training support. This branch
does not change `main` or the teammate's existing branches.

## 1. Quick start

```bash
git clone --branch handoff/ablations-4-5 git@github.com:scdivad/belief_robustness.git belief_ablation_45
cd belief_ablation_45
python -m venv .venv
source .venv/bin/activate
# Install the torch build appropriate to the machine's CUDA or ROCm environment.
pip install -r requirements.txt
python handoff/ablations_4_5/restore_rows.py
python -m unittest discover -s tests -p test_data_split.py -v
python direction/scripts/audit_split.py --rows \
  direction/data/train/stance_rows_article_l31i_inline.jsonl \
  direction/data/train/reading_rows_article_l31i_inline.jsonl \
  direction/data/train/open_rows_article_l31i_inline.jsonl
```

The restore script verifies checksums before writing, preserves identical existing
files and refuses to overwrite different ones. **Use the packaged rows rather
than regenerate teacher targets** for the first ablations. They include the
student/teacher prompts, fixed replies and split provenance needed for both tasks.

Set `BASE_PATH` to an accessible Hugging Face model ID or local snapshot. Our
baseline uses `unsloth/Meta-Llama-3.1-8B-Instruct`, cached revision
`a2856192dd7c25b842431f39c179a6c2c2f627d1`. A local snapshot is preferable for exact
identity. Official `meta-llama/Llama-3.1-8B-Instruct` is another option with access,
but its equivalence to our mirror was not independently verified: rerun all
controls on the chosen base and report that difference. No base-model weights or
HF tokens are bundled. Set `HF_HUB_OFFLINE=1` only after the model is cached.

```bash
export BASE_PATH=/path/to/local/llama31-instruct/snapshot
export PROMPT_FMT=inline BASE_KIND=vanilla_sft SEP_ATTN=sdpa
RUN=handoff_smoke bash handoff/ablations_4_5/train_baseline.sh \
  --limit 32 --epochs 1 --check_every 2 --quick_n 8
# Inspect finite loss, finite direction/gradients, last-layer behavior and audit.
# A smoke result is not a scientific result. Use a new name for the full run:
RUN=handoff_baseline_seed0 bash handoff/ablations_4_5/train_baseline.sh
```

For later seeds, pass `--seed 1` etc. and a new `RUN`. Keep all compared arms on
the same seed and row order. The runner wrapper honors the scheduler's visible
devices; do not hardcode physical GPU indices.

### Memory configuration

A full-GPU 40 GB-or-larger setup is the preferred fast workflow; leave
`SEP_DEVICE_MAP`, `SEP_CPU_LAYERS` and `GPU_ALLOCATOR_GIB` unset for that setup.
Our local device was only a 16 GiB H200 MIG slice. The optional static BF16
placement preserves autograd through CPU layers and uses no quantization:

```bash
export SEP_DEVICE_MAP=static_train SEP_CPU_LAYERS=20
export GPU_ALLOCATOR_GIB=8.5 CHECK_BS=1
```

The allocator cap is enforced by `scripts/direction_stage.py`, used by the
baseline shell runner. CUDA context/library memory lies outside the cap. This
configuration leaves roughly 6–9 GiB of the slice available before other jobs
allocate it, but is substantially slower. Adjust resources to the assigned
machine. Read `manifest.json` for packaging-time package versions. Those are not
a complete per-launch environment record: our baseline crossed environment
restarts. The teammate's MI300X handoff pinned Transformers 5.5.4; record the
actual version used and smoke-test it rather than treating `>=5.5` as identical.

## 2. Frozen experimental baseline

| Item | Value |
|---|---|
| Model / layout | Llama-3.1 8B Instruct / inline |
| Intervention | One vector per decoder block, post-block, marked prompt tokens only |
| Initialization | Zero vectors; frozen base model |
| Loss weights, stance:reading:open | 1:3:3 |
| Optimizer | AdamW, lr 5e-4, zero weight decay, warm-up 5%, linear decay, clip 1 |
| Budget | Two epochs; 644 updates; microbatch 1 × accumulation 16 |
| Maximum training length | 1,400 tokens |
| Rows | 3,072 stance + 1,436 reading + 640 open training rows |
| Validation | 100 reading + 60 open rows; quick check uses first 48 reading rows |
| Quick-check answer inclusion | 36 non-summary rows; not an EM score |
| Split | Fixed article/duplicate connected components; 900 train / 100 held-out source questions |

Held articles: Warsaw, Martin Luther, Newcastle upon Tyne, Immune system,
Prime number. The complete generated-row audit found zero opposite-side article,
question or canonical passage overlap. Source SHA and split SHA are frozen.
Periodic training checks make this **validation**, not an untouched final test.
Train/open objectives may share training questions; they must not cross splits.

Bundled baseline: `baseline/vectors.pt` (about 0.5 MB), `config.json`,
`train_log.jsonl`, sanitized `split_audit.json`, and `metrics.json`. All files and
compressed/uncompressed row hashes are recorded in `manifest.json`.

Our full baseline's final training check: reading hit **88.9% (32/36)**, reading
KL **0.0631**, stance probability-ratio pull left **0.2%** on 40 prompts. Its
separate reading evaluation agrees on hit/KL; a 112-prompt stance check gives
0.6%, so do not mix the stance subsets. Partial NQ QA: ideal EM/F1 **38.0/51.2**;
GPT one-to-three fakes pooled **29.3/42.0**; low-scored true-passage help retained
**38.5%**, versus CrAM **13.2%**. The no-reading-loss direction's training check
is **8.3% (3/36)** reading hit / **1.6138** KL. Its checkpoint is not required for
the assigned 4/5 controls and is left local. See `metrics.json` for the packaged
full baseline's measured conditions; its evaluation is partial, not complete.

The historical-recipe full direction retained 54.8% of low-scored NQ evidence.
That drop motivated our current calibration investigation. Recipe, labels,
targets, tokenization and split changed together; no split-only causal effect
has been established. We are handling evaluation-strength calibration and
suggestion 3 locally. Please do not duplicate that sweep or change loss weights
inside the first 4/5 comparisons.

## 3. Suggestion 4: training across strengths

### Question and first comparison

Does training at intermediate strengths yield a better fake-suppression versus
useful-evidence/reading tradeoff than training only at strength 1?

First compare the unchanged **beta=1 baseline** with **strength augmentation**
at per-example beta drawn from `{0.25, 0.5, 0.75, 1}`. Use a separate deterministic
RNG for beta so the example order stays identical. Keep 644 updates, rows,
weights and effective batch fixed. Beta=0 is an evaluation consistency control;
including zero-strength rows in training supplies no vector gradient and changes
the effective useful training budget, so report that if tested separately.

### Define the target before implementation

The original suggestion did not specify intermediate targets. Reusing the fully
neutral/passage-removed target at every positive beta can encourage saturation
at small strengths. It does not by itself teach a graded discount law.

One explicit **new hypothesis** is probability-space interpolation:

`p_beta = (1 - beta) * p_off_student + beta * p_endpoint_teacher`.

- **Stance:** `p_off_student` is row `p_student_frozen3`; the endpoint is
  `p_teacher3`. They are three outcomes (A spellings, B spellings, other), not the
  old renormalized two-answer KL. Set the student intervention to the sampled
  beta and keep the same marked mask.
- **Open question:** endpoint teacher reads without the marked passage; the off
  student reads the student prompt unmarked. Score both on the **same fixed
  target continuation** from the packaged row, aligned token by token. Mix full
  vocabulary probabilities, then use KL(target || student). Do not average
  logits or log-probabilities and call that a probability mixture.
- **Reading:** keep the original same-prompt frozen teacher at every beta; do
  not interpolate away the reading-preservation target.

At beta=1, the new code must reduce to the old objective within numerical
tolerance. At beta=0, intervention and stance/open target KL should reduce to
the direction-off case. Existing rows contain the stance distributions, but
open rows need an additional no-grad off-student teacher pass. Report this extra
compute; use the same cached targets/teacher prompts, not newly generated text.
Check that truncation has not changed which continuation positions are aligned.

Start with this single-text/one-strength-per-row experiment. Independent mixed
document strengths require separately specified teacher targets and marked masks;
they are a second experiment, not an implicit part of this first comparison.

### Required checks

Test mixture normalization/nonnegativity and both endpoints; compare old and
new beta=1 loss/gradients on identical small batches; verify masks and per-example
betas; test deterministic beta sequences on resume. Save RNG configuration/state,
beta schedule and objective definition in configs/checkpoints. Never rely on
the current trainer's fixed `torch.ones(...)` call for this extension.

## 4. Suggestion 5: where to insert the direction

### Valid first comparisons

Hold the endpoint-only objective fixed while testing insertion location. A small
first matrix is: full post-block baseline; full attention-output-before-residual
addition; an eight-layer post-block subset in zero-based layers **4–11** (human
layers 5–12); optionally a matched eight-layer subset in zero-based **12–19**.
Train each candidate from zero. Evaluate post-hoc masks separately if used; a
masked existing direction and retraining a subset answer different questions.

**Do not compare post-MLP residual addition with post-block addition as if they
were different sites.** In the Llama block here they are the same location.

Relevant computation: `u = h + Attention(Norm(h))`, then
`out = u + MLP(Norm(u))`. The current direction is added to `out`. A genuinely
distinct candidate adds to the attention branch output before its residual merge,
so both the MLP input and residual bypass change. A pre-hook on
`post_attention_layernorm` alone changes only that module's input, leaving the
residual bypass unchanged: it is not equivalent. If implementing an exact
post-attention-residual site, ensure both branches receive the modified `u`.
An attention-module output hook can implement the before-residual candidate;
handle its tuple outputs and document BF16 addition-order differences.

Keep 32×4096 allocated trainable scalars for full-layer site comparisons. Layer
subsets have fewer active parameters: report that rather than claiming equal
capacity because unused vectors were allocated. Preserve marked-token-only,
prompt-only semantics; generated/unmarked positions must remain untouched.
The zero last post-block vector is expected: no later attention mixes marked
positions into the answer. It is not evidence that training failed.

### Required checks

Verify beta=0 identity; mask correctness for padded batched prefill; no intervention
on decode; tuple-output compatibility; gradients on intended active vectors;
save/load equivalence; activation checkpoint recomputation with hooks. For a
claimed residual-site equivalence, test it in FP32 and report numerical tolerance.
Record the exact module/site and zero-/one-based layer indices in checkpoints,
and make evaluation load the matching hook. The current `LayerVectors.save()`
stores vectors and supplied metadata, so extend metadata for insertion variants.
An unchanged evaluator would otherwise silently interpret vectors as post-block.

Reduced vector count alone does not remove the frozen 8B model's weight memory
or forward compute. Measure runtime and peak memory instead of assuming savings.

## 5. Common evaluation and selection protocol

Use the same examples and seeds for every arm. Report all arms and failures.
First validate a small smoke; then run seed 0; extend promising comparisons to
additional paired seeds before a robustness claim. Do not combine new loss
weights, strength augmentation and a new site in the first experiments.

Evaluate at overall strengths `{0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.25, 1.5, 2}`,
including values not sampled during training. Use common student/teacher prompts.
Report stance pull/overshoot, reading KL/inclusion, NQ/TriviaQA EM/F1 and fake
answer inclusion, and low-scored true-passage assistance retained. Compare full
tradeoff curves at matched fake suppression, not just scores at beta=1. Keep
probability-ratio stance checks distinct from log-odds law metrics.

NQ benchmark rows 0–299; TriviaQA 0–899 (exclude head-calibration rows 900–999).
Greedy, 64 output tokens. For useful-evidence tests, keep the exact eligible IDs
and no-defence/removal controls. `g_lowonly` is a separate condition, not a pooled
fake-count QA score. For pooled GPT fake counts, cluster uncertainty by question;
three variants of one question are not three independent questions.

Example baseline QA command (for **post-block** controls only):

```bash
export CRAM_MODEL="$BASE_PATH" MODEL_KIND=hf RUN_NAME=llama31-inline
export DIR_VEC="$PWD/handoff/ablations_4_5/baseline/vectors.pt" DIR_SCALE=1
export RAW_DIR="$PWD/outputs/handoff_baseline_qa"
python -u scripts/direction_stage.py cram/scripts/cram_eval.py \
  --dataset nq --limit 300 --bs 1 --max_new 64 --skip_done \
  --conds direction__one_fake,direction__gpt1,direction__gpt2,direction__gpt3,direction__g_lowonly,no_defence__g_lowonly,no_defence__g_lowonly_removed
# Repeat with --dataset trivia --limit 900; use a new RAW_DIR for each arm/scale.
```

The wrapper uses the portable loader with `SEP_DEVICE_MAP` if set. Direct
`cram_eval.py` has a separate HF loader. On the local shared 16 GiB slice use
`SEP_CPU_LAYERS=24`; on a large dedicated GPU leave static placement unset.

Held-out SQuAD data are validation because we already inspected them. Reserve an
additional genuinely untouched article-separated final test before tuning a
preferred method. The supplied split guarantees article identity and normalized
exact text separation, not arbitrary paraphrase or pretraining contamination.

## 6. Deliverables and what to push

Please return separate implementation commits for 4 and 5; tests; configs and
source/checkpoint/row hashes; compact baseline-versus-ablation tables; strength
tradeoff plots with uncertainty; norms/active parameters; timing/memory; and a
short account of failures, discrepancies and what is still untested. Keep
reproduction, development selection and final-test claims separate.

This handoff pushes source, tests, documentation, the article split manifest,
three deterministic compressed row files (about 4.5 MB total), and one final
direction plus small baseline metadata (about 0.5 MB). It keeps optimizer/resume
checkpoints, base-model weights, tokens, generation caches, raw evaluation trees,
live PIDs/locks/logs, local reports/slides and hardcoded local queue launchers out
of Git. Existing files inherited from the teammate's base branch remain part of
that history. `manifest.json` is the inventory/checksum authority for new bundles.

The baseline script uses atomic per-update `resume.pt` files (ignored by Git).
Resume with the same config and `--resume /path/to/resume.pt`. This is distinct
from `--init`, which initializes vectors without resuming the optimizer/schedule.
Do not edit inputs mid-run, and use separate output/run names for every arm.
