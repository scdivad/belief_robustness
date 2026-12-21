# Attention-suppression baselines for the recall experiment

**The question.** Can attention suppression reproduce what the learned direction does on a marked name: remove the model's recall of facts
it knows about the person, while the name itself stays readable?

## What is reused unchanged

The Follow-up B sweep (`recall/scripts/exp_pii_recall3.py`) is reused as it is. The new script, `scripts/exp_pii_recall_attn.py`, executes
its source with only three textual substitutions: the output path, the intervention object, and an extra header field. Everything else is
the same:

- model checkpoints and prompt format;
- the frozen per-model test wordings (`recall/results/recall_wordings_<model>.json`);
- people, records, kept person–fact pairs and the dev/test split;
- name-token masks, which mark every token overlapping the name inside the record only;
- greedy decoding, with 32 new tokens and batch 32;
- the four-way full-name choice, read from letter logits. The answer options in the question are never marked;
- teacher-forced log-probabilities, invented names, and the phone-number control;
- the deleted, pseudonym and instruction runs.

Scoring is `recall_scoring.score_words`, and the guess baseline is `recall_guess.guess_score`.

## The intervention

Relative credibility c on the marked tokens: in each selected head, for every query (prompt tokens and every generated token, so cached name
keys included), the attention logit to each marked key gets + log c before the softmax.

- **Implementation.** It uses the existing post-softmax form in `seplib.mech` (`STATE["attn_scale"]`): the attention weights on the marked
  keys are multiplied by c and every row is renormalised. This is algebraically identical to adding log c to the logits.
- **Why the post-softmax form.** It is computed in fp32 inside the softmax. Adding log c to bf16 logits would lose small values such as
  log 0.9 = −0.105 to rounding: the bf16 step at a logit of 16 is 0.125.
- **The ends of the scale.** c = 0 sets the weights to zero, which is the same as CrAM's −inf. c = 1 is the unmodified model.
- **Strengths.** c ∈ {0.9, 0.75, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01, 0.003, 0.001, 1e-4, 1e-5, 0}. This is the suggested grid plus 0.2,
  0.05, 0.003, 1e-4 and 1e-5, added up front because both ends of the scale change quickly.
- **How the strength is passed.** c reaches the shared script as its strength b = −ln c, with c = 0 coded as 99. The output header maps
  each b back to its c.

**A. All heads.** Every head of every layer: 1,024 for Llama-3.1-8B and 1,152 for Qwen3-8B.

**B. Span-level CrAM.** Only the heads selected by CrAM's head-selection procedure (`scripts/select_heads_span.py`), run on calibration
data. The procedure is the one in CrAM's `find_best_heads.py`, through our re-implementation in `cram/scripts/find_heads.py`, whose
layer-loop scoring is copied:

- block one head's attention to the span's keys for every query;
- score the head by the drop in the summed logits of the unwanted answer's tokens, appended after the assistant header;
- average the scores over calibration prompts and use the top heads.

**Adaptations, so this is not unmodified CrAM:**

1. **Task.** The span is the name in the customer record, not a fake passage. The unwanted answer is the model's own greedy answer to the
   recall question, kept only when it is scored correct. In CrAM it is the fake passage's wrong answer.
2. **Calibration data.** The calibration people are those of the dataset outside this model's evaluation people (no kept fact). Their
   name must not end in a period, and the model must answer the fact correctly when asked directly (the Stage 2 filter). Up to 80
   (person, fact) items are drawn with a fixed seed, and all fact types are allowed. For abliterated Llama, 78 items come from 291
   candidates. Evaluation people never enter selection.
3. **Logit indexing.** The logits are read at the positions that predict each answer token. CrAM's code reads them one position later;
   `find_heads.py` kept that "as is". The CrAM-indexed scores are stored too, with the overlap of the two top lists.
4. **Head count.** CrAM uses the top 894 heads for NQ and 506 for TriviaQA, counts tuned on its QA validation data. Here two counts are
   run: the top 64 and the top 256. The operating strength is chosen on dev for each count separately.

The selection runs in fp32, following `find_heads.py`'s precision note.

## Evaluation (`scripts/eval_attn.py`)

**Measures.** All on test people, and the same for every method:

- recall above guess for the four short-answer types pooled (profession, country, sport, office);
- recall above guess for known_for, reported separately;
- greeting accuracy and full-name recognition accuracy (initials as well);
- recall above guess with the phone marked at the same strength;
- abstention and other-answer shares for the four types.

**Operating points.** Each is chosen on dev, evaluated on test, and never extrapolated: a criterion the dev grid does not meet is reported
as "not reached".

- **R10, R25, R50.** The first strength whose dev recall above guess falls under 10, 25 or 50 points. R10 is Follow-up B's b\* rule.
  These give readability at matched recall suppression.
- **M.** The strongest strength before greeting or full-name accuracy first falls more than 10 points under its unmarked dev value. This
  gives remaining recall at matched readability.

**Uncertainty.** 95% intervals come from a person bootstrap with 1,000 resamples. The resamples are shared across methods, so the
direction-minus-baseline differences are paired.

**Comparing strengths.** Strengths are never compared across methods: b and c are different units. Methods are compared only at matched
outcomes.

**Baseline check.** Every attention run's no-intervention rows are compared with the Follow-up B run's: reply identity and each measure.

## Files

- `results/raw/exp_pii_recall_attn_<model>-allheads.json` and `-span<N>.json`: per-example predictions. Their rows have the same format as
  the Follow-up B raw files.
- `data/heads_span_<model>.json` (CrAM format) and `_meta.json`: the calibration items, the CrAM-indexed scores and the overlaps.
- `results/<model>_curves.csv`, `_operating.csv`, `_paired.csv`, `_per_example.csv`, `_baseline_check.txt`.
- `figures/<model>_curves.png` and `_tradeoff.png`.
- Runner: `scripts/run_attn.sh` (M = model; STEPS = heads A B; NHS = head counts). Logs are in `logs/`.
