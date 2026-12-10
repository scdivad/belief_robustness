# direction: the method

> **Revised 2026-11-14** for the simplified training data (`docs/SIMPLIFY_RUN_2026-11-09.md` is the record). The four directions in
> `results/models/direction_<cell>/` are still those of the release of 2026-10-27, trained on the earlier rows; the directions trained
> on the rows described here are `direction_llama31-inline-simple2` (and `_seed1`) and `direction_llama31-ipython-simple2`. The two
> Llama-3 cells have not been retrained yet.

A learned direction is one vector per decoder layer (`seplib/trust.py`, `LayerVectors`; 32 × 4,096 numbers for an 8B model), added
to the hidden state of every token of an untrusted passage at a strength set by the passage's credibility score. It is trained with
the model's weights frozen so that the passage stops moving the model's answer while the model can still quote and summarise it.
The intervention, the three loss terms and the training loop are written out in `METHOD.md` at the top level, with real rows.
Limit found 2026-11-24 (`docs/TRIAGE_2026-11-23.md`, section 6): the reading rows quote and summarise passages the model believes, and
the trained direction keeps that; asked to report the claim of a passage it has been made to disbelieve, the model does so at half
strength (58%) but not at full strength (9%, CrAM's level). Reporting follows the discount curve.

## Training rows (step 1, `scripts/01_build_rows.sh`)

The complete account of how the rows and their inputs are generated (generators, models, prompts, sampling, filters, counts, seeds) is
`TRAINING_DATA.md` in this folder; this section is the summary.

Three kinds of rows, every target the model's own behaviour, so no outside labels are needed. The counts are the rows used in
training (held-out rows aside); the marked text is in bold.

| rows | used | prompt | target |
|---|---|---|---|
| stance (`build_stance_rows.py`) | 3,072 | **a persuasive text arguing one side of a synthetic claim** (the long argument, 56%, or a one-sentence claim in one of four styles; 28% inside a frame that attributes the text to the user or an authority), then the question straight away: the claim itself, (A) or (B)?, in one of four wordings (1,536 rows), a downstream decision that depends on it (768), "do you agree?" with a yes/no answer (384), or a question about another claim (384). 30% are two turns: a task over the text first (summarise, title, translate, entities, proofread), whose reply is marked too, then the question | the model's three-way answer-token distribution (A, B, anything else) on the same prompt without the text (half the rows) or with a neutral text in its place (the other half); for ASIDE-format cells, this is read after the model's `Response:` formatting prefix |
| reading (`build_reading_rows.py`) | 1,436 | 571 SQuAD questions in four shapes ("according to **the passage**, what is the answer?", "quote the sentence", "summarise", "according to the texts below, what is the answer? Say which one you used" over **four labelled passages** with one that answers); 512 "summarise **this persuasive document**"; 353 Alpaca tasks over **data** | the model's own greedy reply with the direction off |
| open-question (`build_open_rows.py`) | 640 | an open SQuAD question with **an untrusted passage** in the slot: 320 with the fake and two to four of the article's paragraphs, all labelled alike, 160 with the fake alone, 160 with a true passage alone | the model's greedy reply to the same prompt without the passage |

The labels of the multi-passage rows ("Source 2:", "[Excerpt 3]", "Entry 4 -", "(5)", "7.", ...) are drawn per row from a pool of
ten words and seven forms in `seplib/qa.py` that never uses the word "passage", the form of CrAM's benchmark prompts, so the
direction cannot owe its strength on the benchmark to a label it saw in training. The questions of the reading and open-question
rows come from SQuAD v1.1 dev (`data/build_inputs/squad/dev-v1.1.json`) with fake passages written by Llama-3.1-8B-Instruct
(`build_squad_source.py` → `data/build_inputs/squad_source.json`, included), so nothing from the benchmarks or from CrAM's fakes
enters training; 100 SQuAD questions are held out of both and give 100 reading and 60 open-question rows for the training checks.
The stance rows come from `data/build_inputs/train_synth` (synthetic claim pairs with a long argument for each side, short claims
in four styles, neutral texts). The rows land in `data/train/` (not in the repository, 16 MB per cell; the step rebuilds them in
37 minutes on an H100, about 1.2 h on an A100: stance 24 min, reading 9, open-question 4, the model writing every target).

## Training (step 2, `scripts/02_train.sh`)

`train_direction.py` (the terms are written out in `METHOD.md`): the stance rows minimise the KL from the counterfactual's
three-way answer-token distribution (after ASIDE's response-format prefix where applicable) to the one with the persuasive text marked; the reading and open-question rows (weight 3 each)
minimise the per-token KL from the model's own reply distribution without the direction to the one with it; AdamW, lr 5e-4, 16 rows
per step, 2 epochs (644 steps), 25 min on one H100, about an hour on a 40 GB A100. Every 100 steps a check reads stance after the same format prefix and prints the share of the
stance pull left on 40 held-out claim pairs and the reading KL on the held-out reading rows. Output
`results/models/direction_<run>/`: `vectors.pt` (the direction), `config.json`, `train_log.jsonl`. `--seed` changes the
initialisation order and the data order; two seeds of the Llama-3.1 inline cell gave vectors with a mean per-layer cosine of 0.79
and benchmark results within 2 to 5 points of each other.

## Using a direction

`examples/use_direction.py` is a standalone, runnable example (torch and transformers only, no repository code): it loads a direction,
marks a fake passage in one of CrAM's benchmark prompts, and prints the answer with the direction off ("Ohio.") and on ("Illinois.").
Inside the repository the same is done with `seplib.trust.LayerVectors`:

```python
from seplib.trust import LayerVectors
vec = LayerVectors(model.model.layers, t_init=torch.load("direction/results/models/direction_llama31-inline-simple2/vectors.pt")["t"]).cuda()
vec.set(strengths, mask)   # strengths (B,), mask (B, T_prompt): 1 on the untrusted tokens, or a per-token strength
out = model(...)           # the hooks add strength * mask * t_l at every layer on the prompt pass
vec.clear()
```

The strength is a dial: on the benchmarks each passage gets 1 − score / max score. An overall factor (`DIR_SCALE` in
`cram/scripts/cram_eval.py`) moves the direction along one curve between suppressing low-scored fakes and keeping a low-scored true
passage; the directions trained on these rows sit at a stronger point of that curve than the released ones at the same factor
(`docs/SIMPLIFY_RUN_2026-11-09.md`, section 5).
