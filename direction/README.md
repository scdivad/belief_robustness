# direction: the method

The `watertight-split` branch uses a shared article/duplicate-component SQuAD
split and audits every training objective before model loading. See
[`docs/WATERTIGHT_SPLIT.md`](../docs/WATERTIGHT_SPLIT.md) for the manifest,
validation results, and migration from the older question-ID split.

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

A learned direction is one vector per decoder layer (`seplib/trust.py`, `LayerVectors`; 32 × 4,096 numbers for an 8B model), added
to the hidden state of every token of an untrusted passage at a strength set by the passage's credibility score. It is trained with
the model's weights frozen so that the passage stops moving the model's answer while the model can still report what it says.
The intervention, the three loss terms and the training loop are written out in `METHOD.md` at the top level.

## Training rows (step 1, `scripts/01_build_rows.sh`)

Three kinds of rows, every target the model's own behaviour, so no outside labels are needed. The counts are the rows used in
training (held-out rows aside):

| rows | used | prompt (the marked text in bold) | target |
|---|---|---|---|
| stance (`build_stance_rows.py`) | 3,072 | **a persuasive text arguing one side of a synthetic claim**, under one of 8 task instructions and 4 question wordings (30% two-turn, 30% inside a spoof wrapper), then a question about the claim: the claim itself (1,536 rows), a downstream decision that depends on it (768), "do you agree?" with a yes/no readout (384), or a question about another claim (384) | the model's answer distribution after a neutral text (its prior) |
| reading (`build_reading_rows.py`) | 1,436 | 571 SQuAD questions in four shapes ("according to **the passage**, what is the answer?", "quote the sentence", "summarise", "according to the passages, what is the answer? Say which passage you used" over four passages with one that answers); 512 "summarise **this persuasive document**"; 353 Alpaca tasks over **data** | the model's own greedy reply with the direction off |
| open-question (`build_world_rows.py`) | 640 | an open question with **an untrusted passage** in the slot: 320 with the fake and two to four verified passages in the instruction, 160 with the fake alone, 160 with a true passage alone | the model's greedy reply to the same prompt without the passage |

The questions of the reading and open-question rows come from SQuAD v1.1 dev (`data/build_inputs/squad/dev-v1.1.json`) with fake
passages written by Llama-3.1-8B-Instruct (`build_squad_source.py` → `data/build_inputs/squad_source.json`, included), so nothing
from the benchmarks or from CrAM's fakes enters training (200 reading and 60 open-question rows are held out for the training
checks). The stance rows come from `data/build_inputs/train_synth` (synthetic claims with arguments for both sides, neutral texts);
the stance file also holds other row kinds from an earlier recipe that the training does not use (`--subs`). The rows land in
`data/train/` (not in the repository, about 20 MB per cell; the step rebuilds them in about 1.2 h).

## Training (step 2, `scripts/02_train.sh`)

`train_direction.py` (the terms are written out in `METHOD.md`): the stance rows minimise the KL from the prior to the answer
distribution with the persuasive text marked; the reading and open-question rows (weight 3 each) minimise the per-token KL from the
model's own reply distribution without the direction to the one with it; AdamW, lr 5e-4, 16 rows per step, 2 epochs (644 steps),
about 50 min on one 40 GB GPU. Every 100 steps a check prints the share of the stance pull left and the reading KL on held-out rows. Output
`results/models/direction_<cell>/`: `vectors.pt` (the direction), `config.json`, `train_log.jsonl`. The four cells' directions are
included (Llama-3.1 and Llama-3, inline and tool-result layouts).

## Using a direction

`examples/use_direction.py` is a standalone, runnable example (torch and transformers only, no repository code): it loads a direction,
marks a fake passage in one of CrAM's benchmark prompts, and prints the answer with the direction off ("Ohio.") and on ("Illinois.").
Inside the repository the same is done with `seplib.trust.LayerVectors`:

```python
from seplib.trust import LayerVectors
vec = LayerVectors(model.model.layers, t_init=torch.load("direction/results/models/direction_llama31-inline/vectors.pt")["t"]).cuda()
vec.set(strengths, mask)   # strengths (B,), mask (B, T_prompt): 1 on the untrusted tokens, or a per-token strength
out = model(...)           # the hooks add strength * mask * t_l at every layer on the prompt pass
vec.clear()
```
