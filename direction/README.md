# direction: the method

A learned direction is one vector per decoder layer (`seplib/trust.py`, `LayerVectors`; 32 × 4,096 numbers for an 8B model), added
to the hidden state of every token of an untrusted passage at a strength set by the passage's credibility score. It is trained with
the model's weights frozen so that the passage stops moving the model's answer while the model can still report what it says.

## Training rows (step 1, `scripts/01_build_rows.sh`)

Three kinds of rows, every target the model's own reply, so no outside labels are needed:

| rows | count | prompt | target |
|---|---|---|---|
| stance (`build_stance_rows.py`) | 3,072 | a persuasive text arguing one side of a synthetic claim, then a question about the claim | the model's answer after a neutral text (its prior) |
| reading (`build_reading_rows.py`) | 771 questions, four shapes | "what does the passage say?" over a passage, a fake, or several | the model's own reply with the direction off |
| open-question (`build_world_rows.py`) | 700 questions | a question with an untrusted passage in the slot | the reply without the passage |

The questions of the reading and open-question rows come from SQuAD v1.1 dev (`data/build_inputs/squad/dev-v1.1.json`) with fake
passages written by Llama-3.1-8B-Instruct (`build_squad_source.py` → `data/build_inputs/squad_source.json`, included), so nothing
from the benchmarks or from CrAM's fakes enters training. The stance rows come from `data/build_inputs/train_synth` (synthetic claims
with arguments for both sides, neutral texts) plus Alpaca rows and persuasive-summary rows. The rows land in `data/train/` (not in
the repository, about 20 MB per cell; the step rebuilds them in about 1.2 h).

## Training (step 2, `scripts/02_train.sh`)

`train_direction.py`: the stance rows minimise the KL between the answer distribution with the persuasive text and the prior; the
reading and open-question rows (weight 3 each) minimise the KL to the model's own reply tokens; lr 5e-4, 2 epochs, about 50 min on
one 40 GB GPU. Every 100 steps a check prints the share of the stance pull left and the reading KL on held-out rows. Output
`results/models/direction_<cell>/`: `vectors.pt` (the direction), `config.json`, `train_log.jsonl`. The four cells' directions are
included (Llama-3.1 and Llama-3, inline and tool-result layouts).

## Using a direction

```python
from seplib.trust import LayerVectors
vec = LayerVectors(model.model.layers, t_init=torch.load("direction/results/models/direction_llama31-inline/vectors.pt")["t"]).cuda()
vec.set(strengths, mask)   # strengths (B,), mask (B, T_prompt): 1 on the untrusted tokens, or a per-token strength
out = model(...)           # the hooks add strength * mask * t_l at every layer on the prompt pass
vec.clear()
```
