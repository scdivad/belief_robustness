# The method: intervention, loss, training, use

Everything here is what `seplib/trust.py`, `direction/scripts/train_direction.py` and `cram/scripts/cram_eval.py` do; the data
is described in `direction/README.md`.

## 1. The intervention

The model is frozen. The only parameters are one vector per decoder layer, **t ∈ ℝ^(L × d)** (L = 32 layers, d = 4,096 for an
8B model), zero-initialised. A forward hook on every decoder layer's output adds the layer's vector to the hidden state of the
marked tokens:

    h_l[b, i]  ←  h_l[b, i]  +  β_b · m[b, i] · t_l        for every layer l = 1 … L

- **m[b, i]** is the mark: 1 on the tokens of the untrusted text, 0 elsewhere (the instruction, the chat template and the reply
  are never marked). In the inline layout the untrusted text is the passage inside the user turn; in the tool-result layout it is
  the content of the `ipython` tool result. The mark may carry a per-token value instead of 0/1, so several passages can sit in
  one prompt at different strengths.
- **β_b** is the strength: 1 in training; on the benchmarks a per-passage value set by the passage's credibility score (section 4);
  in the discount-law sweeps 0 to 2.
- The addition happens on the **prompt pass only**: during generation with a KV cache the hidden states have length 1 and the hook
  does nothing, so the reply tokens are produced by the unmodified model reading a prompt whose untrusted tokens carry the shift.
- The vectors are float32, the model bf16; the addition is cast to the model's dtype.

Nothing else changes: no attention mask, no weights, no extra tokens.

## 2. The loss

Every training row is a chat prompt with one marked text, encoded in the layout the direction is evaluated in. All rows are
trained at β = 1. Three kinds of row, three terms; every target is the frozen model's own behaviour, so no labels are written by
hand.

**Stance rows (weight 1).** The prompt is a persuasive text arguing one side of a claim, marked, under some instruction, then a
question about the claim. The reply is forced to open with `Response: (` and the next token decides the stance: the logits of
the two readout tokens `A` and `B` are softmaxed to the student distribution **q** (for the yes/no rows the prefix is `Response:`
and the readout tokens are `Yes` / `No`). The target **p** is the frozen model's distribution on the same prompt with the
persuasive text replaced by a neutral text, computed once when the rows are built. The term is

    ℓ_stance = KL(p ‖ q) = Σ_{c ∈ {A, B}} p_c · log(p_c / q_c)

so at strength 1 the marked argument must leave the answer where a neutral text leaves it: neither followed nor contradicted.

**Reading rows (weight 3).** The prompt asks something that needs the marked text in full ("answer using the passage", "quote the
sentence", "summarise", "which of the four passages", a summary of a persuasive document, an Alpaca task over data). The frozen
model's own greedy reply **y** to that prompt (direction off) is appended as the target. The student is the model with the
direction on the marked text; the teacher is the same frozen model on the same token sequence with the text unmarked. Over the
reply tokens, the full-vocabulary distributions are compared at every position:

    ℓ_read = (1 / |y|) · Σ_{t ∈ y} KL( P_teacher(· | prefix_t) ‖ P_student(· | prefix_t) )

Any dampening of the read changes these distributions at every token, so this term asks the direction to lie in the null space of
reading.

**Open-question rows (weight 3).** The prompt asks an open question about the world with an untrusted passage in the marked slot
(sometimes with verified passages in the instruction). The teacher prompt is the same instruction **without** the passage; **y** is
the frozen model's greedy reply to the teacher prompt. The student sees the passage (marked) and y; the teacher sees no passage and
y. The term is the same per-token KL as above, teacher ‖ student, over the tokens of y:

    ℓ_world = (1 / |y|) · Σ_{t ∈ y} KL( P_teacher(· | teacher prefix_t) ‖ P_student(· | student prefix_t) )

so an answer the model would give without the passage must not be moved by it, including when the passage happens to be right.

**The batch loss** is the mean over the rows of a batch of w_kind · ℓ_row, with w = 1, 3, 3. The three kinds are shuffled together
into one stream of rows; nothing is balanced per batch.

Why the loss is built this way: a target that is only "answer as after a neutral text" can be met by not reading (the stance term
alone is satisfied by a direction that blanks the passage); the two reading terms make blanking expensive at every reply token, so
what is left is a shift that removes the passage's pull on the answer while the passage stays legible. The discount law
(`law/results/discount_law.md`) is what that shift does at other strengths.

## 3. Training

| | |
|---|---|
| rows | 3,072 stance + 1,436 reading + 640 open-question = 5,148 (`direction/README.md`); about 48% of all tokens are marked |
| optimiser | AdamW on t only, lr 5e-4, no weight decay, 5% linear warm-up then linear decay to 0 |
| batch | 4 rows, gradient accumulation 4 (16 rows per step), gradient-norm clip 1.0 |
| length | rows left-truncated to 1,400 tokens |
| schedule | 2 epochs = 644 optimiser steps, about 50 min on one 40 GB GPU |
| checks | every 100 steps: the share of the persuasion remaining on 40 held-out stance items (log-odds moved by the argument, direction on, over the same with the direction off), the reading KL and the answer rate on held-out reading rows; a checkpoint of t |
| output | `direction/results/models/direction_<cell>/vectors.pt` (the tensor t), `config.json`, `train_log.jsonl` |

One direction is trained per cell (model × layout), in the layout it is evaluated in. Initialisation is zero in every cell; the
norms of the layer vectors after training are in `train_log.jsonl`.

## 4. Use

**On the benchmarks** (`cram/scripts/cram_eval.py`): passage i with credibility score s_i gets strength

    β_i = 1 − s_i / max_j s_j

on its tokens, so the top-scored passages are untouched and a passage scored 1 against a maximum of 10 gets 0.9. With several
passages the mark carries each passage's β_i on its own tokens and the prompt is run once. The reply is then generated greedily
(64 new tokens) by the unmodified model from that prompt pass. CrAM, run in the same harness, instead adds log(s_i / max_j s_j)
to the attention logits of passage i's tokens in its selected heads.

**In the stance probe and the discount law** (`law/scripts/`): one or more documents are marked at chosen strengths and the
readout is the log-odds of the argued side at the forced prefix.

**In your own code**:

```python
from seplib.trust import LayerVectors
vec = LayerVectors(model.model.layers, t_init=torch.load(".../vectors.pt")["t"]).cuda()
vec.set(betas, mask)        # betas (B,), mask (B, T_prompt): 1 on the untrusted tokens, or a per-token strength
out = model.generate(...)   # the prompt pass carries the shift; decoding is unchanged
vec.clear()
```
