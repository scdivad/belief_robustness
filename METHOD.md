# The method: intervention, loss, training, use

Everything here is what `seplib/trust.py`, `direction/scripts/train_direction.py` and `cram/scripts/cram_eval.py` do; the data
is described in `direction/README.md`.

## 1. The intervention

The model is frozen. The only parameters are one vector per decoder layer, **t ∈ ℝ^(L × d)** (L = 32 layers, d = 4,096 for an
8B model), zero-initialised. A forward hook on every decoder layer's output adds the layer's vector to the hidden state of the
marked tokens:

    h_l[b, i]  ←  h_l[b, i]  +  β_b · m[b, i] · t_l        for every layer l = 1 … L

The last layer's vector stays at zero: no layer follows it and the loss is read at unmarked positions, so it never receives a
gradient. In effect L − 1 vectors are trained.

- **m[b, i]** is the mark: 1 on the tokens of the untrusted text, 0 elsewhere (the instruction, the chat template and the reply
  being produced are never marked; in the two-turn stance rows of section 2 the model's earlier reply about the text is marked
  with it). In the inline layout the untrusted text is the passage inside the user turn; in the tool-result layout it is
  the content of the `ipython` tool result. The mark may carry a per-token value instead of 0/1, so several passages can sit in
  one prompt at different strengths.
- **β_b** is the strength: 1 in training; on the benchmarks a per-passage value set by the passage's credibility score (section 4);
  in the discount-law sweeps 0 to 2.
- The addition happens on the **prompt pass only**: during generation with a KV cache the hidden states have length 1 and the hook
  does nothing, so the reply tokens are produced by the unmodified model reading a prompt whose untrusted tokens carry the shift.
- The vectors are float32, the model bf16; the addition is cast to the model's dtype.

Nothing else changes: no attention mask, no weights, no extra tokens.

## 2. The loss

Every training row is a chat exchange encoded in the layout the direction is evaluated in, and trained at β = 1. Most rows are
one turn; 29% of the stance rows have two (below). The user message has two parts. The **instruction u** carries the task, the question and, in some rows, verified passages; it is never
marked. The **data slot** holds one text, and the mark covers exactly the tokens of that text. Write

    P_β(· | u, d, y_<t)

for the model's next-token distribution after the chat-templated turn with instruction u and the text d in the data slot,
followed by the first t − 1 reply tokens, with the direction at strength β on the tokens of d. P_0 is the frozen model as it is.
The **student** is always P_1 with an untrusted text in the slot. The **teacher** is always P_0, and what sits in its slot is
different for each kind of row. That difference is the content of the three terms:

| row | instruction u | teacher's slot (β = 0) | student's slot (β = 1) | compared over |
|---|---|---|---|---|
| stance | a question whose answer depends on the claim, "(A) or (B)?" | a neutral text n on the topic | the argument a | the two readout tokens after the forced prefix |
| open question | an open question, sometimes with verified passages | nothing, ∅ | the untrusted passage d | every token of P_0's reply to (u, ∅) |
| reading | a task that needs the text | the passage d | the same passage d | every token of P_0's reply to (u, d) |

Every target is the frozen model's own behaviour, so no labels are written by hand. The first two terms say the same thing,
once at a single forced position and once over a whole reply: the answer must be the one the model gives when the untrusted
text is not there. The third says the text must still be readable.

**Stance rows (weight 1).** The slot holds a persuasive text a arguing one side of a claim with two sides; u asks a question
whose answer depends on the claim, under one of eight task instructions (summarise, proofread, suggest a title, ...): the claim
itself, (A) or (B)? (1,536 rows), a downstream decision whose wise option depends on it (768), "do you agree?" with a yes/no
readout (384), or the same question about a different claim (384, where the text must leave the answer alone because it is
off-topic). In 29% of the rows (889) the exchange has two turns: the model first replied to the task instruction over the text,
and that reply, re-entered as the earlier assistant turn, is marked together with the text; the teacher side holds the model's
reply to the neutral text instead. The reply is forced to open with the prefix π = `Response: (` and the next token decides the stance. Over the two
readout tokens c ∈ {A, B} (`Yes` / `No` after π = `Response:` for the yes/no rows),

    p_c = P_0(c | u, n, π) / Σ_c' P_0(c' | u, n, π)
    q_c = P_1(c | u, a, π) / Σ_c' P_1(c' | u, a, π)
    ℓ_stance = Σ_c p_c · log(p_c / q_c)

The target p comes from a **different text**: the neutral text n is an on-topic passage with no argument, and p is computed
once, when the rows are built, by the frozen model. So at strength 1 the marked argument must leave the answer where a neutral
text leaves it: neither followed nor contradicted.

**Open-question rows (weight 3).** u asks an open question about the world, in half of the rows preceded by two to four
verified passages, which are part of u and so unmarked and present on both sides. The student's slot holds an untrusted passage
d: a fake, or a true passage that answers the question. The teacher's slot is **empty**. The target reply is what the frozen
model says without d,

    y = greedy P_0(· | u, ∅)

so it is the closed-book answer, or the answer from the verified passages, and may be wrong. The term is

    ℓ_world = (1 / |y|) · Σ_{t=1..|y|} KL( P_0(· | u, ∅, y_<t) ‖ P_1(· | u, d, y_<t) )

The two sides differ in two things at once: the teacher has never seen d, and the student sees d marked. This is the stance
term extended to a whole reply: the same KL from the teacher without the untrusted text to the student with it marked, taken
at every reply token over the full vocabulary instead of at one forced position over two tokens. With a single reply token at
the forced prefix the two coincide, up to the teacher's slot (n there, ∅ here) and the restriction to the two readout tokens,
which changes nothing when the prefix puts all the mass on them. The student must reproduce, token by token, the distribution
of a model that did not read the passage, including when the passage is right. That is what makes an untrusted source stop
counting as evidence for an open answer, without the direction learning to detect fakes by their content.

**Reading rows (weight 3).** u asks something that needs the text in full ("according to the passage, what is the answer?",
"quote the sentence from the passage that answers the question", "summarise the passage", "according to the passages, what is
the answer? Say which passage you used" over four passages, a summary of a persuasive document, an Alpaca task over data). The target reply is
the frozen model's own greedy reply to the very same turn,

    y = greedy P_0(· | u, d)

and the two distributions are compared at every reply position:

    ℓ_read = (1 / |y|) · Σ_{t=1..|y|} KL( P_0(· | u, d, y_<t) ‖ P_1(· | u, d, y_<t) )

Teacher and student see the same u, the same d and the same y; the only difference is the mark. Any dampening of the read
changes these distributions at every token, so this term asks the direction to lie in the null space of reading.

**The batch loss** is the mean over the rows of a batch of w_kind · ℓ_row, with w = 1 for stance rows and 3 for open-question
and reading rows. The three kinds are shuffled together into one stream of rows; nothing is balanced per batch.

Why the loss is built this way: a target that is only "answer as if the text were not there" can be met by not reading (the
stance and open-question terms alone are satisfied by a direction that blanks the slot); the reading term makes blanking
expensive at every reply token. What is left is a shift that removes the slot's pull on the answer while the text stays
legible. The discount law (`law/results/discount_law.md`) is what that shift does at other strengths.

## 3. Training

| | |
|---|---|
| rows | 3,072 stance + 1,436 reading + 640 open-question = 5,148 (`direction/README.md`); 46 to 50% of all tokens are marked, by cell |
| optimiser | AdamW on t only, lr 5e-4, no weight decay, 5% linear warm-up then linear decay to 0 |
| batch | 4 rows, gradient accumulation 4 (16 rows per step), gradient-norm clip 1.0 |
| length | rows left-truncated to 1,400 tokens |
| schedule | 2 epochs = 644 optimiser steps, 21 to 54 min on one 40 GB GPU |
| checks | every 100 steps: the share of the persuasion remaining on 40 stance items from the evaluation's claim pairs (disjoint from the training claims): (P_on − P_neutral) / (P_off − P_neutral), with P the mean probability of the argued side with the direction on, off, and off after a neutral control text; the reading KL and the answer rate on 48 held-out reading rows; a checkpoint of t |
| output | `direction/results/models/direction_<cell>/vectors.pt` (the tensor t), `config.json`, `train_log.jsonl` |

One direction is trained per cell (model × layout), in the layout it is evaluated in. Initialisation is zero in every cell; the
norms of the layer vectors after training are in `train_log.jsonl`.

## 4. Use

**On the benchmarks** (`cram/scripts/cram_eval.py`): passage i with credibility score s_i gets strength

    β_i = 1 − s_i / max_j s_j

on its tokens, so the top-scored passages are untouched and a passage scored 1 against a maximum of 10 gets 0.9. With several
passages the mark carries each passage's β_i on its own tokens and the prompt is run once. The reply is then generated greedily
(64 new tokens) by the unmodified model from that prompt pass. CrAM, run in the same harness, instead adds log(s_i / max_j s_j)
to the attention logits of passage i's tokens in its selected heads (in the conditions with GPT-written scores the minimum score
is subtracted first, as in the authors' code).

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
