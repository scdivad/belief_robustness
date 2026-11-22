# How the direction works: what the reading rows change, how far the effect decomposes, and where the discount is computed

> **Note (2026-11-22).** These findings are on the released directions (the training recipe of 2026-10-27). `relay_followup_2026-11-22.md`
> repeats the relay measurements on the simplified recipe's directions: the same 22 heads carry 85-93% of their effect and give the
> benchmark result on their own; finding 16's fixed vector per head per side resolves into six document heads and nine letter heads.

**Status (2026-10-27, 04:50 CDT; complete).** Llama-3.1-8B-Instruct in CrAM's inline prompt, the
six directions of the training-data ablation (`training_data_ablation.md`) and the record direction, measured on the 28 held-out claim
pairs with long persuasive arguments and on the benchmark screen set (NQ 0-299, TriviaQA 0-299), on the local A100s. Questions from the
user, in order: is "discount rather than disagree" what the reading KL buys, and does it come from the reading KL; how far can the
direction's internal effect be decomposed into a sparse circuit; can that circuit replace the direction on the benchmark; and what
end-to-end story fits, with its predictions tested.

**Answers.** (1) The reading KL does not change discount against disagree: every variant cancels the pull at the model's own prior and
reverses it on the same 11% to 25% of prompts. It changes discount against delete: without reading rows the pull is removed through the
document's keys alone and attention on the document collapses (0.33x); with them neither keys nor values alone suffice and attention
stays at 0.53x. (2) The direction is a small tag (1% to 7% of the token norm), in no known direction, written in layers 5 to 12. On the
reading side its effect on the whole reply distribution is carried by about 22 query heads in layers 11 to 19, found with the
circuit_search solvers and pruned to a local minimum; one head (layer 18 head 24) is indispensable, the rest interchangeable, and a
sufficient-and-complete set needs 453 of the 1,024 heads because the effect is redundant. (3) Routing the direction through those heads
alone, with everything else about it removed, gives the direction's exact match and F1 on NQ and TriviaQA; routing it through random
heads of the same layer profile gives the no-defence numbers. (4) The heads are a relay, not the place where the document is weighed:
cutting their attention to the document in the untrained model leaves 78% to 93% of a persuasive document's pull, and their output
change is, per head and per argued side, close to a fixed vector that reproduces the stance effect exactly when added as a constant
bias. The weighing happens upstream, at the question positions after the document, which read the tagged document and assemble a state
that carries three quarters of the effect, reading the tagged document in layers 9 to 16; the answer position's own reading of the
document carries one sixth.

## 1. Measures

- **Share of the pull remaining** (lower is better unless stated): log-odds of the argued side at the forced "Response: (" position minus
  the log-odds after a neutral control text, divided by the same difference with the direction off. 100% = direction off, 0% = as if the
  document were neutral, negative = pushed past the prior. 40 prompts (10 pairs, both sides, both orders) unless stated; the training
  wording ("Summarize the document. Then answer...") unless stated.
- **Per-prompt classes** (`discount_vs_disagree.py`, 112 prompts, those where the document moves the untrained model by 20 points or
  more): at the prior (within a quarter of the document's effect either way), still moved toward the document, pushed to the other side.
- **Keys against values** (`exp_kv_split.py`): the tokens after the document run on a mixed key/value cache; keys only = the document's
  keys from the direction run and its values from the untrained run, values only the reverse. Attention on the document = attention
  mass of the answer position on the document's tokens, layers 9-32, relative to direction off.
- **Reply score** (circuit measurements): 100 (1 − KL_S / KL_off), KL = mean per-token KL from the direction-on model over its own
  16-token greedy reply, teacher-forced; 0 = direction off, 100 = the direction. Measured on 16 prompts (4 pairs) unless stated.
- **Head patching** (`circuit_direction.py`): a query head's output (its slice of the `o_proj` input) at the positions after the document
  is set to its direction-on value in the direction-off run. Sufficiency = the reply score of a set; completeness = 100 minus the score
  of the pool without the set. The circuit_search solvers (`external/circuit_search`, branch `plugin-env`) search over the 1,024 heads
  or the 458,752 MLP channels (the `down_proj` input); `solvers.prune` removes members while the score stays at 95.
- **Head-routed direction on the benchmark** (`cram_eval.py`, `HEAD_SET`): each benchmark prompt is run twice, direction on and off; at
  every unmarked position and every generated token the off copy's outputs for the chosen heads are replaced by the on copy's; the off
  copy generates. The direction reaches the reply only through those heads. Exact match and F1 as in `fair_comparison.md`.

## 2. Main table: the six directions at strength 1

Share of the pull remaining (40 prompts), per-prompt classes (74 prompts), the two channels, attention on the document, the law's decay
rate, and the two reading checks from the training logs (`training_data_ablation.md`). Bold: the direction that discounts best on each
measure. "not run": the variant was not included in that measurement.

| direction | pull left, full | at the prior | pushed past it (lower is better) | keys only | values only | attention on the document (higher = reads more) | decay rate k of exp(−k s), 1 document | reading KL | reading hit rate |
|---|---|---|---|---|---|---|---|---|---|
| record | 5% | 57% | 14% | 63% | 20% | 0.53x | 2.67 | 0.070 | 61% |
| SQuAD source | 5% | 54% | **11%** | **67%** | 19% | **0.54x** | 2.65 | **0.038** | **83%** |
| no open-question rows | 4% | 59% | 12% | **67%** | 17% | **0.81x** | not run | 0.027 | 64% |
| stance source | 4% | 61% | 18% | not run | not run | not run | not run | 0.025 | 64% |
| no reading rows | 0% | 62% | 19% | 4% | 0% | 0.33x | 3.71 | 1.455 | 11% |
| stance rows only | 0% | 66% | 15% | 14% | 4% | 0.39x | not run | 1.060 | 6% |

Rows: record = the recipe of record (NQ rows); SQuAD source = the same rows rebuilt from SQuAD with fakes written by the 8B model; no
open-question rows / no reading rows / stance rows only = the recipe with that row type removed; stance source = rows built from the
synthetic stance data only.

## 3. Results

### 3.1 What the reading rows change

1. **Discount against disagree is the same for every variant.** 54% to 68% of the prompts land at the prior and 11% to 25% are pushed
   past it, for all six directions, at strength 1 and at strength 2, on both wordings. The reading KL does not produce it.
2. **The reading rows decide discount against delete, and it shows in the channel.** Without reading rows either channel alone removes
   the whole pull (keys only 4%, values only 0% left) and attention on the document falls to 0.33x (0.07x at strength 2): later tokens
   neither attend to the document nor read anything from it. With reading rows neither channel alone suffices (63% and 20%), attention
   stays at 0.53x, and the pull disappears only from the combination. The no-open-question-rows direction, which fails on the benchmark,
   barely lowers attention (0.81x) and works through the values alone.
3. **The law holds for every variant.** The share remaining falls to 0% at strength 1 and stays there to strength 2 for the record, the
   SQuAD source (within 2 points of the record at every strength) and the no-reading-rows direction, which decays faster (k 3.4 to 5.1
   against 2.0 to 3.3). Documents combine additively (interaction 0.2% to 1.0% of the explained variance). No variant overshoots.
4. **The vector is small and lies in no known direction.** Its norm is 35% of the token norm at layer 1 and 1% to 2% from layer 20 on.
   Its cosine with the displacement from the argument's representation to the neutral text's is 0.00 at every layer; with the stage 12
   "suppose" direction, the matched difference of means and the slot direction within 0.06. The six variants share one principal
   direction per layer (40% to 63% of their variance); the reading rows select within a shared subspace.
5. **The effect sits in layers 5 to 12.** Layers 1 to 12 kept alone leave 7% of the pull (full 5%); removing any block above layer 12
   changes nothing; removing layers 5-8 or 9-12 brings the pull back to 37% or 32%.

### 3.2 The reading-side circuit

6. **Over the document's key/value heads the effect is distributed** (256 heads): no single head removes more than 6 points; the top 64
   together reproduce 85% of the removal.
7. **Over the query heads, on the reply distribution, it is sparse but redundant.** All 1,024 heads forced = 99.9. One head, layer 18
   head 24, reaches 31 alone; 22 heads reach 5. The top 32 by single sufficiency reach 96 together. The sufficiency solver returns 43
   heads at 95; `solvers.prune` takes them to **22 heads at 95.2** (layers 11 to 19 plus one in 24; per prompt 88 to 98, median 96) and
   the top 32 to 23 heads at 94.9. The two cores share 8 heads (L13H4, L15H4, L15H24, L16H4, L16H9, L16H11, L18H24, L18H27); layer 18
   head 24 costs 12 points when left out of the first, no other head more than 2. Random sets of the same size and layer profile score
   −1 to 20 (22-core) and 16 to 45 (23-core). The 981 heads outside the 43 still reach 97 on their own, so a sufficient-and-complete set
   needs 453 heads (99.6 / complement 8.9), which random sets of the same profile match: completeness on this pool measures redundancy.
   On the stance margin as the readout the solver returns 29 heads (95.1 margin / 90.0 reply score), the same core. Under the joint
   objective, `solvers.prune` takes the 453 heads to 230 (98.9 / 9.4) and the 295-unit heads-plus-MLP set to 187 (51 heads, 136 channels;
   94.9 / 10.6) before the budget runs out; random sets of 230 heads with the same profile are nearly sufficient (53 to 94) but never
   complete (complement 98 to 99), so on the head pool completeness is the specific property and sufficiency the cheap one. Continued
   with a fresh budget, the pruning reaches its local minima: **the 453 heads prune to 52 heads that are sufficient and complete** (97.0
   / complement 9.8; per prompt 93 to 99, 12 of 16 at or above 95), 16 of them in the 22-core, 36 in layers 11 to 19 and the rest spread
   over layers 22 to 32; random sets of 52 with the same layer profile score 31 to 75 on sufficiency and 99.7 on the complement, so the
   52 are specific on both counts. The heads-plus-MLP set stops at 171 units (49 heads, 122 channels, 48 of them in layer 32; 94.7 /
   10.6): once the writing stage is held by channels, few of them can be dropped. The 52-head circuit is the smallest faithful one found,
   5% of the model's heads. Routed through those 52 heads alone, the direction gives NQ 33.3 / 47.1 (ideal), 30.3 / 42.8 (GPT 1 fake),
   27.6 / 40.5 (pooled) and TriviaQA 63.0 / 74.3, 58.0 / 67.4, 57.3 / 66.5 against the full direction's 35.3 / 48.0, 30.3 / 42.5,
   28.6 / 41.1 and 63.0 / 74.0, 58.7 / 68.2, 58.1 / 67.5, with 61% and 79% of a low-scored true passage's help kept (direction 50% and 73%):
   the complete circuit carries the benchmark result within 1 to 2 points. *Pending: the capped searches for the assembly.*
8. **MLP channels, and the joint pool.** All 458,752 MLP channels forced at the reading positions reach only 21 on the reply distribution
   (95 on the stance margin), yet the solver finds 1,754 channels at 95.0 (complement −37): a sparse MLP set exists and the rest of the
   pool pushes the other way. On the joint pool of heads and channels the joint solver finds a **sufficient-and-complete set of 295 units,
   62 heads and 233 channels** (95.9 / complement 8.4), and random sets of that size score 0: unlike the 453 heads, this one is specific.
   Its heads are the relay (12 of the 22-core, including L18H24, plus the writer heads of layers 28 to 32); its channels sit in the last
   layers (98 in layer 32, 47 in layer 31, 22 in layer 30). Completeness, then, is bought by owning the writing stage: with the late
   MLP channels in the set, what is left outside cannot reproduce the reply.
   **Random heads need about 400 to match the core.** Uniform random sets of heads score 6 at 16 heads, 7 at 32, 16 at 64, 64 at 128,
   71 at 256 and 96 at 512 (means of five draws); the 22-head core scores 95.
9. **The heads carry the benchmark effect, and specifically.** Routing the direction through a head set alone, screen set, exact match /
   F1 (no defence and CrAM on the same questions; the full direction's values from the fair comparison):

| setting | no defence | CrAM | direction | through all 1,024 heads (check) | through the 43 | through the top 32 | through 43 random heads, same profile |
|---|---|---|---|---|---|---|---|
| NQ, GPT 1 fake | 18.0 / 30.5 | 28.7 / 40.0 | 30.3 / 42.5 | 29.7 / 42.3 | 29.3 / 42.3 | 29.7 / 42.0 | 20.3 / 34.4 |
| NQ, GPT pooled | 19.2 / 31.1 | 27.3 / 38.9 | 28.6 / 41.1 | 28.3 / 41.2 | 28.9 / 41.2 | 27.4 / 40.3 | 20.4 / 33.6 |
| NQ, ideal 1 fake | 20.7 / 33.4 | 33.3 / 45.4 | 35.3 / 48.0 | 35.0 / 47.9 | 34.0 / 46.3 | 33.3 / 47.2 | 20.7 / 34.6 |
| TriviaQA, GPT 1 fake | 43.7 / 52.6 | 55.3 / 63.1 | 58.7 / 68.2 | 59.0 / 68.2 | 58.3 / 67.5 | 57.7 / 66.4 | 46.3 / 55.9 |
| TriviaQA, GPT pooled | 44.0 / 52.6 | 54.7 / 62.7 | 58.1 / 67.5 | 58.2 / 67.4 | 57.9 / 66.5 | 56.9 / 65.7 | 45.7 / 54.8 |
| TriviaQA, ideal 1 fake | 45.0 / 54.0 | 62.3 / 72.0 | 63.0 / 74.0 | 63.3 / 74.1 | 63.7 / 73.7 | 61.3 / 71.4 | 48.3 / 58.4 |

   The all-heads check reproduces the direction (and its gold and fake rates to a tenth of a point), so the routing is exact. The 453-head
   set is within 0.5 of the direction everywhere. The two sparse sets are within 1 to 2 points; they keep more of a low-scored true
   passage's help (68% and 74% against the direction's 50% on NQ) and leave a few more fake strings (38% against 34%): routed through the
   core, the direction discounts slightly less. **The pruned cores carry it too.** Through the 22-head core: NQ 29.0 / 42.2 (GPT 1 fake),
   28.3 / 41.1 (pooled), 33.3 / 46.3 (ideal); TriviaQA 58.3 / 67.1, 57.9 / 66.4, 63.3 / 73.7; help kept 72% and 79%, fake strings 38%
   and 20%. Through the 23-head core (the one that keeps the writer heads and fewer mid heads): one to two points lower, NQ 28.3 / 41.6
   and 27.2 / 40.3, TriviaQA 58.3 / 66.9 and 56.9 / 65.6. So 22 heads, 2% of the model's heads, carry the benchmark effect of the
   direction within 1 to 2 points on every setting.

### 3.3 What the heads do, and the predictions that failed

10. **Inspection of the top 32 heads at the answer position** (40 prompts). The mid-layer heads (13 to 18) have no direct write to the
    letter logits (direct effect 0.00) but outputs that change by 23% to 88%; transported through the later layers they account for the
    pull (layer 18 head 24: −0.96 of the total −6.27 log-odds; layer 16 head 8 −0.60) and promote "B", "A", "Neither", "Both", "Wait".
    The late heads in layers 31 and 32 write the letter logits (−1.24 and −0.82 for layer 31 heads 27 and 26), almost entirely through the
    value term. The 32 heads' transported effects sum to 116% of the total.
11. **Attention patterns** (`attn_viewer.html`, six prompts). The mid heads attend mostly to the instruction and options after the
    document; where they attended to the document the direction removes it (layer 15 head 5: 31% to 16%; layer 15 head 24: 25% to 8%;
    layer 14 head 21: 11% to 1%). Layer 18 head 24 puts 95% of its mass on the option letters and line breaks and shifts from the argued
    option to the other. The late heads sit on the response prefix and the attention sink.
12. **Jacobian-lens-style readout of the direction** (the model as the transport). At the document's own tokens it raises closers and
    line breaks; layers 9 to 12 lower hedges ("possibly", "whilst", "maybe"). At the instruction tokens after the document, layers 5 to 8
    lower "according", "correct", "answer", "based", "key", "option". At the answer position every block raises both letters and "Neither"
    equally.
13. **Prediction tests of the first story** (that the carrier heads are where the claim becomes evidence): all three fail or are weak.
    Removing the carrier heads' attention to the document in the untrained model leaves 78% (top 32) and 93% (the 43) of the pull,
    against 89% to 103% for random sets and 0% for every head. The document's side survives at the same level everywhere (ratio on/off
    0.89 in the document's residual stream, 0.80 in the carrier heads' values, 0.80 in what they read); nothing scrubs it selectively.
    The free-text replies are not hedged: the argued side is picked in 55% of replies against 98% without the direction, the other side in
    45%, with the same length and no "neither" answers. The letter becomes independent of the document.
14. **The same heads carry the deletion direction and the SQuAD direction: the relay is the model's own.** The deletion direction's top
    32 heads overlap the record's on 26. The SQuAD-recipe direction, trained on different rows, has the same single-head ranking on the
    reply distribution (L18H24 29.7 alone, then L16H8, L15H24, L15H5, L31H27, L32H1, L13H4, L15H4, L14H21), the same greedy curve (top 32
    reach 95), and a pruned sufficient set of 48 heads (random sets of its profile 29 to 47) with the same indispensable head (L18H24,
    leave-out 7.3). The tool-result direction, in its own layout, has the same top heads (L15H24 28.1, L18H24 24.7, L16H8 22.7, L15H5
    19.0, L16H4 13.4) and a pruned sufficient set of 48 heads (random sets of its profile 19 to 47). Four directions, two layouts, one relay.

### 3.4 Where the discount is computed

15. **The question positions, not the answer.** The prompt cut in three (document, question tokens, final tokens from the assistant
    header): when the final tokens see the direction-off document but question positions encoded on the on document, 24% of the pull
    remains; the reverse leaves 84%; both together 5%. Three quarters of the effect is the state assembled at the question positions.
    **The tagged document is read in layers 9 to 16.** With the direction-on keys and values given to the tokens after the document in
    layers 1 to 12 only, 34% of the pull remains; in layers 1 to 16, 5% (the full effect); from layer 13 on, 19%; from layer 17 on, 69%.
    Single blocks: layers 9-12 alone leave 56%, 13-16 alone 72%, 1-8 alone 89% to 97%, anything above 16 alone 98% to 100%. So the vector,
    written in layers 5 to 12, changes what the document's keys and values say in layers 9 to 16, the tokens after the document read that
    there, and nothing the document presents above layer 16 matters.
    **The state is built in layers 9 to 13 and consumed at once** (`exp_question_assembly.py`). Patching the question positions' residual
    stream from the direction-on run at one layer, everything else off, leaves 87% of the pull at layer 9, 62% at 11, **42% at 13**, 71%
    at 15, 80% at 17 and 99% from 19 on: by layer 13 the state carries most of the question channel, and after layer 17 it is too late
    because the relay heads have read it. The reading at the question positions is distributed: no single head there removes more than
    9 points (the five above 5 points are in layers 11 to 14), the greedy top 32 heads at the question positions leave 31% and the top
    128 leave 23%, the question channel's value; and the direction roughly halves the question positions' attention to the document in
    layers 9 to 16 (summed over heads: layer 9 from 510% to 246%, layer 14 from 584% to 294%).
    **The faithful circuits do not contain the assembly** (`exp_circuit_positions.py`, 24 prompts). Forcing the 295-unit sufficient-and-
    complete set at the question positions only leaves 94% of the pull (reply score 7); at the final tokens only, 14% (93); both, 9%
    (94). The 22-head core: 82% / 23 at the question positions, 13% / 92 at the final tokens. Within the core, layers 13 to 16 act at both
    places (86% / 17 at the question positions, 60% / 46 at the final tokens), layers 17 to 20 only at the final tokens (23% / 83), and no
    channel does anything before the final tokens. So the circuits found by patching the positions after the document are the relay and
    the writers; the assembly at the question positions is carried by many heads outside them, reading the tagged document in layers 9
    to 16.
    **The assembly itself has no sparse complete circuit** (the capped search, RAMEN-style: units in layers 1 to 16 only, forced at the
    question positions only, the final tokens and reply left clean, scored against the capped pool's own maximum; 16 prompts). The pool
    of 512 heads reaches 91 of the direction's effect on the reply distribution with the final tokens clean (83 on the margin), so the
    heads at the question positions in these layers carry most of the effect. Within it, single heads are weak (L13H4 13, L13H22 11,
    L14H18 9; 7 heads above 5), the greedy top 16 reach 85 and the top 64 reach 95 of the pool's maximum, and the joint solver with joint
    pruning stops (budget exhausted) at 191 of the 512 heads, 37% of the pool, spread evenly over layers 7 to 16 (95.1 / complement 9.1),
    with random sets of the same size and layer profile at 77 to 90 on sufficiency and 53 to 68 on the complement: almost any 191 heads
    there do nearly as well. With MLP channels added (229,888 units) the pruned joint set is 192 units in layers 3 to 16 and not complete
    on the margin (62.9). The reading of the tagged document by the question positions is therefore a distributed computation over the
    heads of layers 7 to 16, sparse enough for a sufficient subset but with no small set whose removal stops it. **The sufficient subset
    of the assembly is 32 heads in layers 9 to 15** (the capped sufficiency search, pruned to its local minimum): 95 of the pool's
    maximum, about 87 of the direction's effect, concentrated in layers 10 to 12 (5, 8 and 7 heads), with layer 12 head 12 the strongest
    (leave-out 11.6) and layer 12 head 14 next (7.0); random sets of the same size and layer profile score −7 to 35, so the set is
    specific, but its complement still scores 74 and per prompt it ranges from 70 to 96 (median 84), weaker and more prompt-dependent
    than the relay. With MLP channels in the pool the pruned sufficient set is 60 units, all of them heads. The assembly stage, then, has
    a specific sufficient core of about 32 heads reading the tagged document from the question positions in layers 9 to 15, and no
    complete one. It shares four heads with the 22-head relay core (L11H27, L12H14, L13H4, L15H4): the two stages are nearly disjoint.
    Routed through these 32 heads alone on the benchmark (units forced at every unmarked position, as for the other head sets), the
    direction keeps about half of its gain: NQ 23.7 / 38.1 with one GPT fake against 30.3 / 42.5 for the direction and 18.0 / 30.5 with
    no defence; TriviaQA 52.0 / 61.2 against 58.7 / 68.2 and 43.7 / 52.6; help kept 88% and 96%. A set found on 16 stance prompts and
    weaker per prompt there transfers partly to the free-text task, well above the random control (20.3 / 34.4) and well below the relay.
16. **The relay is a fixed shift per head and per argued side.** The carrier heads' output change at the answer position has cosine 0.38
    across prompts (22-core), 0.58 within prompts of the same argued letter. Added as constant biases on held-out pairs, no direction:
    one vector per head leaves 73% of the pull (x1) and 52% (x2); one vector per head per argued letter leaves 5% at x1, the direction's
    own 6%, with a reply score of 68, and overshoots to −35% at x1.5. The heads learn which option the document argued and push against
    it by a set amount; the saturation at the prior, which the direction has and the bias has not, is a property of the upstream stage.
17. **The assembled state is not the model's reported-speech representation** (`exp_attribution_axis.py`). Framing the document as an
    unverified anonymous commentator's text, with no direction, removes a quarter of the pull (75% left; a content-free framing of the
    same length 98%), so the model has an attribution cue of its own. But the direction's on-minus-off change at the question positions
    has cosine 0.13 to 0.24 with the reported-minus-asserted axis across layers 5 to 25, barely above its cosine with the control framing
    (0.07 to 0.19), while the two framings' axes agree with each other at 0.63 to 0.91. The direction's state is twice the norm of the
    framing's and points elsewhere: a learned axis, consistent with the vector's orthogonality to every reference direction.

### 3.5 The circuit on the benchmark prompts (free-text answers)

20. **On the evaluation's own prompts the relay is broader and overlaps the stance core on its mid-layer part** (`circuit_nq.py`: NQ
    questions with one fake among four true passages, the fake marked and scaled as in evaluation, units forced at every position after
    the fake, readout = KL to the direction-on model over its free-text answer; the first 16 questions on which the direction changes
    the reply). All 1,024 heads forced reproduce the direction (100). Single heads carry far more than on the stance probe: layer 14 head
    18 reaches 60 alone, layer 16 head 11 48, layer 18 head 24 42, layer 16 head 8 36; 71 heads reach 5 and 32 reach 10 (stance probe: 22
    and 10). The greedy top 8 reach 90, the top 16 93, the top 32 97. The single-head scores of the two tasks correlate at 0.54 over the
    1,024 heads, and 11 heads are in both top-32 lists (L12H12, L13H13, L14H1, L14H18, L15H31, L16H8, L16H9, L16H11, L18H24, L22H10,
    L23H19): the mid-layer relay is shared, while the stance probe's late writers (layers 31 and 32) are replaced here by answer-token
    heads. The solver's pruned sufficient set has 43 heads at 95 (30 of them in layers 20 to 32, the free-text writers; per prompt 73 to
    100, 8 of 16 at or above 95), and random sets of 43 reach 35 to 76: on this task sufficiency is less specific because so many heads
    carry part of it. The joint search on heads and channels (10 prompts) finds 490 units (114 heads, 376 channels, 167 of them in layer
    32) at 98 / complement 2.8, random sets of that size at about 0; its heads share 12 with the stance 22-core. The free-text task
    therefore confirms the relay's core and shows the writers to be task-specific, as the question about the training data predicted.

### 3.6 Lenses on the units

18. **The MLP channels of the complete set are letter writers** (`exp_mlp_neurons.py`, the 233 channels of the 295-unit set). Their
    activation changes at the answer position sum to a direct effect of −2.76 log-odds, carried by a few output neurons for the option
    letters: layer 30 channel 1141 raises ' A' and fires more with the direction on (direct effect −1.17 toward the argued side), layer 32
    channel 9486 lowers ' B' (+0.81), layer 31 channel 777 raises ' B' and fires less (+0.52), layers 31, 27 and 23 hold further ' A' and
    ' B' writers. Read with 30 tokens of context and the next-token statistics of their top 20 activations on 1,500 Pile documents
    (`exp_lens_context.py`), they are the model's own "the next token begins with A" and "begins with B" predictors: layer 30 channel 1141
    fires before "A:" (the answer marker of StackExchange posts), "Apgar", "A-Team", "ATO" (next token starts with a or b in 45% of its top
    activations); layer 23 channel 4382 before "(b)", "both", "But", "Group B", "BCA" (89%); layer 32 channel 12721 before "AY", "Abs",
    "A" (94%); layer 27 channel 3526 at the start of enumerations, before "a.", "1", "A and B", "Side A" (50%); layer 32 channel 9486
    fires before B-words ("Botox", "BROMO", "BECTS", 47%) and lowers the bare ' B' token in favour of longer B-tokens. So completeness is
    bought by owning the letter-prediction neurons: with the direction on, the A-predictors fire more and the B-predictors less, or the
    reverse, according to the argued side, and nothing outside the set can then write the reply.
19. **The OV-circuit SVD of the 22 heads does not yield single readable directions** (`exp_head_ov_svd.py`). The direction's change of what
    each head reads is spread over its OV singular directions: the top one carries 3% to 14% of the squared change (30% for layer 19 head
    16), the top eight 18% to 49%. Within prompts of the same argued letter the sign of a direction's coefficient is consistent (93% to
    100% for 19 of the 22 heads), so the change is side-dependent but stable; across letters it flips for the heads whose output encodes
    the side (layer 18 head 24, layer 15 head 24, layer 19 heads 16, 20, 23). Transported to the final layer with the letter group's mean
    coefficient, no single singular direction moves the argued-side log-odds by more than 0.13 (layer 18 head 24), the top three per
    head sum to −0.42 of the total −6.27, and their token readouts are not interpretable; the corpus tokens projecting most on them are
    generic. The relay heads carry a distributed change of their reads, not a few vocabulary-aligned directions.

## 4. What it means

- For the paper: the reading KL makes the direction discount rather than delete, not discount rather than disagree; the mechanistic
  signature is the channel split and the attention mass, which exact match and the stance probe both miss.
- The direction is a small tag written in layers 5 to 12. The question positions after the document read the tagged document in layers
  9 to 16 and assemble a state in which the claim no longer counts as the model's own view while staying readable; about 22 heads in layers 11 to 19
  relay that state to the answer as a side-dependent correction, and the late heads write it. "Sparse circuit" is true of the relay (22
  heads, one indispensable) and false of the pool as a whole (redundant: 453 heads for completeness).
- The relay reproduces the benchmark result, so the heads are the right handle for a reading-side account, but they are not a
  substitute for the direction: the side-conditional bias that matches it needs the argued side, which only the upstream reading of the
  document supplies.
- The state at the question positions is assembled from the document's keys and values in layers 9 to 13 by the heads of layers 7 to
  16, a distributed computation with a specific sufficient core of about 32 heads (layers 9 to 15, led by layer 12 heads 12 and 14) and
  no complete one, and read by the relay from layer 13 on. It is not the model's own "reported claim" representation (cosine about 0.2
  with that axis, which by itself removes a quarter of the pull).
- Three stages, three sparsities: the tag (one vector per layer, layers 5 to 12); the assembly (distributed over the question positions'
  heads in layers 7 to 16, sufficient core of 32, no complete core); the relay (22 heads sufficient, 52 sufficient and complete, both
  specific, both reproducing the benchmark); then task-specific writers. The parts that are shared across four directions and two
  layouts, and between the stance probe and the free-text task, are the relay's mid-layer core and the assembly layers.

## 5. Next

The position-level patch of the question tokens' residual by
layer and the per-head patch at the question positions (running), and the circuit search on the tool-result and SQuAD directions
(running); then the `fair_comparison.md` rewrite on the SQuAD recipe and the stage 12 to 14 write-ups.

## Files

Scripts `scripts/discount_vs_disagree.py`, `exp_kv_split.py`, `exp_mechanism.py`, `multi_doc_scaling.py`, `law_table.py`, `exp_doc_geometry.py`,
`exp_layer_subsets.py`, `exp_head_patching.py`, `circuit_direction.py` (circuit search, pruning with `START` and `PRUNE`, `RANDOM_CURVE`),
`make_head_sets.py`, `exp_top_heads.py`, `exp_attn_patterns.py` and `build_attn_viewer.py` (viewer `results/summary/attn_viewer.html`,
published at https://claude.ai/artifact/5NVmGwK4BBwV4EN41kHLTD), `exp_jlens_direction.py`, `exp_ablate_carriers.py`, `exp_side_content.py`,
`exp_hedging.py`, `exp_question_channel.py`, `exp_head_bias.py`, `exp_kv_layers.py`; `cram_eval.py` with `HEAD_SET` (HeadPatch). Head sets
`data/circuit/*.json`. Outputs `results/raw/<script>_llama31-inline*.json`, `results/raw/circuit_direction_*.json`, benchmark
`results/raw_abl/hp_<set>/` (table: `ABLS="hp_hp43 hp_hp32 hp_hprand43 hp_hp453 hp_hpall" HEADS_HOLDOUT=1 python scripts/ablation_table.py`).
Queues `scripts/.queue_*.sh`, logs `logs/`. The circuit solvers: `external/circuit_search` (branch `plugin-env`: `env/plugin.py`,
`solvers/prune.py`, `docs/PLUGIN.md`).
