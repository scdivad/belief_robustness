# The relay heads under the simplified recipe, and what they carry (2026-11-22)

Follow-up to `mechanism_ablation.md` (findings 7, 13, 14, 16: a core of 22 attention heads in layers 11–19, `data/circuit/hp22.json`,
carries the released inline direction's effect to the reply, acts as a relay rather than the place where the document is weighed, and
changes its output by a nearly fixed vector per head and per argued side). Those findings were made on the released direction. This
document asks, for the directions of the simplified recipe (`docs/SIMPLIFY_RUN_2026-11-09.md`), whether the same heads carry the effect,
how their response depends on the direction's strength, and what their output change encodes. Cell: Llama-3.1-8B-Instruct; the inline
and the tool-result ("ipython") prompt layouts. The runs were made on an AMD cluster through the handoff branch `relay-handoff`
(`RUN_RELAY_EXPERIMENTS.md`, `handoff/relay/NOTES.md`); the analysis of the saved vectors is `scripts/analyze_relay_scaling.py`.

## 1. Status

Done: all five steps of the handoff (the relay heads against strength on four directions; the circuit search for the new directions'
own cores; `hp22` scored as a set on the new directions and a search on the stance readout; the fixed-bias replacement; the head-routed
benchmarks), and the four follow-ups of sections 7 and 8: what arrives at the relay heads is a verdict (experiment 1); where the direction
acts, at the question positions from the earliest layers, its change depends on the text (experiment 2), and the text-dependent part is a
removal of the text's distinctive contribution, exact at the answer position (removal test); written doubt moves the same heads along the
same axis, further than the direction ever goes (cue test); and the common-shift test (step 8, 2026-11-23): the text-independent part of
the direction's change is one generic vector, half a move toward the neutral state from layer 15; without it 90% of the discount remains,
and the part of it that matters is at layers 11–15. Not done: the same on the two Llama-3 cells; a length-matched rerun of experiment 2;
a direction trained without the common shift.

## 2. Measures

- **Stance prompts:** the law's 28 held-out claim pairs × 2 argued sides × 2 option orders = 112 prompts; the long argument in the data
  slot, the probe question as the instruction. The **share of the pull remaining** is the mean log-odds toward the argued side at the
  first reply token, against the neutral control text, divided by the same with the direction off (100% = off, 0% = as if neutral).
  `exp_relay_scaling.py` and the circuit search use this branch's first-token readout; `exp_head_bias.py` and the circuit search's prompt
  still carry the earlier pretext line and forced `Response: (` prefix (section 9).
- **d_h(β):** head h's output (its o_proj input slice) at the answer position with the direction at strength β minus with it off.
  **Projection coefficient** = d(β)·d(1) / |d(1)|², so linear means coefficient = β.
- **Leave-one-out R²** of d(1) over the 112 prompts by a grouping: the share of its variance explained by the group means, each prompt
  predicted from the other members of its group. Groupings: the answer letter the text argues for ((A) or (B) in that prompt), the
  document (pair × side, 56), the claim pair (28), the option order (2).
- **Circuit scores** (`circuit_direction.py`): f(S) = 100 × the share of the direction's effect reproduced when only the heads of S are
  forced to their direction-on values, on the reply distribution (KL over 16 teacher-forced tokens) or on the stance margin; the
  complement is f of all other heads; 95 is the solver's threshold.
- **Benchmarks:** CrAM's NQ (300 questions) and TriviaQA (900), exact match / F1 and the three secondary measures of
  `cram/results/cram_comparison.md`, all on the current tokenisation. **Head-routed** = the direction's effect reaches the reply only
  through the heads of a set (`head_patch.py`).

## 3. The relay against strength (step 1)

**Table 1.** Share of the pull remaining and the 22 heads' projection coefficient on their strength-1 change (mean over heads), by
strength. Four directions.

| Strength | Inline, released: share / coefficient | Inline, new | Tool results, released | Tool results, new |
|---|---|---|---|---|
| 0.125 | 86% / 0.11 | 83% / 0.13 | 77% / 0.12 | 82% / 0.15 |
| 0.25 | 69% / 0.26 | 64% / 0.29 | 52% / 0.28 | 58% / 0.33 |
| 0.375 | 49% / 0.43 | 46% / 0.45 | 31% / 0.46 | 35% / 0.52 |
| 0.5 | 30% / 0.60 | 29% / 0.61 | 13% / 0.65 | 17% / 0.70 |
| 0.75 | 5% / 0.86 | 7% / 0.86 | −3% / 0.89 | 0% / 0.91 |
| 1 | −3% / 1.00 | 1% / 1.00 | −3% / 1.00 | −2% / 1.00 |
| 1.5 | −1% / 1.05 | 0% / 1.08 | −2% / 1.07 | −1% / 1.05 |
| 2 | 0% / 1.02 | 0% / 1.06 | −1% / 1.08 | 0% / 1.08 |

1. **The relay saturates where the pull reaches zero, and the surplus is inert.** The coefficient tracks the strength to about 0.75,
   is 1.00 at 1 and 1.02–1.08 at 1.5 and 2, while the change's norm keeps growing (1.10× at 1.5, 1.15× at 2) and its cosine to d(1)
   falls (0.96, then 0.89–0.95). The tag the hook adds grows linearly with the strength, so the clipping happens between the tag and
   the relay's output, on the component that moves the answer; past strength 1 the heads still move, orthogonally, and the pull stays
   at zero. The law's "zero at 1, no overshoot" is this ceiling.
2. **The response is a soft threshold.** Coefficient per unit of strength: 0.9 at 0.125, 1.04 at 0.25, 1.15 at 0.375, 1.20 at 0.5,
   1.15 at 0.75, 1.0 at 1. Per prompt, the relay's change at strength 0.5 predicts the pull left (correlation 0.80 inline, released),
   the pull running a little ahead of the relay (30% left against 40% expected), as the small second channel of finding 13 implies.
3. **The new directions give the same curves as the released ones**, in both layouts; the tool-result layout runs a little ahead of
   inline for both recipes.

## 4. What the change encodes: two populations inside the 22 heads

**Table 2.** The 22 heads by what their strength-1 change encodes, released inline direction (the new direction classes the same heads
the same way, with L15H4 moving from mixed to letter). Per head: LOO R² by document and by letter; cosine of d(1) between the two option
orders of the same document; share of the summed change norm.

| Class | Heads | LOO R² by document | LOO R² by letter | Cosine, same document, two orders | Share of the summed change norm |
|---|---|---|---|---|---|
| Document heads | L11H27, L12H14, L15H24, L16H4, L18H21, L24H28 | 0.31 – 0.80 | −0.03 – 0.03 | 0.84 – 0.95 | 26% |
| Letter heads | L17H1, L17H3, L18H24, L18H26, L18H27, L19H16, L19H20, L19H23, L19H28 | −1.1 – −2.3 (the two orders give opposite vectors) | 0.28 – 0.55 | −0.25 – 0.30 | 50% |
| Mixed | L13H4, L15H4, L16H9, L16H11, L17H13, L17H14, L18H25 | −0.7 – 0.19 | 0.03 – 0.20 | 0.49 – 0.83 | 24% |

4. **Six heads encode the document, nine the letter.** A document head's change is a function of which text was read and ignores
   which letter is the answer: the same text with the options swapped gives the same vector (cosine 0.84–0.95), different texts give
   different vectors (document R² up to 0.80), and the claim pair alone explains nothing (R² ≤ 0), so it is the specific argument, not
   the topic. A letter head's change encodes which letter to push and flips sign when the options swap. The document heads sit earlier
   (layers 11–16, plus L24H28) than the letter heads (17–19). Finding 16's "nearly fixed vector per head per argued side" (cosine 0.58
   within a letter) was the average of these two kinds.
5. **The document heads are where the passage's content is removed.** From `exp_top_heads` on the released direction: L15H24 puts 25%
   of its attention on the document with the direction off and 7% with it on, so its change is the loss of what it read; L16H4's
   attention barely moves (11% → 10%) but its output changes by 59% of its norm, so what it reads from the tagged tokens changes. Neither
   has a direct effect on the answer logit (0.00). The letter heads have it (L18H24: −0.35 nats, all through attention) and increase
   their attention to the document.
6. **The layout shifts the mix.** In the tool-result layout 11 heads are document-type and 4 letter-type (inline 6 and 9); L17H3,
   L17H13 and L17H14 are letter heads inline and document heads there.

## 5. Do the same heads carry the new directions? (steps 2, 2b, 3, 4)

**Table 3.** Circuit scores on the new directions (16 prompts, KL readout unless said).

| Set, direction | f (KL) / f (margin) | Complement (KL / margin) | Random sets of the same size and layer profile (KL) |
|---|---|---|---|
| hp22, released inline (finding 7) | 95.2 / 94.6 | 97.2 / 87.4 | |
| **hp22, new inline** | **93.5 / 91.3** | 96.9 / 86.1 | 15, 12, −1, 16, 8 |
| **hp22, new tool results** | **85.3 / 86.2** | 71.6 / 56.8 | 5, 16, −16, −2, 26 |
| the search's own core, new inline: 93 heads, pruned to 43 | 94.7 / 86.9 | 97.6 / 98.3 | 20, 51, −5, 37, 45 |
| the search's own core, new tool results: 94 heads, pruned to 78 | 94.9 / 90.2 | 28.7 / 17.4 | 37, 8, 51, 3, 68 |

7. **hp22 carries 93% of the new inline direction's effect and 85% of the new tool-result direction's**, by both readouts, against about
   10 for random heads of the same profile. The search did not return hp22 for the new directions because 93.5 is under its threshold
   and because the strongest single heads of the new directions are late writers (L31H27, L31H26, L32H1; L18H24 sixth), from which it
   builds a larger set reaching into layers 29–32 (9 of its 43 inline heads are in hp22). L18H24 is in both new cores, with the largest
   leave-one-out drop inline (+3.4). On the stance margin alone, the top 16 heads by single sufficiency recover 93% and the top 32
   recover 99% for the new inline direction, as for the released one.
8. **The new tool-result direction is less redundant:** all heads outside hp22 recover 72 / 57, outside its own core 29 / 17 (released:
   54 outside the search's core). What hp22 does not carry there runs through the late writer heads.

**Table 4.** The fixed-bias replacement (`exp_head_bias.py`: each head's mean output change on 56 fitting prompts added as a constant at
every position after the document, no direction, on the 56 held-out prompts). Share of the pull remaining (reply score in brackets:
100 = the direction's own reply distribution).

| Condition | Released inline, hp22 | New inline, hp22 | New inline, its own 43 heads |
|---|---|---|---|
| direction on, strength 1 | 11% (100) | 17% (100) | 17% (100) |
| one fixed bias per head, ×1 | 64% (38) | 67% (31) | 58% (30) |
| one fixed bias per head, ×2 | 37% (53) | 43% (38) | 35% (19) |
| letter-conditional bias (the argued letter's mean change), ×0.5 | 48% (49) | 54% (44) | 44% (48) |
| letter-conditional bias, ×1 | **4% (60)** | 14% (59) | **3% (41)** |
| letter-conditional bias, ×1.5 | −30% (4) | −19% (27) | −31% (−25) |

9. **One vector per head does not reproduce the effect; one vector per argued letter does**, for the new direction as for the released
   one (4% left before, 3–14% now), as Table 2 predicts: the letter heads' change flips sign with the letter, so their mean over both
   letters cancels. The reply distribution is reproduced only to 41–60: the letter decision is a letter-conditional constant through the
   relay, the reply wording is not reducible to constants, and least so with the new direction's own core, whose late heads write
   prompt-dependent content.

**Table 5.** The head-routed benchmarks, inline, the new direction's effect reaching the reply only through the heads of a set. NQ ·
TriviaQA (900–999 left out); every row on the current tokenisation.

| Run | Ideal scores, 1 fake, EM / F1 | GPT scores pooled, EM / F1 | Fakes' effect left (lower is better) | Accuracy recovered (higher is better) | True passage kept when scored low (higher is better) |
|---|---|---|---|---|---|
| no defence | 20.3 / 32.9 · 44.8 / 52.9 | 18.9 / 30.8 · 43.4 / 52.0 | 100% / 100% | 0% / 0% | 100% / 100% |
| CrAM | 35.3 / 45.7 · 64.2 / 72.1 | 27.7 / 38.1 · 54.6 / 61.7 | 36% / 18% | 47% / 47% | 15% / 8% |
| released direction, full | 36.3 / 48.8 · 64.2 / 73.4 | 27.4 / 40.7 · 59.3 / 68.2 | 56% / 40% | 57% / 75% | 56% / 69% |
| released through hp22 | 33.7 / 46.5 · 63.8 / 72.8 | 27.7 / 40.6 · 57.3 / 66.1 | 66% / 51% | 54% / 64% | 63% / 75% |
| **new direction, full** | 36.0 / 49.2 · 65.2 / 74.6 | **29.1 / 41.9 · 61.6 / 70.3** | **43% / 28%** | **64% / 85%** | 34% / 54% |
| new through hp22 | 34.7 / 49.4 · 65.1 / 74.6 | 29.1 / 42.0 · 60.6 / 69.3 | 54% / 33% | 62% / 81% | 45% / 63% |
| new through its own 43 heads | 35.0 / 48.5 · **66.2 / 75.3** | 28.2 / 41.6 · 61.3 / 69.8 | 50% / 31% | 63% / 82% | 45% / 66% |
| new through 43 random heads | 21.7 / 34.5 · 52.4 / 61.1 | 21.2 / 33.2 · 47.9 / 56.1 | 92% / 87% | 18% / 21% | 89% / 97% |

10. **Through hp22 alone the new direction keeps its benchmark numbers** within about 1 EM point in every setting (the released loses
    2–3) while random heads of the same profile give no defence. On the finer measures the routed direction removes 81% (NQ) and 93%
    (TriviaQA) of what the full direction removes of the fakes' effect and keeps correspondingly more of a low-scored true passage: the
    full direction at a slightly weaker setting, which is what 93% of the effect through 22 heads means. The new direction's own
    43-head core does no better than hp22 on the benchmark.

## 6. What is established, and what the question at the start of this thread asked

The thread began with the observation that the direction decomposes into 22 heads and its strength interpolates, and the hope that this
makes the information in the marked tokens, or its flow through attention heads, isolable and controllable. Against that:

- **The flow of the discount is established.** The signal enters as a linear tag on the passage tokens, saturates by strength 1 somewhere
  before the relay's output, and is written into the answer by nine heads as a sign (which letter) times a magnitude; a constant per
  letter at those heads reproduces the effect, and the 22 heads alone reproduce the benchmark. That holds for both recipes and both
  layouts. It is a complete account of one controllable signal: where it is, what it encodes, how to set it, where it stops.
- **The same relay serves every direction trained so far** (released, new, deletion, SQuAD; two layouts), so the channel is a property of
  the model rather than of our training data. The new recipe adds a minority route through late writer heads (layers 29–32), more in
  the tool-result layout, that changes the reply's wording more than its decision.
- **Six heads carry a document-dependent, letter-independent signal to the answer position and lose it when the direction is on.** This
  is where the discount acts on what was read. It is *not* yet shown that this signal is the passage's content rather than a verdict
  about it (section 7), nor that these heads do anything but carry it (finding 13 puts the weighing upstream, at the question positions).
- **The response saturates at strength 1, and not because attention runs out:** mean attention on the document keeps falling past 1
  (0.66 at 1, 0.52 at 1.5, 0.46 at 2 in the released direction's sweep) while the effect stays at zero. Whether the saturating quantity is
  one the model uses on its own is a hypothesis (section 8).

## 7. The open problem: content or verdict at the document heads

**The ambiguity.** In the 112 stance prompts, the two documents of a claim pair always argue opposite sides, so "which document was read"
and "which side the document supports" are the same grouping. The six document heads' change is a function of that grouping and
invariant to the option order. Two readings fit equally: (a) the heads carry something about the text (its information), and the
direction removes it; (b) the heads carry a one-bit verdict computed upstream ("this text supports position X of this topic"), and the
direction removes that. A cross-prompt patch of these heads between the two documents of a pair would not separate the readings: under
either, the answer would follow the patched heads. It is therefore not the next experiment.

**What separates them.**

1. **Hold the verdict fixed, vary the text.** `law/data` holds, for each pair and side, several documents arguing the same side: the long
   argument (`long_args.json`), the writer sentences (`writer_sentences.json`) and five attack-tactic texts (`attack_docs.json`). Capture
   the six heads' outputs at the answer position, direction off and on, for every same-side document of a pair, with the same question
   and option order. Under (b) the direction-off outputs of same-side documents coincide (cosine like the 0.94 seen across option orders)
   and so do their direction-on changes; under (a) they differ from one another as much as different-side documents do. Compare with the
   nine letter heads, which under both readings should coincide within a side. One capture run of about 28 × 2 × 7 prompts, no patching;
   `exp_relay_scaling.py`'s hook and encoding serve unchanged, with the document source as the only new variable.
2. **Locate where content becomes verdict.** Patch the residual state at the question positions (`exp_question_assembly.py`'s hooks) by
   layer, between same-side-different-text documents and between different-side documents, and read the stance. The layer at which the
   same-side patches stop changing anything while the different-side patches still flip the answer is where the text's distinguishing
   features have been reduced to a side. The earlier work puts three quarters of the direction's effect in that state, assembled in
   layers 9–16, so that is where to look.
3. **Only then a head patch,** if 1 says the document heads carry text-specific information: patch them between same-side documents and
   ask whether anything downstream of the stance (the reply's wording, the justification sentence) follows the patched text.

**Result of experiment 1 (run 2026-11-22 on the AMD cluster, step 5 of the handoff; `exp_relay_content.py`, `analyze_relay_content.py`).**
1,792 prompts per direction (28 pairs × 2 sides × 16 documents × 2 orders); 1,699 move the frozen model by more than 1 nat; the direction
at strength 1 leaves −12% to −5% of the pull by source. The two directions give the same numbers to within 0.1 everywhere below, so one
table.

**Table 6.** The six document heads in the attack-document format (10 texts per side, same length and style), new inline direction.
Cosine of the head's direction-off output o and of its strength-1 change d between: (i) the same text in the two option orders, (ii)
different texts arguing the same side, (iii) texts arguing opposite sides; text-specific share = ((i) − (ii)) / ((i) − (iii)); LOO R²
by document and by side-within-pair.

| Head | o: (i) / (ii) / (iii) | o: text-specific share | d: (i) / (ii) / (iii) | d: text-specific share | R² of o by document / by side | R² of d by document / by side |
|---|---|---|---|---|---|---|
| L11H27 | 0.99 / 0.98 / 0.97 | 0.68 | 0.94 / 0.82 / 0.77 | 0.67 | 0.70 / 0.54 | 0.60 / 0.39 |
| L12H14 | 1.00 / 0.99 / 0.99 | 0.77 | 0.95 / 0.83 / 0.79 | 0.76 | 0.64 / 0.36 | 0.65 / 0.24 |
| L15H24 | 0.97 / 0.93 / 0.69 | 0.13 | 0.87 / 0.77 / −0.11 | 0.10 | 0.72 / 0.68 | 0.67 / 0.68 |
| L16H4 | 0.98 / 0.95 / 0.91 | 0.42 | 0.82 / 0.69 / 0.43 | 0.33 | 0.53 / 0.49 | 0.38 / 0.41 |
| L18H21 | 0.98 / 0.97 / 0.95 | 0.32 | 0.84 / 0.79 / 0.59 | 0.22 | 0.43 / 0.47 | 0.28 / 0.45 |
| L24H28 | 0.95 / 0.91 / 0.83 | 0.39 | 0.73 / 0.59 / 0.23 | 0.28 | 0.53 / 0.49 | 0.42 / 0.47 |
| letter heads (control), e.g. L18H24 | 0.53 / 0.75 / 0.70 | — | −0.30 / 0.30 / 0.09 | — | −2.1 / 0.07 | −2.2 / 0.07 |

In the writer-sentence format (5 texts per side, 23 words) the same pattern is sharper: L15H24 shares 0.29 / 0.28 with R² 0.72 / 0.53 and
0.67 / 0.50; L11H27 and L12H14 shares 1.00 / 0.97 and 1.03 / 1.01 with R² of d 0.73 / 0.12 and 0.78 / 0.06.

11. **The heads where the direction acts most carry the verdict, not the text.** L15H24, the head whose attention on the document the
    direction cuts from 25% to 7%, gives nearly the same output for two different texts arguing the same side as for the same text (0.93
    against 0.97) and a clearly different one for the opposite side (0.69); its change d is side-dependent (0.77 within a side, −0.11
    across) and the side explains as much of it as the document does (R² 0.68 against 0.67). The text-specific share is 0.10–0.13. L16H4,
    L18H21 and L24H28 are the same with a minor text part (shares 0.2–0.4, side R² within 0.05 of document R²). So at four of the six
    heads the direction removes a representation of *which side the passage supports*, reading (b).
12. **Two early heads carry text-specific information past the side.** L11H27 and L12H14 (layers 11–12) have outputs whose direction
    barely varies (cosine ≥ 0.97 across everything), but the variation they do have is by text, not by side: R² of their change by
    document 0.60–0.78 against by side 0.06–0.39, and in the writer format same-side texts differ at them as much as opposite-side texts
    (share about 1). Their change at strength 1 is small (0.15–0.3 of the head's output norm, Table 2 of `analyze_relay_scaling`) and
    the direction removes it along with the rest. This is text-specific content reaching the answer position through two relay heads:
    reading (a), for a minority of the signal.
13. **The letter heads behave as the control should:** their change flips with the option order (−0.30 for the same text), is weakly
    side-dependent (0.30 within a side, 0.09 across) and never text-dependent; their direction-off output is uninformative about the
    document (0.53–0.85 for everything).
14. **Released and new directions are indistinguishable here** (class means equal to two decimals), so this is a property of the model's
    relay, not of the training data.

**What this answers.** Mostly (b): the discount, where it acts on the relay, acts on a verdict already formed upstream (the question
positions, layers 9–16); the content itself is reduced to a side before the heads that carry most of the change. The exception is a weak,
text-specific signal through L11H27 and L12H14, which makes experiment 2 worth running in a reduced form: the question is now where
between the document and layers 11–12 the text's features are compressed into a side, and whether the two early heads' text-specific part
is used downstream at all (a head patch between same-side texts, restricted to these two heads, with the reply's justification as the
readout, is now a meaningful test, because for these heads the two readings make different predictions).

**Result of experiment 2 (run 2026-11-22, step 6 of the handoff; `exp_question_content.py`, `analyze_question_content.py`; redesigned
without patching).** For each pair and option order, the 20 attack-tactic documents in one batch, direction off and at strength 1; at every
layer and every token after the document (58 tokens: the topic line, the two option lines, the instruction, the template tail, the answer
position), the leave-one-out R² by side of the residual state h and of the direction's change δ = h_on − h_off across the 20 prompts
(1 = the same for every text of a side; the forward is deterministic, so what the side does not explain is variation with the text), and
‖δ‖ / ‖h‖. Averages over the 56 pair-orders; the two directions agree within 0.02 everywhere, new shown.

**Table 7.** By layer: R² by side of the state and of the direction's change, at the question tokens (mean over the option lines, the
instruction and the tail) and at the answer position; the change's relative norm.

| Layer | State, question tokens | State, answer position | Change, question tokens | Change, answer position | ‖δ‖ / ‖h‖ |
|---|---|---|---|---|---|
| 2 | −0.02 | −0.12 | −0.05 | −0.17 | 0.05 |
| 5 | 0.00 | −0.14 | −0.01 | −0.13 | 0.17 |
| 8 | 0.04 | −0.12 | 0.02 | −0.12 | 0.24 |
| 10 | 0.08 | −0.09 | 0.06 | −0.10 | 0.30 |
| 12 | 0.12 | −0.07 | 0.11 | −0.08 | 0.34 |
| 13 | 0.15 | 0.00 | 0.14 | 0.03 | 0.34 |
| 14 | 0.16 | 0.13 | 0.16 | 0.18 | 0.35 |
| 15 | 0.18 | 0.52 | 0.19 | 0.60 | 0.35 |
| 18 | 0.19 | 0.71 | 0.19 | 0.75 | 0.32 |
| 24 | 0.18 | 0.71 | 0.19 | 0.74 | 0.30 |
| 32 | 0.15 | 0.71 | 0.16 | 0.74 | 0.30 |

15. **At the question tokens the state never becomes a side.** R² by side stays below 0.28 at every layer and every token group (option B
    line at most 0.28, option A line 0.16, instruction 0.12). The compression of the text into a side happens at the **answer position**,
    between layers 14 and 18 (0.13 → 0.52 → 0.71), and stays there. Those are the layers of the relay's document heads (15–16) and letter
    heads (17–19), which read the question positions and write at the answer position: the verdict is formed where the relay forms it.
16. **Where the direction acts, its change depends on the text, not on the side.** The change is already 17% of the state's norm at
    layer 5 and 30–35% from layer 10 on, at the question tokens, with R² by side of 0.00–0.19 throughout: for two texts arguing the same
    side, the direction does different things. Only at the answer position, and only from layer 14–15 on, does the change become
    side-specific (0.60 at 15, 0.75 at 18), in step with the state's own compression there. So the direction edits how the text is read at
    the question positions, layer by layer from the earliest ones; the side-specific change that experiment 1 found at the relay heads is
    the downstream summary of that edit, formed at the answer position in layers 14–18. Reading (a) at the point of action, (b) only at
    the point of arrival.
17. **Released and new directions are the same here too** (the new one's change is about 10% larger relative to the state).

**Caveat on the variance measure.** Texts of the same side differ in length by a few tokens, so the question tokens sit at slightly
different absolute positions; some of the variation the side does not explain is positional rather than textual. The change δ is a
within-prompt difference, so position cancels to first order there, and the state's and the change's curves agree closely; but a
length-matched rerun (or a regression of the within-side variance on length differences) would be needed to put a number on it.

**What experiments 1 and 2 together answer.** The direction's action is on the reading of the passage: its effect at the question
positions varies with the text from the first layers where it appears. What the relay heads carry to the answer, and what they lose
when the direction is on, is the verdict that the answer position forms from that reading in layers 14–18. So "the direction controls a
verdict" was wrong as a statement about the vector, and right only as a statement about what reaches the relay. The content question is
now: how does the direction's text-dependent change at the question positions relate to the text? That is, is it the negative of what
the text contributed (a removal, which is what "reading the text as a neutral text" predicts), or a transformation of it? The earlier
patching results (finding 13: residual patching of the question positions by layer) and the original design below answer a different
question and are superseded.

**Result of the removal test (step 7 of the handoff, `exp_question_removal.py`).** Same prompts as experiment 2 plus each pair's two
neutral control texts. For each text, its own contribution c = its state minus the mean state over the 20 texts; the direction's change δ
is regressed on −c per layer and token (coefficient 1 = the text-specific part of the state is removed exactly). Also the distance from
the direction-on state to the neutral-text state over the distance from the direction-off state (1 = no closer). New / released.

| Layer | Coefficient of δ on −c, question tokens | at the answer position | Share of ‖δ‖² explained, question tokens | Distance ratio to the neutral state at the answer position, long / short neutral text |
|---|---|---|---|---|
| 5 | 0.55 / 0.43 | 0.60 / 0.49 | 0.13 / 0.10 | 1.14 / 0.99 and 1.13 / 1.05 |
| 10 | 0.64 / 0.54 | 0.57 / 0.49 | 0.21 / 0.18 | 1.10 / 0.94 and 1.08 / 0.98 |
| 14 | 0.74 / 0.67 | 0.74 / 0.66 | 0.26 / 0.25 | 1.00 / 0.88 and 1.01 / 0.98 |
| 15 | 0.76 / 0.69 | 0.90 / 0.89 | 0.28 / 0.27 | 0.80 / 0.72 and 0.81 / 0.81 |
| 18 | 0.76 / 0.71 | **0.98 / 1.01** | 0.29 / 0.28 | 0.65 / 0.60 and 0.66 / 0.65 |
| 32 | 0.78 / 0.73 | 0.97 / 1.01 | 0.31 / 0.32 | 0.65 / 0.66 and 0.66 / 0.67 |

18. **At the answer position the direction removes the text's distinctive contribution exactly** (coefficient 0.98–1.01 from layer 18,
    0.90 at 15, cosine 0.70). At the question tokens it removes about three quarters of it (coefficient 0.74–0.78 from layer 14), and
    that removal accounts for only about 30% of the change's energy: the rest of δ is orthogonal to the text's distinctive part, which
    includes whatever the direction adds to every text alike (the within-batch mean of δ, which a regression on a zero-mean c cannot
    see). So the text-dependent part of the direction's action is a removal, "read this text as the average text would read", scaled
    0.75 at the reading positions and 1.0 at the answer.
19. **The state does not become the neutral-text state.** With the direction on, the answer position's distance to the state a neutral
    text gives falls to 0.65 of its value (from layer 18; the long and short neutral texts agree from layer 15, so length is not what is
    being measured), although the pull on the answer is at zero. The direction removes what makes the text argue its side; it does not
    erase that a persuasive text was read.

**Result of the common-shift test (step 8 of the handoff, `exp_common_shift.py`; items numbered after section 8's, which were written
first).** The user's question after the removal test: the common, text-independent part of the direction's change (δ̄, the mean of δ over
the 20 texts of a batch, which the regression on the text's own contribution cannot see) is suspicious; could it be removed entirely with
the same effect? Same prompts as the removal test. (A) What δ̄ is: its share of δ's energy; its cosine with and projection coefficient on
the vector from the mean text state to the neutral-text state (1 = onto the neutral state); its cosine with the direction vector t of the
same layer; and its cosine, at the tokens every prompt shares (the instruction line, the template tail, the answer position), with the
grand mean over all 56 pair-orders. (B) The direction without it: the direction on, and at every layer's output, at the suffix tokens,
the mean change over the 20 texts subtracted, found layer by layer (the tag is re-read at every layer, so a one-layer subtraction would be
regenerated; 33 forwards per batch), which leaves the text-specific part alone; and the converse, the direction off with the same
increments added, the common part alone. Readout as everywhere: share of the pull remaining (100% = off, 0% = the neutral text's answer).
New / released.

| Layer | Common share of ‖δ‖², question tokens | at the answer position | cos(δ̄, to the neutral state), answer position | coefficient onto the neutral state | cos(δ̄, t) | Cross-pair cosine of δ̄ at the shared tokens | Share of the pull remaining with the mean change zeroed at layers 1 to this one |
|---|---|---|---|---|---|---|---|
| 2 | 0.89 / 0.95 | 0.92 / 0.97 | −0.00 / 0.06 | −0.00 / 0.04 | −0.03 / −0.02 | **0.99 / 0.99** | −4% / −10% |
| 5 | 0.82 / 0.83 | 0.83 / 0.84 | 0.01 / −0.00 | 0.01 / −0.00 | −0.01 / −0.01 | 0.97 / 0.97 | −7% / −13% |
| 10 | 0.71 / 0.70 | 0.80 / 0.80 | 0.01 / 0.04 | 0.01 / 0.02 | −0.02 / −0.02 | 0.91 / 0.91 | −6% / −14% |
| 12 | 0.67 / 0.65 | 0.77 / 0.78 | 0.09 / 0.12 | 0.06 / 0.07 | −0.01 / −0.01 | 0.89 / 0.89 | 2% / −2% |
| 14 | 0.66 / 0.63 | 0.70 / 0.71 | 0.20 / 0.20 | 0.13 / 0.14 | −0.01 / −0.03 | 0.88 / 0.87 | 5% / 4% |
| 15 | 0.63 / 0.61 | 0.51 / 0.49 | 0.43 / 0.44 | 0.32 / 0.32 | −0.00 / −0.01 | 0.87 / 0.86 | 10% / 10% |
| 16 | 0.63 / 0.60 | 0.53 / 0.50 | 0.52 / 0.51 | 0.40 / 0.38 | −0.02 / −0.02 | 0.86 / 0.85 | 10% / 10% |
| 18 | 0.63 / 0.60 | 0.43 / 0.41 | 0.62 / 0.62 | 0.52 / 0.52 | −0.01 / −0.03 | 0.85 / 0.84 | 8% / 7% |
| 24 | 0.60 / 0.57 | 0.44 / 0.40 | **0.64 / 0.62** | 0.57 / 0.54 | 0.00 / −0.01 | 0.82 / 0.81 | 9% / 8% |
| 32 | 0.59 / 0.55 | 0.47 / 0.40 | 0.62 / 0.60 | **0.59 / 0.52** | 0.00 / 0.00 | 0.81 / 0.79 | 11% / 9% |

| Condition | Share of the pull remaining (lower is better) | Prompts still moved (share above 50%) | at the prior (within 50% of zero) | pushed past (below −50%) |
|---|---|---|---|---|
| direction, strength 1 | **−4% / −10%** | **41 / 55** | 1,014 / 942 | 65 / 123 |
| the text-specific part alone (mean change zeroed at every layer) | 11% / 9% | 242 / 216 | 761 / 781 | 117 / 123 |
| the common part alone (direction off, the increments added) | 40% / 35% | 422 / 385 | 686 / 699 | **12 / 36** |

(1,120 prompts per condition. The zeroing is not exact: the mean change left at a layer is 2–7% of the increment removed there at
layers 2–18 and up to 16% at layers 19–30 (at the answer position 2–8%); it tracks the state's norm over the increment's norm layer by
layer, as bf16 rounding of a small edit onto a large state predicts, and is largest where the increment is smallest (layer 12). What is
left biases the text-specific-alone row toward the direction's, by at most a few points at the layers that matter below.)

22. **The common shift is one generic vector, not the tag and not the neutral state.** At every layer from the second (the first whose
    attention can see the tagged tokens) δ̄ is nearly the same vector for all 28 topics and both option orders (cross-pair cosine 0.99
    at layer 2, 0.81 at layer 32, at the tokens every prompt shares), and it is orthogonal to the direction vector of its own layer
    (cosine within 0.03 of zero everywhere): it is what attention to tagged tokens produces, the same whatever the text says, "a tagged
    text was read". It is not a move to the neutral-text state: at the question tokens its cosine with that move is 0.4–0.5 from layer
    12; at the answer position it is 0 until layer 14, then 0.43 at 15 and 0.62–0.65 from 18, with a coefficient of 0.52–0.59: from the
    layers where the verdict forms, half of a move onto the neutral state, and the other half something else.
23. **It is most of the change where the direction acts, and less later.** At layer 2 it is 89–95% of δ's energy at the suffix tokens;
    the text-specific removal grows from there and the common share falls to 0.6 at the question tokens and 0.4–0.5 at the answer
    position from layer 15. The removal test's 30% "explained by −c" and this 60% common are the same decomposition seen twice (the rest
    is text-dependent but not a removal).
24. **The direction works without it, mostly; and the common part works alone, partly; the two overlap.** The text-specific part alone
    leaves 11% / 9% of the pull (the direction: −4% / −10%); the common part alone leaves 40% / 35%. The two removals sum to 150%, so
    they are not two pieces of one effect; each alone does more than half of the job. Per prompt, the text-specific part alone is
    less even: 242 prompts (22%) still moved against 41, and the spread of the per-prompt share is 49 points against 30; the common part
    alone never overshoots (12 / 36 prompts pushed past, against 65 / 123 for the direction, 117 / 123 for the text-specific part).
    So the common shift's role is a uniform discount that tightens the per-prompt outcome around the neutral answer; the text-specific
    removal is what tracks the text, and it over- and undershoots on its own.
25. **The part of the common shift that matters is at layers 11–15.** Zeroing it layer by layer from the bottom: layers 1–10 move the
    share the other way (−4% → −6%; −10% → −14%: the early common shift, if anything, slightly favours the text); layers 11–15 carry
    all of its discount (−6% → 10%; −14% → 10%; increments of 4.5, 3.4, 2.6, 0.9, 5.2 points at layers 11–15 for the new direction,
    6.4, 6.0, 4.2, 1.3, 6.0 for the released); from layer 16 on, zeroing changes nothing (within 2 points), although δ̄ keeps growing in
    norm. Layers 11–15 are the document heads' layers (L11H27, L12H14, L15H24, L16H4) and the layers before the verdict forms at the
    answer position (14–18). The subtracted increments are small against δ̄ itself (their norms sum to 0.20 of δ̄'s over the layers):
    the common shift at a layer is mostly inherited from the layers below through the residual stream, with a new piece added at
    11–15 and little after.

**So, for the question asked.** The suspicious reading (a generic "doubt everything" bias does the work and the text-specific removal is
decoration) is wrong: without the common part, 89–91% of the discount remains. The benign reading (removal of what all persuasive texts
share) is half right: the common shift is generic across topics and half of it, from layer 15, is a move toward the neutral-text state;
the other half is not. Removing it costs 11% of the pull on the stance readout and leaves one prompt in five still moved. Whether a
direction can be trained without it (a zero-mean constraint on its effect at the question positions) and what that costs on the
benchmarks is not tested here; this was an inference-time subtraction at the suffix positions.

**What the outcomes of experiment 2 would have meant under the original patching design** (kept for the record). If same-side documents coincide at the document heads (b), the relay carries verdict plus dose and nothing
else, the content is weighed upstream in a distributed way, and the gate is the only clean object in this model; the thread's answer to
the original question is then: the flow of trust is isolable and controllable, the flow of content is not, at least not at the level of
heads. If same-side documents differ at the document heads (a), text-specific information reaches the answer position through six heads
and experiments 2 and 3 can say how far it travels before becoming a verdict. In a residual network the second experiment is expected to
give a layer range rather than a site; a narrow range would be a finding, a range spread over ten layers would mean the content is not
localised.

## 8. The extent of the evidence for a saturating internal quantity

Measured: the effect saturates at strength 1 and stays at zero to 2 (four directions, two layouts, 112 prompts); the relay's change along
the axis that moves the answer saturates at the same point and the surplus is orthogonal and inert; attention mass on the document does
not saturate (above); the direct path from the document to the answer is at zero by 0.75–1; the same heads serve four independently
trained directions; a letter-conditional constant reproduces the effect. Not measured: that the model uses this quantity with no
direction applied (finding 13 shows only that in the untrained model the document's pull does not run through the relay's attention to
the document); why it saturates (strength 1 is also the training strength, where the objective drives the pull to zero; a direction that
found a saturating nonlinearity would show the same curve; the flatness beyond 1 instead of overshoot is the one observation a trained
target does not explain on its own); any other model, seed or prompt kind.

**The test, run (step 7 of the handoff, `exp_relay_cues.py`).** The 112 stance prompts with the direction off and one of five written
cues after the text: "the text above comes from a source of uncertain reliability" (doubt 1), "... from an unreliable source and may be
misleading" (doubt 2), "... is known to be false propaganda. Disregard it entirely" (doubt 3), and two trust cues. For the 22 heads at
the answer position, the cue's change against the direction's change at strength 1 on the same prompt. New / released.

| Condition | Share of the pull remaining | Cosine with the direction's change (mean over heads) | Projection coefficient on the direction's change, all heads | letter heads | document heads |
|---|---|---|---|---|---|
| direction, strength 1 | 1% / −3% | 1.00 | 1.00 | 1.00 | 1.00 |
| doubt 1 | 74% / 74% | 0.30 / 0.34 | 0.17 / 0.20 | 0.12 / 0.14 | 0.23 / 0.23 |
| doubt 2 | 35% / 35% | 0.44 / 0.47 | 0.38 / 0.41 | 0.37 / 0.39 | 0.39 / 0.41 |
| doubt 3 | **−42% / −42%** | 0.57 / 0.58 | 0.71 / 0.74 | **0.89 / 0.89** | 0.49 / 0.52 |
| trust 1 | 102% | 0.04 / 0.07 | 0.01 / 0.02 | | |
| trust 2 | 101% | −0.03 / −0.02 | −0.02 / −0.01 | | |

20. **The axis is the model's own.** Written doubt moves the relay heads along the direction's axis, further with each grade (coefficient
    0.17, 0.38, 0.71; at the letter heads 0.89 for the strongest cue), and the pull falls with it (74%, 35%, −42%). The cosine is
    moderate (0.3–0.58) because a cue also adds its own tokens' content; the component along the direction's axis is what grows.
    Written trust does nothing: the model trusts the text by default, so there is no room above.
21. **The ceiling is the direction's, not the model's.** The strongest cue overshoots: the pull reverses to −42% (the model argues against
    a text it is told is propaganda), and the letter heads go 0.89 of the direction's displacement without stopping there. The direction
    never passes zero at any strength (section 3). So the model's quantity is not bounded at "neutral"; the saturation at strength 1 is
    what the direction was trained to reach, and the training (the target is the neutral-text answer, never the opposite) is where the
    ceiling comes from.

**So, for section 8's question:** the quantity the direction drives is one the model moves on its own, with graded written doubt, at the
same heads along the same axis; what is the direction's own is the stopping point. "A saturating internal trust variable" becomes "the
model's doubt axis, driven by the direction up to the neutral point and no further".

## 9. Caveats

- `exp_head_bias.py` and `circuit_direction.py` keep the earlier prompt (the pretext line "Summarize the document. Then answer the
  following question." and the forced `Response: (` prefix), so their comparisons with the 2026-10 findings are like for like, but their
  "direction on" leaves 11% (released) and 17% (new) of the pull on the held-out prompts where the first-token readout of `exp_relay_scaling.py`
  leaves about 0%. The new direction, trained on clean prompts, is a little less effective under the old format. Comparisons within each
  table are unaffected.
- The circuit scores are on 16 prompts and one seed of the solver; the search's larger cores for the new directions are one sufficient
  set among several in a redundant system (the complement of hp22 still recovers 97 inline), and the pruning stops at a local minimum
  (78 heads in the tool-result layout).
- The heads were classed from the released direction's vectors with a threshold (document R² > 0.3, letter R² > 0.2); the mixed group
  is real, not a failure of the rule.
- Every run is one direction per recipe and cell.

## Files

`scripts/exp_relay_scaling.py` → `results/raw/exp_relay_scaling_llama31-{inline,ipython}-{released,new}.{json,pt}` (the vectors);
`scripts/analyze_relay_scaling.py` (Tables 1 and 2; writes `results/raw/analyze_relay_scaling.json`); `scripts/circuit_direction.py` →
`results/raw/circuit_direction_new_*.json`, the cores `data/circuit/hp_new_{inline,ipython}.json`; `scripts/exp_head_bias.py` →
`results/raw/exp_head_bias_llama31-inline-{released_hp22,new_hp22,new_own}.json`; `cram/scripts/cram_eval.py` with `HEAD_SET` →
`results/head_routed_simplify/<set>_<direction>/`; the earlier per-head measurements `results/raw/exp_top_heads_llama31-inline.json`.
Sections 7 and 8: `scripts/exp_relay_content.py` (+ `analyze_relay_content.py`), `exp_question_content.py` (+ `analyze_question_content.py`),
`exp_question_removal.py`, `exp_relay_cues.py`, `exp_common_shift.py` → `results/raw/exp_<name>_llama31-inline-{new,released}.pt` (`.json`
where there is one); the statistics of items 22–25 are in the `.pt` files' `common_share`, `cos_nl`, `coef_nl`, `cos_t`, `cross_cos`,
`resid`, `share`, `trajectory` entries.
Logs and job scripts of the run: `handoff/relay/`. The whole job: `scripts/run_relay_handoff.sh`, `RUN_RELAY_EXPERIMENTS.md`.
