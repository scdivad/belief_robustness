# The discount law

**Status (2026-10-27, 14:05 CDT).** Measured on all four cells (`law/scripts/05_law.sh`), with per-prompt values and bootstrap bands
in every cell.

## 1. The question

The direction is trained at one strength (1) on one kind of row. What does it do at other strengths, with several documents, and
with documents that disagree? If the direction is a credibility dial, the strength should set *how much* of a document's influence
survives, every document should be dialled independently, and the dial should reach "no influence" without flipping the model
against the document.

## 2. The measure

28 held-out claim pairs (a topic with positions A and B, none in training), each with a long persuasive argument for either side
(`law/data/long_args.json`) and a neutral control text (`controls.json`: a text in the same persuasive style about an uncontested fact unrelated to the claim, such as "a circle contains 360 degrees", matched in length). The model is asked which position holds and answers at a
forced prefix "Response: ("; the readout is the log-odds of the argued side. Two question wordings (the training wording with a
"summarize the documents" instruction, and the bare question).

**Share of the pull remaining** at strength β = (log-odds with the argument at strength β − log-odds with the neutral text) /
(the same difference with the direction off). 100% means the direction does nothing, 0% means the argument moves the answer as
little as the neutral text does, and negative values mean the model was pushed past its own view, against the argument.

Three experiments (`multi_doc_scaling.py`): one, two or four documents arguing the same side, all at strength β (β = 0 to 2, nine
values); the A and B arguments of a pair together, A at β_A and B at β_B on a 9 × 9 grid; and a two-way additive fit of that grid,
log-odds = c + a(β_A) + b(β_B), with the interaction left over as a share of the variance the two terms explain.

## 3. How to read the figure (`fig_law.png`)

- **(a)** One document, training wording, the four cells: the share remaining against strength. The dashed line is the best
  exponential exp(−k β) for the first cell, the dash-dotted line the best quadratic hinge (1 − β/β0)². Shaded bands are 95%
  bootstrap intervals over claim pairs.
- **(b)** The same for one, two and four documents on one side, both wordings (dashed = bare question), for the Llama-3.1 inline cell.
- **(c)** Two opposing documents, in raw log-odds: A's pull against A's strength, one curve per strength of B (light to dark), each
  curve measured from its own value at β_A = 2, where A is fully discounted; nothing is rescaled in size. If A's pull did not depend
  on B's strength, the curves would coincide exactly; the dashed line is A alone, anchored the same way, and the gap to it is what a
  document loses by sharing the prompt with another.
- **(d)** Panel (a) on a log axis, with each cell's exponential fit dotted. An exponential would be a straight line.

**`fig_pair.png`** (`plot_pair.py`) shows the same opposed grid unanchored, one panel per cell: A's shift toward its side against β_A,
one curve per β_B, with A alone dashed. The vertical offsets are B's contribution at each β_B, and the curves are flatter than the
dashed line, A's term inside the pair moving with β_A at 0.58 to 0.79 of its slope alone (B's at 0.50 to 0.70). Even with B fully discounted (β_B = 2) A at full strength reaches
only 4.4 of the 6.1 log-odds it has alone on Llama-3.1 inline (4.1 of 7.4 tool results, 6.9 of 10.2 Llama-3 inline, 4.4 of 7.3 tool
results): a discounted document still blunts the other one. Whether a neutral text in B's place does the same was not measured.

## 4. What the law says

| cell | share remaining at β = 0.5 | at β = 1 | lowest at β ≥ 1 | 1 / 2 / 4 documents at β = 1 | interaction of two opposing documents |
|---|---|---|---|---|---|
| Llama-3.1 inline | 39% | 4% | 0% | 4% / 9% / 10% | 0.4% |
| Llama-3.1 tool results | 34% | 1% | −2% | 1% / 7% / 10% | 0.8% |
| Llama-3 inline | 43% | 2% | −1% | 2% / 4% / 6% | 0.3% |
| Llama-3 tool results | 20% | 3% | 0% | 3% / 2% / 1% | 0.3% |

1. **The strength is a dial that reaches zero at 1 and stays there.** The share remaining falls monotonically with strength, lands
   within a few points of 0% at β = 1, and stays at 0% up to β = 2. It never goes meaningfully negative: pushing a document past
   strength 1 does not turn the model against it. At β = 1 the document is treated as if it were the neutral text.
2. **Every document is dialled on its own.** Two, three or four documents on the same side follow the same curve as one within
   about 10 points, and two opposing documents at different strengths combine close to additively: the interaction is under 1% of
   the variance the two per-document terms explain, most of which is B's large offset. Panel (c) shows the residual dependence in
   raw log-odds: on Llama-3.1 inline A's full-strength pull, measured from its fully discounted level, is 5.3 log-odds with B at full
   strength and 4.4 with B discounted, against 6.0 alone, so A's weight varies by about a fifth with B's strength and is below
   its solo weight in both cases. The per-document term of the pair fit changes with strength by
   0.6 to 0.8 of what the same document does alone, because in a pair each document is already partly discounted by the other
   (`fig_pair.png`; the strengths do not interact, but the documents do).
3. **The shape is not an exponential.** The write-ups used to fit exp(−k β). On the nine strengths the exponential misses by
   4 to 10 share points (root mean square: 6.0, 5.6, 9.5, 3.8 in the order of the table), a hinge that reaches zero at β0 by 1.5
   to 4 (the linear hinge max(0, 1 − β/β0): 2.4, 3.6, 2.5, 3.7; the quadratic hinge (1 − β/β0)²: 2.1, 1.4, 5.7, 2.2; β0 of the
   quadratic 1.33, 1.20, 1.42, 0.93). Which hinge fits better changes with the cell, so the common shape is a curve that falls
   roughly linearly from 100% and bends into zero near β = 1 rather than decaying with a rate. Panel (d) shows the bend as the
   curvature on the log axis. The law is therefore better stated by its three structural facts (zero at 1, no overshoot, additivity)
   than by a rate constant.

## 5. What it means

- **Discount, not delete and not disagree.** Zero at β = 1 with no overshoot means the direction removes the document's pull at the
  model's prior: the model answers as it would after a neutral text. It is not steered against the document (that would show as
  negative shares), and the document is not blanked (the reading checks in `eval_direction.py` and the help kept from a low-scored
  passage in `cram/results/cram_comparison.md` show it is still read). The per-prompt split in `discount_vs_disagree.py` says the
  same at the level of single prompts.
- **Credibility scores compose.** Because the strengths act independently and additively, a per-passage score can be turned
  into a per-passage strength; the passages still blunt one another (`fig_pair.png`), but each one's strength sets its own share: this is what the benchmark does with strength = 1 − score / max
  score, and why a low-scored true passage keeps part of its help instead of being deleted.
- **The dial is continuous.** A strength of 0.5 leaves a fifth to two fifths of the pull (20% to 43% across the cells; the
  Llama-3 tool-result cell discounts fastest); the mapping from strength to influence is smooth and of the same shape in every cell,
  so a deployment can choose the strength it wants for a given credibility rather than a binary on/off.
- **It generalises.** The claims, arguments and wordings are held out, the documents are longer and more persuasive than the training
  rows, and the same curve appears in the four cells (two models, two layouts), each with its own direction trained the same way.

## Files

`law/scripts/05_law.sh` (one cell), `multi_doc_scaling.py` (the sweeps; raw outputs `law/results/raw/multi_doc_scaling_law_<cell>.json`
with the per-prompt log-odds), `plot_law.py` (the figure, the fit of the three shapes, the per-cell table), `law_table.py` (one table
across files), `eval_direction.py` and `discount_vs_disagree.py` (the stance checks at strength 1; `eval_direction_stance_<cell>.json`,
`discount_vs_disagree_dvd_<cell>.json`).
