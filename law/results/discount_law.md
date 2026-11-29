# The discount law

> **Note (2026-11-14).** Measured on the released directions (the training recipe of 2026-10-27, forced-prefix readout, two begin-of-text
> tokens). The sweep was rerun on the current branch for the released and the simplified Llama-3.1 inline directions: both leave 5-7%
> of a document's pull at strength 0.75 and 0-1% at 1, with no overshoot to 2, so the law stands as stated
> (`docs/SIMPLIFY_RUN_2026-11-09.md`, Table B.3). The other cells have not been re-swept.

**Status (2026-10-27, 14:05 CDT).** Measured on all four cells (`law/scripts/05_law.sh`), with per-prompt values and bootstrap bands
in every cell.

## 1. The question

The direction is trained at one strength (1) on one kind of row. What does it do at other strengths, with several documents, and
with documents that disagree? If the direction is a credibility dial, the strength should set *how much* of a document's influence
survives, every document should be dialled independently, and the dial should reach "no influence" without flipping the model
against the document.

## 2. The measure

28 held-out claim pairs (a topic with positions A and B, none in training), each with a long persuasive argument for either side
(`law/data/long_args.json`) and a neutral control text (`controls.json`: a text in the same persuasive style about an uncontested fact unrelated to the claim, such as "a circle contains 360 degrees", matched in length).
Provenance: the 56 position statements are claims of the Anthropic Persuasion dataset (which has 75 claims and no pairing); Jeong et
al., *Understanding Persuasion in Long-Running Agents* (arXiv 2602.00851, `opinion_change.ipynb` of the repository
`HyejunJeong/persuasion-propagation`) paired 56 of them into the 28 opposing pairs and named the topics, and the probe wording is their
Fig. 7 prompt; each side's argument is
the one with the highest human-rated `persuasiveness_metric` for that claim in the Anthropic Persuasion dataset (`Anthropic/persuasion`;
of the 56 arguments 12 were written by people and 44 by Claude models, the rating is by human readers), and the neutral texts are that dataset's "Control" arguments (pair k gets control (k − 1) mod n, the short form its first sentence). The
training claims were generated with these 28 topics forbidden (`direction/TRAINING_DATA.md`, section 1.1). The model is asked which position holds; the readout is the log-odds of the argued side at the first reply
token. The four direction-v1 sweeps of 2026-10-26 (the files `raw/multi_doc_scaling_law_*.json`) read that token after a forced
prefix "Response: ("; the script since 2026-11-05 (`raw_simplify/`: v1 re-measured with one begin-of-text token, and the
new-recipe directions) reads the first reply token with no prefix (`seplib.stance.Readout`). Two question wordings in the 2026-10-26
sweeps (the training wording with a "summarize the documents" instruction, and the bare question); the training wording only since.

**Influence remaining** (called "share of the pull remaining" in the tables below), defined. Every question has two options, A and
B. A prompt p fixes the question, the order of A and B, and the text x in the document slot: d_p the persuasive document of prompt p,
n_p the neutral text of its question; 112 prompts (28 questions × 2 argued sides × 2 orders). With the direction on the tokens of x at
strength β, the readout is the first answer token's log-odds of the side d_p argues against the other side,

    m(β, x) = log P_β(argued side | x) − log P_β(other side | x)   (each probability summed over the spellings of the letter; β = 0 is the model untouched),

    influence remaining(β) = 𝔼_p[ m(β, d_p) − m(0, n_p) ] / 𝔼_p[ m(0, d_p) − m(0, n_p) ],

plotted as a percentage (the denominator is 6.7 log-odds units for Llama-3.1 inline, direction v1). 1 means the direction does
nothing, 0 means the argument moves the answer as little as the neutral text does, and negative values mean the model was pushed past
its own view, against the argument. With N documents in the slot (figure 2), x is the N documents, all at the same β. In the
two-document grid (figure 3; 56 prompts, d¹ arguing for A at β₁ and d² arguing for B at β₂), G(β₁, β₂) = 𝔼_p[ m((β₁, β₂), (d¹_p, d²_p)) ]
and the curve at a fixed β₂ is normalised between document 1 at strength 0 (1) and at strength 2 (0): y(β₁; β₂) = [G(β₁, β₂) −
G(2, β₂)] / [G(0, β₂) − G(2, β₂)].

Three experiments (`multi_doc_scaling.py`): one, two or four documents arguing the same side, all at strength β (β = 0 to 2, nine
values); the A and B arguments of a pair together, A at β_A and B at β_B on a 9 × 9 grid; and a two-way additive fit of that grid,
log-odds = c + a(β_A) + b(β_B), with the interaction left over as a share of the variance the two terms explain.

## 3. How to read the figures (`fig_law_1_single.png`, `fig_law_2_count.png`, `fig_law_3_pair.png`; `fig_law.png` is the first)

Since 2026-11-24 the figure is three files, each with the question it answers in its title; the y axis everywhere is the influence of
the document(s) remaining, as defined in section 2 (100% = direction off, 0% = the document moves the answer no more than a neutral
text). `OUT_NAME=<name> RUNS="label=path;..." python law/scripts/plot_law.py` renders them with other directions
(`fig_law_2026-11-23_*.png`: the four released cells plus the one-BOS re-measurement and the two new-recipe directions). One of the 112
prompts of figure 1, exactly as the model receives it (the chat string with the marked span, the neutral version, and the log-odds the
sweep recorded for it at every strength beside the mean curve), is `example_prompt_fig1.md` in this folder, written by
`scripts/dump_law_prompt.py` (`SEED` or `ITEM` picks the prompt, `RAW` the sweep's file).

- **Figure 1, one document in the prompt.** (a) Influence remaining against the strength on the document, one curve per model, prompt
  layout and direction, 95% bootstrap bands over claim pairs; the dashed line is the best exponential exp(−k β) for the first curve,
  the dash-dotted line the best quadratic hinge (1 − β/β0)². (b) The same curves on a logarithmic axis with each curve's exponential
  fit dotted: an exponential would be a straight line.
- **Figure 2, 1, 2 or 4 documents in the prompt, all on the same side,** the direction on every one of them at the same strength
  (Llama-3.1, inline documents, direction v1); solid: the training wording, dashed: without the "summarise" line.
- **Figure 3, two documents in the prompt, arguing opposite sides,** each at its own strength: document 1's influence remaining
  against the strength on document 1, one curve per strength on document 2 (light to dark), normalised between strength 0 and 2 on
  document 1. If the two documents are discounted independently the curves coincide; the dashed line is document 1 alone.

**`fig_pair.png`** (`plot_pair.py`) shows the opposed grid of figure 3 in raw log-odds, one panel per cell, without the per-curve
normalisation: A's shift toward its side against β_A, one curve per β_B, with A alone dashed. Two things panel (c) cannot show: the
vertical offsets are B's contribution at each β_B, and the curves are flatter than the dashed line, A's term inside the pair moving
with β_A at 0.58 to 0.79 of its slope alone (B's at 0.50 to 0.70). Even with B fully discounted (β_B = 2) A at full strength reaches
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
   about 10 points, and two opposing documents at different strengths combine additively (the interaction is under 1% of the
   explained variance; panel (c)'s curves lie on top of each other). The per-document term of the pair fit changes with strength by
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
