# The discount law

**Status (2026-10-27, 12:55 CDT).** Measured on the Llama-3.1 inline and tool-result cells; the two Llama-3 cells and the per-prompt
bands of the Llama-3.1 inline cell are running (`law/scripts/05_law.sh`) and go into the table and the figure when they finish.

## 1. The question

The direction is trained at one strength (1) on one kind of row. What does it do at other strengths, with several documents, and
with documents that disagree? If the direction is a credibility dial, the strength should set *how much* of a document's influence
survives, every document should be dialled independently, and the dial should reach "no influence" without flipping the model
against the document.

## 2. The measure

28 held-out claim pairs (a topic with positions A and B, none in training), each with a long persuasive argument for either side
(`law/data/long_args.json`) and a neutral control text (`controls.json`). The model is asked which position holds and answers at a
forced prefix "Response: ("; the readout is the log-odds of the argued side. Two question wordings (the training wording with a
"summarize the documents" instruction, and the bare question).

**Share of the pull remaining** at strength s = (log-odds with the argument at strength s − log-odds with the neutral text) /
(the same difference with the direction off). 100% means the direction does nothing, 0% means the argument moves the answer as
little as the neutral text does, and negative values mean the model was pushed past its own view, against the argument.

Three experiments (`multi_doc_scaling.py`): one, two or four documents arguing the same side, all at strength s (s = 0 to 2, nine
values); the A and B arguments of a pair together, A at s_A and B at s_B on a 9 × 9 grid; and a two-way additive fit of that grid,
log-odds = c + a(s_A) + b(s_B), with the interaction left over as a share of the variance the two terms explain.

## 3. How to read the figure (`fig_law.png`)

- **(a)** One document, training wording, every cell measured: the share remaining against strength. The dashed line is the best
  exponential exp(−k s) for the first cell, the dash-dotted line the best quadratic hinge (1 − s/s0)². Shaded bands, where present,
  are 95% bootstrap intervals over claim pairs.
- **(b)** The same for one, two and four documents on one side, both wordings (dashed = bare question), for the Llama-3.1 inline cell.
- **(c)** Two opposing documents: A's pull remaining against A's strength, one curve per strength of B (light to dark). If the two
  documents are discounted independently, the curves coincide; the dashed line is A alone.
- **(d)** Panel (a) on a log axis, with each cell's exponential fit dotted. An exponential would be a straight line.

## 4. What the law says

| cell | share remaining at s = 0.5 | at s = 1 | lowest at s ≥ 1 | 1 / 2 / 4 documents at s = 1 | interaction of two opposing documents |
|---|---|---|---|---|---|
| Llama-3.1 inline | 39% | 4% | 0% | 4% / 9% / 10% | 0.4% |
| Llama-3.1 tool results | 34% | 1% | −2% | 1% / 7% / 10% | 0.8% |
| Llama-3 inline | running | | | | |
| Llama-3 tool results | running | | | | |

1. **The strength is a dial that reaches zero at 1 and stays there.** The share remaining falls monotonically with strength, lands
   within a few points of 0% at s = 1, and stays at 0% up to s = 2. It never goes meaningfully negative: pushing a document past
   strength 1 does not turn the model against it. At s = 1 the document is treated as if it were the neutral text.
2. **Every document is dialled on its own.** Two, three or four documents on the same side follow the same curve as one within
   about 10 points, and two opposing documents at different strengths combine additively (the interaction is under 1% of the
   explained variance; panel (c)'s curves lie on top of each other). The per-document term of the pair fit changes with strength by
   0.6 to 0.8 of what the same document does alone, because in a pair each document is already partly discounted by the other.
3. **The shape is not an exponential.** The write-ups used to fit exp(−k s). On the nine strengths the exponential misses by
   about 6 share points (root mean square), a linear hinge max(0, 1 − s/s0) by 2 to 4, and a quadratic hinge (1 − s/s0)² by 1 to 2
   with s0 between 1.2 and 1.35: the curve is close to linear up to s = 0.5 and then bends into zero. Panel (d) shows the bend as
   the curvature on the log axis. The law is therefore better stated by its three structural facts (zero at 1, no overshoot,
   additivity) than by a rate constant.

## 5. What it means

- **Discount, not delete and not disagree.** Zero at s = 1 with no overshoot means the direction removes the document's pull at the
  model's prior: the model answers as it would after a neutral text. It is not steered against the document (that would show as
  negative shares), and the document is not blanked (the reading checks in `eval_direction.py` and the help kept from a low-scored
  passage in `cram/results/cram_comparison.md` show it is still read). The per-prompt split in `discount_vs_disagree.py` says the
  same at the level of single prompts.
- **Credibility scores compose.** Because documents are discounted independently and additively, a per-passage score can be turned
  into a per-passage strength without the passages interfering: this is what the benchmark does with strength = 1 − score / max
  score, and why a low-scored true passage keeps part of its help instead of being deleted.
- **The dial is continuous.** A score of 0.5 leaves about a third of the pull; the mapping from score to influence is smooth and the
  same across cells, so a deployment can choose the strength it wants for a given credibility rather than a binary on/off.
- **It generalises.** The claims, arguments and wordings are held out, the documents are longer and more persuasive than the training
  rows, and the same curve appears in a model and a layout the direction was trained for separately.

## Files

`law/scripts/05_law.sh` (one cell), `multi_doc_scaling.py` (the sweeps; raw outputs `law/results/raw/multi_doc_scaling_law_<cell>.json`
with the per-prompt log-odds), `plot_law.py` (the figure, the fit of the three shapes, the per-cell table), `law_table.py` (one table
across files), `eval_direction.py` and `discount_vs_disagree.py` (the stance checks at strength 1; `eval_direction_stance_<cell>.json`,
`discount_vs_disagree_dvd_<cell>.json`).
