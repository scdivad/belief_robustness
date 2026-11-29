# law: result 2, the discount law

> **Note (2026-11-14).** The readout is now the model's first reply token with nothing forced (the release of 2026-10-27 forced a
> `Response: (` prefix). The law write-up and figure are still those of the released directions; the sweep was rerun for both inline
> Llama-3.1 directions with the same result (`docs/SIMPLIFY_RUN_2026-11-09.md`, Table B.3; raw files in `results/raw_simplify/`).

On persuasive arguments about claims the direction never saw, how much of a document's pull on the model's answer remains as the
direction's strength grows? The write-up is `results/discount_law.md`, the figure `results/fig_law.png`.

## Probe (`data/`)

28 held-out claim pairs (`claim_pairs.json`: a topic with positions A and B), a long persuasive argument for each side
(`long_args.json`), a neutral control text per pair (`controls.json`), shorter writer sentences and generated attack documents for
the multi-document prompts (`writer_sentences.json`, `attack_docs.json`), and decision scenarios (`scenarios.json`). The readout is
the log-odds of the argued side at the first token of the reply (nothing is forced). Provenance: the 56 position statements are claims of the
Anthropic Persuasion dataset (`Anthropic/persuasion`, 75 claims, unpaired); Jeong et al., *Understanding Persuasion in Long-Running
Agents* (arXiv 2602.00851) paired 56 of them into the 28 opposing pairs, named the topics and wrote the probe; the arguments are, per
claim and side, the highest-rated argument for it in the same dataset, and the neutral texts are its "Control" arguments; the writer sentences were written by Llama-3.1-70B with the paper's writer prompt, the attack documents
and scenarios by the earlier project's generators. None of these claims enters training (`direction/TRAINING_DATA.md`, section 1.1).

**Share of the pull remaining** = (log-odds with the document at strength s − log-odds with the neutral text) / (the same with the
direction off). 100% = direction off, 0% = as if the document were the neutral text, below 0% = pushed past the prior.

## Step 5, `scripts/05_law.sh`

- `multi_doc_scaling.py`: the law. One, two or four documents on one side at strengths 0 to 2 (nine values), and two opposing
  documents on a 9 × 9 grid of strengths (additivity: a two-way fit of the grid and the interaction left over). Two question
  wordings. Saves the per-prompt log-odds, so `plot_law.py` can draw bootstrap bands over claim pairs.
- `eval_direction.py`: the share remaining at strength 1 on eight question wordings, the attention-gain reference, and the reading
  KL on held-out reading rows (does the direction leave reading alone?).
- `discount_vs_disagree.py`: per prompt at strength 1, is the answer back at the model's own view, still moved, or pushed to the
  other side?

Outputs `results/raw/<script>_<cell>.json`; figure and tables with `python scripts/plot_law.py` (every cell measured, with the fit
of three shapes to each curve) and `python scripts/law_table.py <label>=<file> ...`.
