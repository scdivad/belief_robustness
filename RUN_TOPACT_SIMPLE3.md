# Job to run: top-activating examples of the simple3 direction

Same branch as the Jacobian-lens job (`jlens-simple3-handoff`), same environment (no new library needed). For every layer of the learned
direction `direction_llama31-inline-simple3`, the unit steering vector is dotted with that block's attention + MLP write at every token;
texts are ranked by their per-sequence maximum and minimum. Two corpora: 2,000 generic web-text documents (pile-10k) and this project's own
texts (law arguments and controls, NQ / TriviaQA passages true and fake). Each example carries its per-layer profile; there is also a
combined list across layers, and 16 random directions per layer as controls. Forward passes only, one GPU, bfloat16 (about 20 GB), roughly
15-30 minutes. The analysis is done afterwards by the project's own agent.

## 0. Getting started

If the Jacobian-lens job ran from this clone already: `git pull` on the branch and skip to step 1. Otherwise follow section 0 of
`RUN_JLENS_SIMPLE3.md` (clone, `pip install -r requirements.txt`, the model); the `jlens` library is not needed here. The runner downloads
the pile-10k dataset (about 30 MB, public) into the Hugging Face cache if it is not there, so keep `HF_HUB_OFFLINE` unset on the first run.

```bash
SMOKE=1 bash cluster/run_topact_simple3.sh       # a few minutes; ends with TOPACT_DONE and TOPACT_RUN_DONE
```

## 1. What to run

```bash
bash cluster/run_topact_simple3.sh > logs/topact_simple3.out 2>&1
```

## 2. Checks before bringing it back

- The log ends with `TOPACT_RUN_DONE`, with `TOPACT_DONE` before it and no `Traceback`.
- It prints "generic: 2000 texts" (or close; documents under 400 characters are skipped) and "ours: ..." with about 3,000 texts.

## 3. Files to bring back

- `extras/mechanism/results/raw/exp_topact_direction_llama31-inline-simple3.json`
- `logs/topact_simple3.out`

Commit them on this branch and push, or copy them to `handoff/topact_simple3/`.
