# Job to run: the official Jacobian lens of the simple3 direction, cumulative and causal

This branch (`jlens-simple3-handoff`, cut from `simplify-data` on 2026-12-20) carries one job for whoever has a GPU. It applies the
official Jacobian lens (the reference implementation `anthropics/jacobian-lens`, with the pre-fitted Llama-3.1-8B-Instruct lens of
`neuronpedia/jacobian-lens`) to the learned direction `direction_llama31-inline-simple3` (committed under `direction/results/models/`):

1. `extras/mechanism/scripts/exp_jlens_cumulative.py`: the lens of the true cumulative change of the residual stream at the document's
   tokens (direction on minus off, every layer), at strengths 0.25 / 0.5 / 1 / 1.5 / 2, on 40 law prompts.
2. `extras/mechanism/scripts/exp_jlens_causal.py`: causal tests of two lens readings ("the document is quoted material", "the document is
   cut off") with the paper's interventions: clamping lens coordinates to their direction-off values, and steering along lens vectors,
   scored by the law's influence remaining on 112 held-out prompts, with control token sets and a positive control.

Forward passes only, one GPU, bfloat16 model with the lens in float32 (about 30 GB; an MI300X or an 80 GB card is comfortable, a 40 GB
card should work at `BS=4`). Expected about 20-40 minutes. The analysis is done afterwards by the project's own agent; this job only has
to produce three files and bring them back.

## 0. Getting started

The repository is private: `https://github.com/scdivad/belief_robustness`. With access:

```bash
git clone --branch jlens-simple3-handoff --single-branch https://github.com/scdivad/belief_robustness.git
cd belief_robustness
git branch --show-current          # must print jlens-simple3-handoff

# a Python environment (3.10 or later), then
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/anthropics/jacobian-lens     # the reference Jacobian-lens library (or set JLENS_SRC to a clone)
python -c "import torch, transformers, jlens; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
# on the AMD cluster the ROCm build of torch answers through torch.cuda; pin transformers to 5.5.4 (5.22 changes decoded text);
# nvidia-smi is absent and nothing here needs it.

# the model (gated on Hugging Face): either
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct      # with an account that has access; HF_HOME on a disk with 20 GB free
# or point at a snapshot already on the cluster
export BASE_PATH=/path/to/Llama-3.1-8B-Instruct
# the lens (about 1 GB, public) is downloaded by the runner into ./lens/ unless LENS points at a copy; keep HF_HUB_OFFLINE unset until it is there

# a few-minute smoke (2 prompts of job 1 at strength 1; 4 prompts of job 2, only the positive control)
SMOKE=1 bash cluster/run_jlens_simple3.sh
```

The smoke ends with `JLENS_RUN_DONE`. In its job-2 table, "direction on" should be near 10 and "on + clamp own vector, layers 1-31
(positive control)" near 100.

## 1. What to run

```bash
bash cluster/run_jlens_simple3.sh > logs/jlens_simple3.out 2>&1
```

## 2. Checks before bringing it back

- `logs/jlens_simple3.out` ends with `JLENS_RUN_DONE`, with no `Traceback`; it shows `JLENS_CUM_DONE` and `JLENS_CAUSAL_DONE`.
- Job 2's table: "direction off" 100.0, "direction on" around 0-15, the positive control around 100.

## 3. Files to bring back

- `extras/mechanism/results/raw/exp_jlens_cumulative_llama31-inline-simple3.json` and `.pt` (about 10 MB)
- `extras/mechanism/results/raw/exp_jlens_causal_llama31-inline-simple3.json`
- `logs/jlens_simple3.out`

Commit them on this branch and push, or copy them to `handoff/jlens_simple3/` in any way that reaches the project machine.
