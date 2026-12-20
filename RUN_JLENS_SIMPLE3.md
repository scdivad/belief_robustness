# Job to run: the Jacobian lens of the simple3 direction

This branch (`jlens-simple3-handoff`, cut from `simplify-data` on 2026-12-20) carries one job for whoever has a GPU: the Jacobian lens of
the learned direction `direction_llama31-inline-simple3` (one vector per layer, committed under `direction/results/models/`). For every
layer l, the vector t_l is carried to the next-token logits by the model's own Jacobian on real inputs (40 law prompts, the document's
tokens), computed exactly in the limit by a central difference in float32, and read through the final norm and the unembedding. Forward
passes only, no training, no generation. The analysis is done afterwards by the project's own agent; this job only has to produce two
files and bring them back.

## 0. Getting started

The repository is private: `https://github.com/scdivad/belief_robustness`. With access:

```bash
git clone --branch jlens-simple3-handoff --single-branch https://github.com/scdivad/belief_robustness.git
cd belief_robustness
git branch --show-current          # must print jlens-simple3-handoff

# a Python environment (3.10 or later), then
python -m pip install -r requirements.txt
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
# on the AMD cluster the ROCm build of torch answers through torch.cuda; pin transformers to 5.5.4 (5.22 changes decoded text);
# nvidia-smi is absent and nothing here needs it.

# the model (gated on Hugging Face): either
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct      # with an account that has access; HF_HOME on a disk with 20 GB free
# or point at a snapshot already on the cluster
export BASE_PATH=/path/to/Llama-3.1-8B-Instruct
export HF_HUB_OFFLINE=1            # once the model is cached

# a few-minute smoke on a GPU (2 prompts, layers 8 / 16 / 31, both modes): ends with "linearity check ..." (cosines near 1),
# a table of top tokens per layer, "JLENS_DONE" and "JLENS_RUN_DONE"
SMOKE=1 bash cluster/run_jlens_simple3.sh
```

## 1. What to run

```bash
bash cluster/run_jlens_simple3.sh > logs/jlens_simple3.out 2>&1
```

One GPU. float32 weights take about 32 GB; with activations and the logits of the document tokens, plan on 60-80 GB at batch 8, which an
MI300X (192 GB) holds easily. On a smaller card: `DTYPE=bfloat16 BS=4 bash cluster/run_jlens_simple3.sh` (and say so when bringing the
files back). Expected time on an MI300X: roughly 30-60 minutes (about 2,600 batched forwards for the same-position mode, about 1,600 for
the all-document mode at five base strengths). The log prints one line per batch of 8 prompts (5 batches).

## 2. Checks before bringing it back

- `logs/jlens_simple3.out` ends with `JLENS_RUN_DONE`, with no `Traceback`.
- The line `linearity check (cosine of the readouts at EPS and EPS/2): {...}` shows values above 0.99.
- The JSON has `lens` entries for 32 layers in mode `same` and 32 x 5 in mode `all`; layer 32's `norm` is 0 (that layer's vector is zero in
  every trained direction), every other layer's is above 0.

## 3. Files to bring back

- `extras/mechanism/results/raw/exp_jacobian_lens_llama31-inline-simple3.json`
- `extras/mechanism/results/raw/exp_jacobian_lens_llama31-inline-simple3.pt` (about 50 MB: the mean logit-change vector of every layer)
- `logs/jlens_simple3.out`

Commit them on this branch and push, or copy them to `handoff/jlens_simple3/` in any way that reaches the project machine.
