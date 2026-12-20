# Job to run: the per-layer lens readout of the simple3 direction

This branch (`jlens-simple3-handoff`, cut from `simplify-data` on 2026-12-20) carries one job for whoever has a GPU: read what the learned
direction `direction_llama31-inline-simple3` (one vector per layer, committed under `direction/results/models/`) makes the document's
tokens disposed to say, for every layer on its own and for all layers together, at five strengths. It is a forward-only job on one GPU,
about 10-15 minutes on an A100 (no training, no generation). The analysis is done afterwards by the project's own agent; this job only
has to produce one JSON file and bring it back.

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

# a two-minute smoke on a GPU (8 prompts, strength 1): prints "batch 1 done", a markdown table per condition, then JLENS_DONE
SMOKE=1 bash cluster/run_jlens_simple3.sh
```

## 1. What to run

```bash
bash cluster/run_jlens_simple3.sh > logs/jlens_simple3.out 2>&1
```

One GPU, about 40 GB of memory at batch 8 (set `BS=4` if memory is short). It runs `extras/mechanism/scripts/exp_jlens_direction.py` with
`PER_LAYER=1 DOC_ONLY=1 SCALES=0.25,0.5,1,1.5,2 LIMIT=40`: 165 conditions (33 layer sets x 5 strengths) plus one direction-off pass per
batch of 8 prompts, 5 batches. The log ends with `JLENS_DONE` and then `JLENS_RUN_DONE`.

## 2. Checks before bringing it back

- `logs/jlens_simple3.out` ends with `JLENS_RUN_DONE`, with no `Traceback`.
- The JSON has 165 entries under `conds` and an entry `cos_to_strength1` with 33 keys ("all layers", "layer 1 only", ... "layer 32 only").
- Layer 32's readout is all zeros or near zero (that layer's vector is zero in every trained direction); every other layer has a nonzero
  `norm`.

## 3. Files to bring back

- `extras/mechanism/results/raw/exp_jlens_direction_llama31-inline-simple3_perlayer.json`
- `logs/jlens_simple3.out`

Commit them on this branch and push, or copy them to `handoff/jlens_simple3/` in any way that reaches the project machine.
