# extras/mechanism: how the direction works inside the model

> **Note (2026-11-22).** `results/mechanism_ablation.md` is on the released directions (the training recipe of 2026-10-27).
> `results/relay_followup_2026-11-22.md` reruns the relay-head measurements on the simplified recipe's directions and finds the same relay,
> with two populations inside it (document heads and letter heads) and a saturating response to the strength.

Optional. Nothing in `direction/`, `cram/` or `law/` depends on this folder. The write-up is `results/mechanism_ablation.md`
(its main table compares the release direction with training-data variants that are not in this repository; the circuit and
patching results are on the release direction of the Llama-3.1 inline cell). The attention viewer is `results/attn_viewer.html`.

Every script takes the direction as `VEC=<vectors.pt>` and the stance probe from `law/data`, and writes `results/raw/<script><LABEL>.json`.
Run from the repository root with `MODEL=llama31 PROMPT_FMT=inline source env.sh` first (the prompt format matters).

| script | what it measures |
|---|---|
| `exp_kv_split.py` | the effect through the document's keys alone, values alone, or both; attention on the document |
| `exp_mechanism.py` | per-head attention to the document against strength; the direct path to the answer logit |
| `exp_doc_geometry.py` | the vector's norm and its cosine with reference directions, per layer |
| `exp_layer_subsets.py` | the direction kept on subsets of layers |
| `exp_head_patching.py` | patching the document's key/value heads between direction on and off |
| `exp_question_channel.py` | the effect carried by the question positions' state against the answer position's own reading |
| `exp_kv_layers.py` | which layers' keys and values of the document carry the effect |
| `exp_question_assembly.py` | residual-stream patching at the question positions by layer; per-head patching there |
| `exp_attribution_axis.py` | the change at the question positions against the model's asserted-versus-reported axis |
| `circuit_direction.py` | circuit search over attention heads and MLP channels with the circuit_search solvers (sufficiency, completeness, joint, pruning, random controls, layer and position caps) |
| `circuit_nq.py` | the same search on the benchmark prompts |
| `make_head_sets.py` | head sets from the search outputs → `data/circuit/*.json` |
| `exp_top_heads.py`, `exp_attn_patterns.py`, `build_attn_viewer.py` | per-head direct, attention and value effects; attention patterns; the HTML viewer |
| `exp_head_bias.py` | the heads' output change at the positions after the document, and a fixed-bias replacement |
| `exp_ablate_carriers.py` | cutting the circuit heads' attention to the document in the untrained model |
| `exp_circuit_positions.py` | the circuit units forced at the question positions against the final tokens |
| `exp_side_content.py`, `exp_hedging.py` | is the document's side content scrubbed; do replies hedge |
| `exp_jlens_direction.py` | the direction read through the unembedding from each layer |
| `exp_mlp_neurons.py`, `exp_head_ov_svd.py`, `exp_lens_context.py` | lenses on the MLP channels and head OV directions with top-activating contexts from pile-10k (`PILE_DIR`, `corpus_util.py`) |
| `head_patch.py` | the head-routed direction on the benchmark: `HEAD_SET=data/circuit/hp22.json bash cram/scripts/04_eval_cram.sh` routes the direction through those heads only (`results/head_routed/`) |
| `exp_relay_scaling.py` | the relay heads' output change at the answer position against the direction's strength, with the share of the pull remaining on the same forwards; saves the per-prompt vectors (2026-11-22) |
| `run_relay_handoff.sh` | the relay experiments on the simplified-recipe directions as one job (`RUN_RELAY_EXPERIMENTS.md` at the root) |
| `analyze_relay_scaling.py` | offline: the relay's response against strength and what each head's change encodes (document, letter), from the saved vectors |

`circuit_direction.py` and `circuit_nq.py` need the circuit_search solvers with the plug-in environment:
`git clone https://github.com/scdivad/circuit_search external/circuit_search` (branch `main`, which holds the plug-in environment; see its `docs/PLUGIN.md`).
