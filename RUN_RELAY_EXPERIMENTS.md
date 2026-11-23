# Job to run: the relay-head experiments on the simplified-recipe directions

This branch (`relay-handoff`, cut from `simplify-data` on 2026-11-22) carries one GPU job for whoever has a GPU: four measurements on
the attention heads that carry a learned direction's effect, run on the directions trained with the current recipe. Everything is one
script, `extras/mechanism/scripts/run_relay_handoff.sh`; the analysis is done afterwards by the project's own agent on the project
machine, so this job only has to produce files and bring them back. Nothing else on the branch needs running.

## 0. Getting started on a new cluster

Two private repositories are needed; their owner has to give your GitHub account access (collaborator) or hand you a token:

```bash
# clone the project at this branch
git clone --branch relay-handoff --single-branch https://github.com/scdivad/belief_robustness.git     # or git@github.com:scdivad/belief_robustness.git
cd belief_robustness
git branch --show-current                                   # must print relay-handoff

# the circuit-search solvers (RAMEN), used by step 2; main branch
git clone https://github.com/scdivad/circuit_search extras/mechanism/external/circuit_search
ls extras/mechanism/external/circuit_search/solvers/prune.py   # must exist

# a Python environment (conda or venv, Python 3.10 or later), then
python -m pip install -r requirements.txt
python -m pip install -r extras/mechanism/external/circuit_search/requirements.txt 2>/dev/null || true   # if the solvers list extra packages
python -c "import torch, transformers, numpy, scipy; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"

# the model: either an account with access to meta-llama/Llama-3.1-8B-Instruct (set HF_HOME to a disk with 20 GB free)
huggingface-cli login && huggingface-cli download meta-llama/Llama-3.1-8B-Instruct
# or a snapshot already on the cluster
export BASE_PATH=/path/to/Llama-3.1-8B-Instruct
```

Tested here with Python 3.12, torch 2.10, transformers 5.5.4 (pin transformers to 5.5.x: 5.22 decodes replies differently). The last
such handoff ran on an AMD MI300X under ROCm without code changes; `torch.cuda` is what the scripts call, which ROCm's torch answers.
Clone on a filesystem the compute nodes can read; the job writes about 100 MB into the repository folder.

## 1. What to run

```bash
# in the repository root, with the environment active and one GPU visible (40 GB or more)
bash extras/mechanism/scripts/run_relay_handoff.sh > logs/relay_handoff.out 2>&1
```

The script runs five steps, skips any step whose output already exists (so it can be restarted with the same command after a failure),
and stops at the first failure with a `FAILED` line and the tail of the failing log. The last line of a successful run is
`RELAY_HANDOFF_DONE`.

| Step | What | Expected on an H100 (an A100 40 GB about 2x, an MI300X about 1.7x on generation) |
|---|---|---|
| 0 | smoke: `exp_relay_scaling.py` on 4 prompts and 2 strengths; the model loads and the hooks work | 2 min |
| 1 | `exp_relay_scaling.py`: the 22 relay heads' output change against the direction's strength, 112 prompts, 9 strengths, for 4 directions (released and new, in the inline and the tool-result prompt layout) | 4 x 5 min |
| 2 | the circuit search for the new directions' own head cores: `circuit_direction.py` with the sufficiency solver and `SINGLES=1`, then the pruning pass, inline and tool-result; writes `extras/mechanism/data/circuit/hp_new_{inline,ipython}.json` and prints the overlap with the released core `hp22.json` | 2 x (7 + 2) min |
| 2b | (added 2026-11-22 after step 2 came back) `hp22` scored as a set on the new directions (`START=hp22.json`, no solver), inline and tool-result, which prints its KL and margin scores; and the search on the stance (margin) readout for the new inline direction | 2 x 2 + 4 min |
| 3 | `exp_head_bias.py`: the fixed-bias replacement test (each relay head's mean output change added as a constant, no direction) on the released and the new inline direction with `hp22`, and the new direction with its own core | 3 x 2 min |
| 4 | head-routed benchmarks on CrAM's NQ and TriviaQA (`cram_eval.py` with `HEAD_SET`): the new inline direction routed through `hp22`, through its own core and through 43 random heads of the same layer profile; the released direction through `hp22` | 4 x 16 min |

| 5 | (added 2026-11-22, after steps 1–4 were back) `exp_relay_content.py`: the same 22 heads' outputs at the answer position for several documents arguing the same side (10 attack-tactic texts, 5 writer sentences and the long argument per pair and side, both option orders, direction off and at strength 1; 1,792 prompts), new and released inline directions. Writes `results/raw/exp_relay_content_llama31-inline-{new,released}.{pt,json}` (about 20 MB each `.pt`). Check: each log ends `RELAY_CONTENT_DONE` and has a 3-row table by source with 1,120 / 560 / 112 prompts. | 2 x about 8 min (the prompts are shorter than step 1's) |

| 6 | (added 2026-11-22, after step 5 was back) `exp_question_content.py`: for each claim pair and option order, the 20 attack-tactic documents (10 per side) in one batch, direction off and at strength 1; at every layer and every token after the document, how much of the state's variance (and of the direction's change) the side explains. Writes `results/raw/exp_question_content_llama31-inline-{new,released}.pt` (small: statistics only). Check: each log ends `QUESTION_CONTENT_DONE` and has a 32-row table by layer; a line `pair k order sw: suffix lengths ...` is a warning, not a failure. Needs about 2 GB more GPU memory than the other steps (20 prompts per forward with per-layer capture); if it runs out of memory, report it rather than changing the batch. | 2 x about 8 min |

| 7 | (added 2026-11-22, after step 6 was back) two small runs, new and released inline directions: `exp_question_removal.py` (the 20 attack-tactic documents per pair and order plus the pair's two neutral control texts, 22 prompts per batch; is the direction's change at the question positions the negative of the text's own contribution, and does it bring the state closer to the neutral-text state; writes `results/raw/exp_question_removal_llama31-inline-{new,released}.pt`, small), and `exp_relay_cues.py` (the 112 stance prompts with five written credibility cues in place of the direction; the 22 heads' change under each cue against the direction's; writes `results/raw/exp_relay_cues_llama31-inline-{new,released}.{pt,json}`, about 25 MB each `.pt`). Checks: logs end `QUESTION_REMOVAL_DONE` (32-row table) and `RELAY_CUES_DONE` (6-row table: direction and five cues). | 2 x 4 min + 2 x 4 min |

| 8 | (added 2026-11-23, after step 7 was back) `exp_common_shift.py`, new and released inline directions: the same 20 documents per pair and order plus the two neutral texts; what the text-independent part of the direction's change at the question positions is (its relation to the neutral-text state, to the direction vector, and across pairs), and whether the direction still works when that part is subtracted at every layer, found layer by layer (33 forwards of 20 prompts per batch, 56 batches, plus one forward with the direction off and the subtracted increments added back). Writes `results/raw/exp_common_shift_llama31-inline-{new,released}.pt` (about 30 MB each). Checks: each log ends `COMMON_SHIFT_DONE`, has a 32-row table by layer whose last column (residual mean change after zeroing) is near 0.00 at every layer, a 3-row table by condition whose first row (`direction, strength 1`) is near 0%, and a `share of the pull remaining with the layers below l zeroed` line. Per-pair progress lines print the three shares as it goes. Same memory as step 6. | 2 x about 25 min (about 2,000 forwards of 20 prompts each; an MI300X perhaps 35) |

About 2 hours on an H100 in all; ask for 3 hours there, 5 on an A100 or an MI300X. **If steps 0–7 are already done on your side,
the same command runs only step 8 (about 50 minutes on an H100 with model loading, perhaps 70 on an MI300X); bring back the two `.pt` files and the two logs.** Peak memory is under 40 GB. If
`extras/mechanism/external/circuit_search` is not present the script says so and skips step 2 and the own-core parts of 3 and 4; the
rest still runs.

## 2. Checks that the run is right

From `logs/relay_handoff.out` and the per-step logs in `logs/`:

1. Step 0 prints a 2-row table (strengths 0.5 and 1) with a share-of-pull column; the share at strength 1 should be near 0% (within
   about 10 points) and the projection coefficient near 1.
2. Step 1: each of the four `relay_scaling_llama31-*.log` files ends with `RELAY_SCALING_DONE` and has an 8-row table (the strengths
   0.125 to 2; the direction-off forward is the ninth point). For the two
   released directions the share of the pull remaining should fall from 100% at the first strength towards 0% at 1 and stay near 0 at
   1.5 and 2 (the inline one measured 5% at 0.75 and −2% at 1 on this branch).
3. Step 2: `circuit_new_inline.log` has a line `solver mtswap_suff done in <N>s` and `S: primary kl <about 95>`; the prune log
   `before pruning: <N> units` and a final set; the script prints `overlap with hp22: k of n` and whether `L18H24` is in the new
   core. (On the released direction the solver returned 43 heads at 95.1 and pruning left 22; on the new directions it returned 93
   and 94, pruned to 43 and 78: the pruning stops at a local minimum, which is expected, not a failure.)
4. Step 3: each `head_bias_*.log` ends with `HEADBIAS_DONE` and shows a table with `direction on (strength 1)` at a share near 0% and
   `head biases x1` / `letter-conditional head biases x1` rows (on the released direction the letter-conditional bias left 5%).
5. Step 4: four folders under `extras/mechanism/results/head_routed_simplify/`, each with 10 JSON files
   (`cram_{nq,trivia}_direction__{gpt1,gpt2,gpt3,one_fake,g_lowonly}_<run>_inline.json`) whose `summary.n` is 300 / 1000
   (212 / 772 for `g_lowonly`).

Do not change any setting of the scripts (`SCALES`, `PROMPTS`, `BUDGET`, `SCALE`, `DIR_SCALE`, the head sets) to make something
run; if a step cannot run as specified, report that. The only knobs meant for you are `BASE_PATH` (model location), `BS=4` on
`exp_relay_scaling.py` and `exp_head_bias.py` for a GPU under 40 GB, and `EVAL_BS=4` for step 4.

## 3. What to bring back

Commit on this branch and push it (or send the files another way):

- `extras/mechanism/results/raw/exp_relay_scaling_*.json` and `.pt` (4 + 4 files, about 6 MB each `.pt`; the smoke's `_smoke` files
  can be left out), `circuit_direction_new_*.json`, `exp_head_bias_llama31-inline-*.json`.
- `extras/mechanism/data/circuit/hp_new_inline.json` and `hp_new_ipython.json`.
- Steps 5–8: `extras/mechanism/results/raw/exp_{relay_content,question_content,question_removal,relay_cues,common_shift}_llama31-inline-{new,released}.pt`
  (and `.json` where written), with their logs.
- `extras/mechanism/results/head_routed_simplify/` (four folders, 40 JSON files, about 15 MB).
- The logs, which are gitignored where they land: copy `logs/relay_handoff.out`, `logs/relay_*.log`, `logs/circuit_new_*.log`,
  `logs/head_bias_*.log` and `logs/llama31-inline-*_cram_*_hp*.log` into `handoff/relay/logs/`, and the two package lists
  (`pip freeze`) into `handoff/relay/`.

Please do not run or change anything else on the branch, and do not merge it; the project's agent takes it from here.

## 4. What the experiments ask, for orientation only

A learned direction (one vector per layer, added to the hidden states of a marked passage) makes a frozen Llama-3.1-8B stop believing
the passage in proportion to a strength β. Earlier work on the released direction found (a) the share of a passage's pull on the
answer falls smoothly with β and reaches zero at β = 1 (the "discount law"), and (b) the direction's effect on the reply passes through
a core of 22 attention heads in layers 11–19 that act as a relay: each head's output changes by a nearly fixed vector per argued side.
The training recipe has since been simplified and new directions trained. This job measures, on the new directions: whether the
relay heads' output change is linear in β (step 1), whether the same heads carry the new directions' effect or the search finds a
different core (step 2), whether the fixed-bias replacement still reproduces the effect (step 3), and whether routing the new
direction through the 22 heads alone still gives its benchmark numbers (step 4). `METHOD.md` describes the direction,
`extras/mechanism/results/mechanism_ablation.md` the earlier findings (its finding 7 is the 22-head core, 16 the fixed bias, 13 the
relay), `docs/SIMPLIFY_RUN_2026-11-09.md` the new directions.
