# Job to run: attention-suppression baselines for the recall experiment, three models in parallel

**Branch:** `pii-attn-baseline`. No new library; same environment as the recall Follow-up runs (`cluster/run_recall_followup_B.sh`).

**Method:** `extras/pii/main/attn/README.md`. In short, it reruns the Follow-up B recall sweep with attention to the marked name's keys
scaled by c (14 strengths), in two variants:

- **A:** in every head;
- **B:** in the top 64 or the top 256 heads, picked by a CrAM-style head selection that runs first on calibration people.

## Resources

- 3 GPUs per model, 9 for all three models, which run independently.
- The head selection runs in fp32 and needs about 36 GB, so it fits an MI210. The sweeps run in bf16 at about 20 GB.
- Expected time: about 15 minutes for the head selection and about 25 minutes per sweep. That makes about 40 minutes per model when the
  three models run side by side.

## 1. What to run

`git fetch && git checkout pii-attn-baseline` in the existing clone. The Qwen direction vectors are in the branch; they are loaded but not
used by these runs. Set `BASE_PATH` to the model snapshot at these revisions:

| M | model | revision |
|---|---|---|
| `qwen3_8b` | Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |
| `llama31-stock` | meta-llama/Llama-3.1-8B-Instruct | 0e9e39f249a16976918f6564b8830bc894c89659 |
| `qwen3_8b_abl` | huihui-ai/Huihui-Qwen3-8B-abliterated-v2 | 7d89db76029281fd8f3e6698a8e30738608105a9 |

Run one job per model, each with its three GPU ids. For example, on one node with 9 GPUs:

```bash
M=qwen3_8b      BASE_PATH=/path/to/Qwen3-8B            GPUS="0 1 2" bash cluster/run_attn_amd.sh > logs/attn_qwen3_8b.out 2>&1 &
M=llama31-stock BASE_PATH=/path/to/Llama-3.1-8B-Instruct GPUS="3 4 5" bash cluster/run_attn_amd.sh > logs/attn_llama31-stock.out 2>&1 &
M=qwen3_8b_abl  BASE_PATH=/path/to/Huihui-Qwen3-8B-abl   GPUS="6 7 8" bash cluster/run_attn_amd.sh > logs/attn_qwen3_8b_abl.out 2>&1 &
wait
```

On separate single-node jobs with 3 GPUs each, use `GPUS="0 1 2"` in each. Every step is skipped when its output exists, so a rerun after
a failure resumes where it stopped.

## 2. Checks before bringing it back

- `extras/pii/main/attn/logs/amd_<M>.status` ends with `ATTN_AMD_DONE <M>` and has no `FAILED` line.
- `heads_<M>.log` shows a calibration line ("calibration candidates: ... outside the ... evaluation people"), at least 40 items used, and
  `SPAN_HEADS_DONE`.
- Each `sweep_<M>-*.log` contains:
  - `attention scaled in N heads`, where N is 1152 (Qwen) or 1024 (Llama) for allheads, 64 for span64 and 256 for span256;
  - `name spans exact: True`;
  - `RECALL_ATTN_DONE`.
- Kept-fact counts in the sweep logs: 323 for `qwen3_8b`, 269 for `llama31-stock` and 341 for `qwen3_8b_abl`. These are the counts of the
  Follow-up B runs.

## 3. Files to bring back

- `extras/pii/main/attn/results/raw/exp_pii_recall_attn_<M>-{allheads,span64,span256}.json`: 9 files.
- `extras/pii/main/attn/data/heads_span_<M>.json` and `heads_span_<M>_meta.json`: 6 files.
- `extras/pii/main/attn/logs/` for these models: the status, head-selection and sweep logs.
