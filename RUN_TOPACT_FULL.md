# Job to run: top-activating examples of the simple3 direction on the full pile-10k corpus, as parallel as possible

Same branch (`jlens-simple3-handoff`) and environment as the earlier top-activating job (no new library). This run uses all 10,000 pile-10k
documents (first 256 tokens each) plus the project's own texts, keeps the top and bottom 60 per layer, drops exact duplicates, and is split
into shards that run independently on as many GPUs as are available; a merge step combines them exactly (pooled corpus statistics,
re-ranked lists). Forward passes only, bfloat16, about 20 GB per GPU (an MI210 holds one shard; more shards per GPU only if memory allows).
Total work is about 3.6 million tokens through Llama-3.1-8B-Instruct; on one MI210 roughly 20-30 minutes, so with N GPUs about that over N.

## 1. What to run

`git pull` in the existing clone (the branch should be at the commit named in the handoff message). Keep `HF_HUB_OFFLINE` unset on the first
run if pile-10k is not cached yet (the runner downloads it, about 30 MB). Set `BASE_PATH` to the model as before.

Either one node with several GPUs (one shard per visible GPU, merged at the end):

```bash
bash cluster/run_topact_full.sh > logs/topact_full.out 2>&1
```

or many single-GPU jobs (any N; for example N = 8), then the merge once all are done:

```bash
SHARD=k NSHARDS=8 bash cluster/run_topact_full.sh        # one job per k = 0..7
MERGE_ONLY=1 NSHARDS=8 bash cluster/run_topact_full.sh   # after all shards finished (CPU is enough)
```

## 2. Checks before bringing it back

- Every `logs/topact_full_shardNN.log` ends with `TOPACT_DONE`, no `Traceback`; each prints its share of "generic: ... texts (shard k of N)".
- The merge prints "merged N shards" with generic about 9,900-10,000 texts and ours about 2,900 texts, then `TOPACT_FULL_DONE`.

## 3. Files to bring back

- `extras/mechanism/results/raw/exp_topact_direction_llama31-inline-simple3_full.json` (the merged result)
- the shard logs `logs/topact_full_shard*.log` (the shard JSONs are not needed)
