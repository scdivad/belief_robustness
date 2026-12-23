# Job to run: Gemma-3-4B-it, every experiment (direction, CrAM benchmark, recall test with attention baselines)

**Branch:** `gemma3-handoff`. It combines the recall line (`pii-attn-baseline`) and the CrAM line (`cram-qwen-handoff`), plus Gemma
support.

**Model:** `google/gemma-3-4b-it` (34 layers × 8 heads = 272 heads; local and global attention layers).

**Resources:** 4 GPUs (MI210). The model is small: about 9 GB in bf16 and 18 GB in fp32 for the head selections.

**Time:** expect about 4–5 hours end to end. Training the direction is the long step.

## What was changed for Gemma (tested locally)

- **Text-only checkpoint.** `cluster/make_gemma3_text.py` copies the decoder and LM head into `Gemma3ForCausalLM`. It checks itself
  against the full model in fp32 with eager attention, where the logits must be identical (they were: maximum difference 0.0), and it
  saves the result in bf16. Every script here then sees a plain causal LM.
- **Stop tokens.** Gemma's turn ends with `<end_of_turn>`; its `eos_token` is `<eos>`. The token is added in `chatfmt`, `aside`,
  `cram_eval` and `exp_pii_usage`, with unknown tokens filtered. The stop tokens for Llama are unchanged.
- **Head selection** (CrAM's `find_heads.py` and the span selection `select_heads_span.py`). Each layer gets its own rotary embedding and
  mask: local layers use a 1,024-token sliding window. The `CHECK=1` comparison blocks heads on each layer's own mask. The local smoke on
  2 NQ questions agreed with full forward passes on 99 of the top 100 heads.
- **Head counts as shares of the model's 272 heads.**
  - CrAM's evaluation (`HEADS_FRAC=1`): 894/1,024 → 237 heads for NQ, 506/1,024 → 134 for TriviaQA. Sweep C uses the same counts.
  - Span-level CrAM (sweep B): 64 and 256 of 1,024 → 17 and 68 heads.
- **Also tested locally:** stance-row building (Gemma's stance moves with the documents), and the CrAM evaluation smoke (replies stop at
  `<end_of_turn>`; exact match and F1 are scored).
- **Fixes after the first AMD run (job 623694):**
  - the stance prefix in `span_mask` (`e926595`);
  - the CrAM hook past the 1,024-token window (`f728c46`);
  - the empty fame plot (`405f3c3`).
- **The direction is scaled per layer** (`seplib/trust.py`, `train_direction.py`). Gemma's residual stream is 1,000–3,000× larger than
  Llama's, and 94–99% of its norm sits in about 5 fixed "massive activation" dimensions. The vector added at layer l is
  scale_l · t_l, where scale_l is the median norm of layer l's output without those 5 dimensions, divided by 10
  (`RESID_REF=10 RESID_DROP=5`, set in the cell). It is measured once on 32 training rows and saved in `scale.json`; `vectors.pt` holds
  the effective vectors.
- **History of the Gemma direction**, both earlier versions kept in the branch:
  - **`-unscaled`:** too small. Share of influence remaining 0.264.
  - **`-fullnorm`:** scaled by the full norm, trained on a local A100. Share remaining 0.063, but reading KL 0.45, against 0.07 for
    Llama. Its recall test looked fine: b\* = 1, recall 64% → 7%, readability unchanged.
  - **The robust scale** is expected to keep the removal and cut the reading cost. A local CPU check gave scales of 41, 77, 263, 811 and
    1,432 at layers 0, 8, 17, 25 and 32, against 88, 852, 3,230, 4,194 and 6,143 with the full norm.

## 1. What to run

```bash
git fetch && git checkout gemma3-handoff
GEMMA_SRC=/path/to/gemma-3-4b-it-snapshot GEMMA_TEXT=$HOME/models/gemma-3-4b-it-text GPUS="0 1 2 3" bash cluster/run_gemma3.sh > logs/gemma3.out 2>&1
```

`GEMMA_SRC` can also be the Hugging Face id `google/gemma-3-4b-it` when the cache is online; the model is gated, so it needs an accepted
licence.

The job runs these steps, and every step resumes on a rerun:

| GPU | steps |
|---|---|
| g0 | the text-only checkpoint; the simple3 direction (stance rows, prompts and targets, a training smoke, training); the knowledge filter; the Stage 3 sweep; Follow-up B (test wordings on dev, then the sweep with them) |
| g1, g2 | CrAM's head selection for Gemma (NQ and TriviaQA, fp32), in parallel with the direction; once the direction exists, the CrAM benchmark (no defence, CrAM, direction; gpt1–3, one_fake, g_lowonly and the scale rows; NQ 0–299, TriviaQA 0–999) |
| g0, g3 | after Follow-up B and the head lists: the attention baselines (span selection; A all heads; B 17 and 68 heads; C CrAM's QA lists, 237 and 134 heads) and the strict readability tests (exact copy, surname, spelling) for the direction and every sweep |

## 2. Checks before bringing it back

- `logs/gemma3.status` ends with `GEMMA3_DONE`, and none of the status files below has a `FAILED` line.
- `logs/gemma3_text.log`: both `T=` lines show `max |logit diff| 0.0000`.
- `logs/recall_qwen_gemma3_4b.status` (the direction and recall cell):
  - the training smoke and training finished;
  - `logs/train_direction_gemma3_4b-inline-simple3.log` prints "per-layer scale (RESID_REF 10, RESID_DROP 5)" with values near the CPU
    check above (tens to low hundreds in the early and middle layers, not thousands);
  - the final check line of training is printed. Report `share_remaining` (aim: about 0.1 or lower) and `read_kl` (the full-norm run had
    0.45, Llama 0.07). If `read_kl` is not clearly below 0.45, stop after Stage 3 and report before running the rest;
  - the line "People with a kept fact per band" lists people. With a 4B model there will be fewer than for Llama; report the number.
- `logs/recall_fB_gemma3_4b.status` ends with `RECALL_FB_DONE (gemma3_4b)`.
- `logs/gemma3_4b-inline-simple3_find_heads_{nq,trivia}.log`: the `CHECK question 0` line shows a top-100 overlap of at least 90/100.
  ("top-894 overlap" is meaningless with 272 heads.) Both end with `HEADS_DONE`.
- `logs/cram_gemma3_4b.status` ends with `CRAM_gemma3_4b_DONE`. The smoke lines show nonzero exact match for each method, and the
  evaluation logs print "CrAM heads: top 237 of 272" (NQ) and "top 134 of 272" (TriviaQA).
- `extras/pii/main/attn/logs/amd_gemma3_4b.status` ends with `ATTN_AMD_DONE gemma3_4b`. The sweep logs say "attention scaled in N
  heads" with N = 272, 17, 68, 237 and 134.

## 3. Files to bring back (push to `gemma3-handoff`)

- `direction/results/models/direction_gemma3_4b-inline-simple3/`: `vectors.pt`, `config.json`, `train_log.jsonl` (not the `ckpt_*`
  files)
- `direction/data/train/*g3_4b_inline*`
- `cram/data/heads/heads_scores_mean_{nq,trivia}_gemma3_4b-inline.json` and `cram/results/raw_simplify/cram_*_gemma3_4b-inline-simple3_inline.json`
- `extras/pii/main/fame/results/raw/exp_pii_recall2_filter_gemma3_4b-bands-r0.json`, `extras/pii/main/recall/results/recall_wordings_gemma3_4b.json`,
  `extras/pii/main/recall/results/raw/exp_pii_recall3_gemma3_4b-simple3*.json` (Stage 3 and wB), and the recall CSVs and figures those
  steps write
- `extras/pii/main/attn/data/heads_span_gemma3_4b*.json`, `extras/pii/main/attn/results/raw/*gemma3_4b*.json`
- every log and status file named above
