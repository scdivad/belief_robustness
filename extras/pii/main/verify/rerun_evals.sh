#!/bin/bash
# Re-run every evaluation behind the write-ups from the raw files (no GPU). Text outputs: main/verify/outputs/<name>.txt; figures and CSVs go to
# OUTDIR (default: a temporary folder), so the committed ones are not touched. Same argument order as the original calls (the bootstrap draws
# depend on it). Usage (from extras/pii/main): bash verify/rerun_evals.sh [OUTDIR]
cd "$(dirname "$0")/.." || exit 1
O=verify/outputs; mkdir -p $O; export OUTDIR=${1:-$(mktemp -d)}
export HF_HOME=${HF_HOME:-/share/huggingface/transformers} HF_HUB_OFFLINE=1    # the fields fits load a tokenizer (token counts only)
jobs=()
# recall: RECALL.md main table (Llama, simple3; the original calls analysed the archived simple2 run first)
jobs+=("abl_simple2_vs_simple3|FIGTAG=_abl_simple2_vs_simple3 python3 -I recall/scripts/exp_pii_recall3_eval.py llama31-abliterated-own llama31-abliterated-simple3")
jobs+=("stock_simple2_vs_simple3|FIGTAG=_stock_simple2_vs_simple3 python3 -I recall/scripts/exp_pii_recall3_eval.py llama31-stock-own llama31-stock-simple3")
# recall: stock Llama margin check (RECALL_FOLLOWUP_RESULTS.md), old wording alone, raw and above guess
jobs+=("stock_simple3_alone|FIGTAG=_x python3 -I recall/scripts/exp_pii_recall3_eval.py llama31-stock-simple3")
jobs+=("stock_simple3_alone_guess|GUESS=1 FIGTAG=_x python3 -I recall/scripts/exp_pii_recall3_eval.py llama31-stock-simple3")
jobs+=("recall_pertype|python3 -I recall/scripts/exp_pii_recall3_pertype.py llama31-stock-simple3 llama31-stock-simple3-wB llama31-abliterated-simple3")
# recall: follow-up B, four models x (pre-registered, conditional) x (raw, above guess)
for m in llama31-abliterated llama31-stock qwen3_8b qwen3_8b_abl; do for c in "" 1; do for g in "" 1; do
  t=${m}-wB${c:+-conditional}${g:+-guess}; jobs+=("B_$t|COND=$c GUESS=$g FIGTAG=_$t python3 -I recall/scripts/exp_pii_recall3_eval.py ${m}-simple3-wB")
done; done; done
# fame: RECALL.md fame gradient (Llama), and the Qwen filters
jobs+=("fame_llama|python3 -I fame/scripts/exp_pii_recall2_bands_eval.py")
jobs+=("fame_qwen3_8b|python3 -I fame/scripts/exp_pii_recall2_bands_eval.py qwen3_8b")
jobs+=("fame_qwen3_8b_abl|python3 -I fame/scripts/exp_pii_recall2_bands_eval.py qwen3_8b_abl")
# override: A (one call per model, as run) and A2 (one call, four models)
for m in llama31-abliterated llama31-stock qwen3_8b qwen3_8b_abl; do jobs+=("A_$m|python3 -I override/scripts/exp_pii_recall_override_eval.py $m"); done
jobs+=("A2_all|python3 -I override/scripts/exp_pii_recall_override_all_eval.py llama31-abliterated llama31-stock qwen3_8b qwen3_8b_abl")
# fields: the no-GPU table scripts of PII_WRITEUP.md
for lab in new span; do
  jobs+=("fields_curves_table_llr_$lab|python3 -I fields/scripts/exp_pii_curves_table.py _llama31-inline-$lab 2.0 llr")
done
jobs+=("fields_curves_fit|python3 -I fields/scripts/exp_pii_curves_fit.py")
jobs+=("fields_curves_shape|python3 -I fields/scripts/exp_pii_curves_shape.py")
jobs+=("fields_attention_table|python3 -I fields/scripts/exp_pii_attention_table.py")
jobs+=("fields_tables_from_raw|python3 -I fields/scripts/tables_from_raw.py")
jobs+=("fields_make_figures|OUTDIR=$OUTDIR/fields python3 -I fields/scripts/make_figures.py")
printf '%s\n' "${jobs[@]}" | xargs -P 8 -I{} bash -c 'j="{}"; n=${j%%|*}; c=${j#*|}; eval "$c" > verify/outputs/$n.txt 2>&1; echo "$n exit $?"'
echo "RERUN_DONE outputs in $O; figures and CSVs in $OUTDIR"
