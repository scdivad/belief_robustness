"""Write main/MANIFEST.md from verify/manifest.csv (made by check_numbers.py): a summary, the numbers that do not reproduce, then one row per number."""
import csv, collections, pathlib
MAIN = pathlib.Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(MAIN / "verify" / "manifest.csv")))
cnt = collections.Counter(r["status"] for r in rows); bydoc = collections.Counter((r["doc"], r["status"]) for r in rows)
docs = ["RECALL.md", "RECALL_FOLLOWUP_RESULTS.md", "PII_WRITEUP.md"]; sts = sorted(cnt, key=lambda s: (not s.startswith("reproduced"), s))
L = ["# Manifest of reported numbers", "",
     "One row per number in the write-ups (`../RECALL.md`, `../RECALL_FOLLOWUP_RESULTS.md`, `../PII_WRITEUP.md`): the script that computes it, the result",
     "file it is computed from, the model, the direction and the split, and whether it reproduces. Paths are relative to `extras/pii/main/`.", "",
     "**How it was checked (2026-12-16).** `verify/rerun_evals.sh` re-ran every evaluation script on the raw files (no GPU; same argument order as the",
     "original calls, since the bootstrap draws depend on it); its text outputs are in `verify/outputs/`. Where the original run logs exist, the re-run",
     "outputs are identical to them (all B, A, A2 and filter reports; every fields table). `verify/check_numbers.py` then looks for each number of a",
     "write-up line in its section's outputs: *reproduced* = on one output line together with other numbers of the same sentence or table cell (two",
     "for prose, three for table rows); *adjacent output lines* = the same, within six consecutive lines (tables that print one strength per line);",
     "the rest was classified by hand (`verify/manual_checks.py`). The automatic match is evidence, not proof: a common value can co-occur by",
     "chance, which is why the per-type values behind the stock-Llama check were given their own script (`recall/scripts/exp_pii_recall3_pertype.py`).",
     "Regenerate: `bash verify/rerun_evals.sh && python3 -I verify/check_numbers.py && python3 -I verify/write_manifest.py`.", "",
     "## Summary", "", "| status | " + " | ".join(docs) + " | all |", "|---|" + "---|" * (len(docs) + 1)]
for s in sts: L.append(f"| {s} | " + " | ".join(str(bydoc[(d, s)]) for d in docs) + f" | {cnt[s]} |")
L.append(f"| **total** | " + " | ".join(str(sum(v for (d, _), v in bydoc.items() if d == dd)) for dd in docs) + f" | {len(rows)} |")
L += ["", "## Numbers that do not reproduce from an evaluation script", "", "| write-up line | number | context | why |", "|---|---|---|---|"]
for r in rows:
    if r["status"].startswith("NOT"): L.append(f"| {r['doc']}:{r['line']} | {r['number']} | {r['context'].replace('|', '/')} | {r['note'] or r['status']} |")
L += ["", "## Every number", "", "Model and direction: the column's model in tables with one column per model; otherwise the section's. PII_WRITEUP.md uses Llama-3.1-8B-Instruct",
      "with the recipe of record (`direction_llama31-inline-simple2`, \"new\" in file names) and the span-trained direction (`..._span`).", "",
      "| write-up line | number | context | script | result file | model | direction | split | status |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    st = r["status"] + (f" ({r['note']})" if r["note"] else "")
    L.append(f"| {r['doc']}:{r['line']} | {r['number']} | {r['context'].replace('|', '/')} | `{r['script']}` | `{r['result']}` | {r['model']} | {r['direction']} | {r['split']} | {st} |")
(MAIN / "MANIFEST.md").write_text("\n".join(L) + "\n"); print(f"MANIFEST.md: {len(rows)} rows; {dict(cnt)}")
