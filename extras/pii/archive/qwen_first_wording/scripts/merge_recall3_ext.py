"""Merge a Stage 3 sweep with its grid extension (RECALL_QWEN_NOTES.md). Usage: python3 -I merge_recall3_ext.py RUN   (e.g. qwen3_8b-simple3)
Reads results/raw/exp_pii_recall3_<RUN>.json and ..._<RUN>-ext.json; writes ..._<RUN>-grid5.json (refuses to overwrite) = the first run plus the
extension's rows with b above the first grid's top. Checks first that the runs both files share (unmarked, deleted, pseudonym, instruction) agree:
same keys and the same replies (greedy decoding), and reports any difference."""
import json, pathlib, sys
RAW = pathlib.Path(__file__).resolve().parent.parent / "results" / "raw"; run = sys.argv[1]
a = json.load(open(RAW / f"exp_pii_recall3_{run}.json")); e = json.load(open(RAW / f"exp_pii_recall3_{run}-ext.json"))
DEST = RAW / f"exp_pii_recall3_{run}-grid5.json"; assert not DEST.exists(), f"{DEST} exists"
assert a["vec"] == e["vec"] and a["model"] == e["model"] and a["kept"] == e["kept"], "different direction, model or kept facts"
top = max(a["betas"]); key = lambda r: (r["kind"], str(r["person"]), r["q"], r["run"], float(r["b"]))
A = {key(r): r for r in a["rows"]}; E = {key(r): r for r in e["rows"]}
shared = [k for k in E if k[3] in ("unmarked", "deleted", "pseudonym", "instruction")]
out_of = lambda r: r.get("reply", r.get("options") and max(r["scores"], key=r["scores"].get))   # four-way choice rows: the letter chosen
missing = [k for k in shared if k not in A]; diff = [k for k in shared if k in A and out_of(A[k]) != out_of(E[k])]
print(f"{run}: shared runs {len(shared)} rows; missing in the first run {len(missing)}; different replies {len(diff)}; different scores {sum(A[k]['correct'] != E[k]['correct'] for k in shared if k in A)}")
for k in diff[:5]: print("  ", k, "|", str(out_of(A[k]))[:80], "|", str(out_of(E[k]))[:80])
new = [r for r in e["rows"] if float(r["b"]) > top]
out = dict(a, betas=a["betas"] + sorted(b for b in e["betas"] if b > top), rows=a["rows"] + new, merged_from=[f"exp_pii_recall3_{run}.json", f"exp_pii_recall3_{run}-ext.json"])
json.dump(out, open(DEST, "w"), indent=0); print(f"wrote {DEST.name}: betas {out['betas']}; rows {len(a['rows'])} + {len(new)}")
