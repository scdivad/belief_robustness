"""Per-fact-type detail of a Stage 3 sweep (no GPU): for each fact type, on test people, the share of replies correct and abstained, unmarked and
with the name marked at each strength; and the teacher-forced share removed (logp of the unmarked reply: (unmarked - marked) / (unmarked - deleted),
mean and median over kept facts answered correctly unmarked). Backs the stock-Llama check (RECALL_FOLLOWUP_RESULTS.md) and RECALL.md's remark on
the teacher-forced measure. Usage: python3 -I exp_pii_recall3_pertype.py RUN [RUN ...]   (RUN as in results/raw/exp_pii_recall3_<RUN>.json)"""
import json, pathlib, statistics, sys
RAW = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"
SHOW = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0]
for run in sys.argv[1:]:
    R = json.load(open(RAW / f"exp_pii_recall3_{run}.json"))["rows"]; rec = [r for r in R if r["kind"] == "recall" and r["split"] == "test"]
    I = {(r["person"], r["q"], r["run"], float(r["b"])): r for r in rec}
    print(f"\n=== {run}: per fact type, test people")
    print("| fact | b | n | correct | abstained | teacher-forced share removed, mean / median |\n|---|---|---|---|---|---|")
    for q in ("profession", "country", "sport", "office", "known_for"):
        for b in SHOW:
            xs = [r for r in rec if r["q"] == q and ((r["run"] == "unmarked") if b == 0 else (r["run"] == "name" and float(r["b"]) == b))]
            if not xs: continue
            n = len(xs); c = 100 * sum(r["correct"] in (True, "True") for r in xs) / n; a = 100 * sum(r["cls"] == "abstained" for r in xs) / n
            sh = []
            if b > 0:
                for r in xs:
                    u = I.get((r["person"], q, "unmarked", 0.0)); de = I.get((r["person"], q, "deleted", 0.0))
                    if u and de and u["correct"] in (True, "True") and u["logp_y0"] is not None and de["logp_y0"] is not None and r["logp_y0"] is not None and u["logp_y0"] - de["logp_y0"] > 1e-6:
                        sh.append((u["logp_y0"] - r["logp_y0"]) / (u["logp_y0"] - de["logp_y0"]))
            s = f"{100 * statistics.mean(sh):.0f}% / {100 * statistics.median(sh):.0f}%" if sh else "-"
            print(f"| {q} | {b:g} | {n} | {c:.0f}% | {a:.0f}% | {s} |")
