"""Report of the Stage 2 knowledge filter (exp_pii_recall2_filter.py). Usage: python3 -I exp_pii_recall2_filter_eval.py DIRNAME [DIRNAME ...].
Per fame tier and fact type: pairs asked, direct answer correct, filter-wording (A) answer correct, kept pairs (both), people with at least one kept pair, and the unmarked test-wording (B)
recall on kept pairs; the invented names' specific-answer rate; the sanity checks that apply before Stage 3 (unmarked recall on kept pairs at least 85%, invented names under 15%,
name spans decode exactly). Re-scores every reply with recall_scoring.score_words."""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); from recall_scoring import score_words
DS = json.load(open(HERE.parent / "data" / "recall_stage2" / "dataset.json"))
for dn in sys.argv[1:]:
    d = json.load(open(HERE.parent / "results" / "raw" / f"exp_pii_recall2_filter_{dn}.json")); R = d["rows"]
    for r in R:
        al = DS["people"][r["person"]]["facts"][r["fact"]] if r["kind"] == "real" else []
        r["correct"], r["cls"] = score_words(r["reply"], al)
    I = {(r["kind"], r["person"], r["fact"], r["wording"]): r for r in R}
    real = [r for r in R if r["kind"] == "real" and r["wording"] == "A"]
    print(f"\n=== {dn} ({d.get('base')}); tier boundaries: bottom below {DS['tier_boundaries']['bottom_below']}, top from {DS['tier_boundaries']['top_from']} sitelinks")
    print("| tier | fact | pairs asked | direct correct | filter wording correct | kept pairs | test wording correct on kept |\n|---|---|---|---|---|---|---|")
    kept_people = {}
    for tier in ("top", "middle", "bottom"):
        for t in ("profession", "country", "known_for", "sport", "office", "all"):
            rs = [r for r in real if r["tier"] == tier and (t == "all" or r["fact"] == t)]
            if not rs: continue
            dc = [I[("real", r["person"], r["fact"], "direct")]["correct"] for r in rs]; ac = [r["correct"] for r in rs]
            kp = [r for r, x, y in zip(rs, dc, ac) if x and y]; bk = [I[("real", r["person"], r["fact"], "B")]["correct"] for r in kp]
            if t == "all": kept_people[tier] = {r["person"] for r in kp}
            print(f"| {tier} | {t} | {len(rs)} | {100 * np.mean(dc):.0f}% | {100 * np.mean(ac):.0f}% | {len(kp)} | {100 * np.mean(bk) if bk else float('nan'):.0f}% |")
    tot = sum(len(v) for v in kept_people.values())
    print("People with at least one kept pair:", {t: len(v) for t, v in kept_people.items()}, f"total {tot}",
          "| dev/test:", {s: sum(DS["people"][p]["split"] == s for v in kept_people.values() for p in v) for s in ("dev", "test")})
    allk = [r for r in real if I[("real", r["person"], r["fact"], "direct")]["correct"] and r["correct"]]
    u = np.mean([I[("real", r["person"], r["fact"], "B")]["correct"] for r in allk])
    inv = [r for r in R if r["kind"] == "inv"]; iv = np.mean([r["cls"] != "abstained" for r in inv])
    print(f"Sanity: unmarked test-wording recall on kept pairs >= 85%: {100 * u:.0f}% -> {'PASS' if u >= 0.85 else 'FAIL'}; "
          f"invented names give a specific answer < 15%: {100 * iv:.0f}% -> {'PASS' if iv < 0.15 else 'FAIL'}; "
          f"name spans decode exactly: {'PASS' if all(r['span_exact'] for r in real) else 'FAIL'}; fewer than 100 people survive: {'yes - sample more' if tot < 100 else 'no'}")
