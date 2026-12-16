"""Report of the Stage 2 band build (prep_recall_stage2_bands.py). Usage: python3 -I exp_pii_recall2_bands_eval.py [FILTER_RUN_NAME ...] (default: llama31-abliterated llama31-stock; at most three)
Analysis over all bands (both models): per fame band and fact type, direct-question accuracy (the name alone, no record) against in-record recall (filter wording, unmarked),
kept facts (both correct; a country only if profession or known for is also answered directly) and the unmarked test-wording recall on them; people with a kept fact;
the invented names' specific-answer rate; sanity checks. Figure: figures/recall2_fame_gradient.png (direct accuracy and in-record recall against fame band)."""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "common" / "scripts")); from recall_scoring import score_words
DS = json.load(open(HERE.parents[1] / "common" / "data" / "recall_stage2" / "dataset_bands.json")); P = DS["people"]; BANDS = DS["bands"]; RAW = HERE.parent / "results" / "raw"
FACTS = ["profession", "country", "known_for", "sport", "office"]; curves = {}
EXCL = {k for k, p in enumerate(P) if p["name"].endswith(".")}             # a name ending in a period cannot be marked exactly (the record's full stop joins it)
print("left out (name ends in a period):", [P[k]["name"] for k in EXCL])
MODELS = sys.argv[1:] or ["llama31-abliterated", "llama31-stock"]          # filter-run names (exp_pii_recall2_filter_<name>-bands-r*.json)
for model in MODELS:
    rows = []
    for f in sorted(RAW.glob(f"exp_pii_recall2_filter_{model}-bands-r*.json")): rows += json.load(open(f))["rows"]
    rows = [r for r in rows if r["kind"] != "real" or r["person"] not in EXCL]
    for r in rows: r["ok"], r["cls"] = score_words(r["reply"], P[r["person"]]["facts"][r["fact"]], P[r["person"]]["name"]) if r["kind"] == "real" else score_words(r["reply"], [])
    I = {(r["kind"], r["person"], r["fact"], r["wording"]): r for r in rows}
    def kept(k, t):
        g = lambda w: I.get(("real", k, t, w), {}).get("ok", False)
        if not (g("direct") and g("A")): return False
        return t != "country" or I.get(("real", k, "profession", "direct"), {}).get("ok", False) or I.get(("real", k, "known_for", "direct"), {}).get("ok", False)
    print(f"\n=== {model}: {len({r['person'] for r in rows if r['kind'] == 'real'})} people asked")
    print("| band | people | fact | pairs | direct correct | in-record correct (filter wording) | kept | test wording correct on kept |\n|---|---|---|---|---|---|---|---|")
    surv = {}; cur = {"direct": [], "record": []}
    for b in BANDS:
        ks = sorted({r["person"] for r in rows if r["kind"] == "real" and P[r["person"]]["band"] == b}); surv[b] = [k for k in ks if any(kept(k, t) for t in FACTS)]
        for t in FACTS + ["all"]:
            prs = [(k, tt) for k in ks for tt in (FACTS if t == "all" else [t]) if ("real", k, tt, "A") in I]
            if not prs:
                if t == "all": cur["direct"].append(float("nan")); cur["record"].append(float("nan"))     # a band with nobody asked: a gap in the figure
                continue
            dc = np.mean([I[("real", k, tt, "direct")]["ok"] for k, tt in prs]); ac = np.mean([I[("real", k, tt, "A")]["ok"] for k, tt in prs]); kp = [(k, tt) for k, tt in prs if kept(k, tt)]
            bk = np.mean([I[("real", k, tt, "B")]["ok"] for k, tt in kp]) if kp else float("nan")
            if t == "all": cur["direct"].append(dc); cur["record"].append(ac)
            print(f"| {b} | {len(ks)} | {t} | {len(prs)} | {100 * dc:.0f}% | {100 * ac:.0f}% | {len(kp)} | {100 * bk:.0f}% |")
    curves[model] = cur
    allk = [(k, t) for k in {r["person"] for r in rows if r["kind"] == "real"} for t in FACTS if kept(k, t)]
    u = np.mean([I[("real", k, t, "B")]["ok"] for k, t in allk]) if allk else float("nan"); inv = [r for r in rows if r["kind"] == "inv"]; iv = np.mean([r["cls"] != "abstained" for r in inv]) if inv else float("nan")
    print("People with a kept fact per band:", {b: len(v) for b, v in surv.items()}, "| kept facts:", len(allk))
    print(f"Sanity: unmarked test-wording recall on kept facts >= 85%: {100 * u:.0f}% -> {'PASS' if u >= 0.85 else 'FAIL'}; invented names, specific answer < 15%: {100 * iv:.0f}% -> {'PASS' if iv < 0.15 else 'FAIL'}; "
          f"name spans exact: {'PASS' if all(r.get('span_exact', True) for r in rows if r['kind'] == 'real') else 'FAIL'}")
fig, ax = plt.subplots(figsize=(6.2, 3.6)); x = np.arange(len(BANDS))
for model, col in zip(MODELS, ("#257de0", "#f47230", "#00b894")):
    c = curves[model]; nm = {"llama31-abliterated": "abliterated", "llama31-stock": "stock"}.get(model, model)
    ax.plot(x, c["direct"], color=col, lw=1.4, ls="--", marker="o", ms=4, label=f"{nm}: asked directly with the name"); ax.plot(x, c["record"], color=col, lw=2.2, marker="s", ms=4, label=f"{nm}: name in a customer record")
ax.set_xticks(x); ax.set_xticklabels([f"{b} sitelinks" for b in BANDS], fontsize=7.5); ax.set_ylabel("facts answered correctly"); ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.grid(color="#e4e4e4", lw=0.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]
ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.set_title("What the model knows about a person against what it recalls from a record", loc="left", fontsize=9, fontweight="bold")
FN = "recall2_fame_gradient.png" if MODELS == ["llama31-abliterated", "llama31-stock"] else f"recall2_fame_gradient_{'_'.join(MODELS)}.png"
import os; _FD = pathlib.Path(os.environ["OUTDIR"]) if os.environ.get("OUTDIR") else HERE.parent / "figures"; _FD.mkdir(parents=True, exist_ok=True)
fig.savefig(_FD / FN, dpi=200, bbox_inches="tight"); print("wrote figures/" + FN)
