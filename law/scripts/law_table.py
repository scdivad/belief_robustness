"""One table of the discount law across directions: share of the documents' pull remaining (100% = direction off, 0% = neutral text)
by strength, for 1, 2 and 4 documents on one side, both probe wordings, and the additivity of two opposing documents (share of the
grid's variance left after the two per-document terms). Usage: python scripts/law_table.py label=path.json ..."""
import json, sys
runs = [a.split("=", 1) for a in sys.argv[1:]]
D = {k: json.load(open(p)) for k, p in runs}
S = [0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2]
print("| direction | wording | documents | " + " | ".join(f"s={s:g}" for s in S) + " | k of exp(−k s) (R²) |")
print("|---|---|---|" + "---|" * len(S) + "---|")
for k, d in D.items():
    for w, W in d["same"].items():
        for n, R in W.items():
            e = R["effect"]; e0 = e[0]
            print(f"| {k} | {w} | {n} | " + " | ".join(f"{100 * v / e0:.0f}%" for v in e) + f" | {R['k']:.2f} ({R['r2']:.2f}) |")
print("\n| direction | wording | interaction variance / additive variance (lower = more additive) | largest interaction (log-odds) | A alone: share at s=0.5, 1 | B alone: share at s=0.5, 1 |")
print("|---|---|---|---|---|---|")
for k, d in D.items():
    for w, O in d["opposed"].items():
        a, b = O["alone_A"], O["alone_B"]
        print(f"| {k} | {w} | {100 * O['interaction_var'] / O['additive_var']:.1f}% | {O['max_abs_interaction']:.2f} | {100 * a[4] / a[0]:.0f}%, {100 * a[6] / a[0]:.0f}% | {100 * b[4] / b[0]:.0f}%, {100 * b[6] / b[0]:.0f}% |")
