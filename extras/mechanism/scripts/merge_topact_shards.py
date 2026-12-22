"""Merge the shards of exp_topact_direction.py (2026-12-20): per corpus and layer, the corpus mean and SD pooled over the shards (weighted
by token count), each list re-ranked over the union of the shards' lists by raw value and cut to the run's TOPN (8 for the random
controls), every z-score and layer profile recomputed against the pooled statistics from the raw values the rows carry.
Usage: python merge_topact_shards.py <shard json> [<shard json> ...] <output json>"""
import json, sys
import numpy as np

paths, outp = sys.argv[1:-1], sys.argv[-1]
S = [json.load(open(p)) for p in paths]
assert len({s["nshards"] for s in S}) == 1 and sorted(s["shard"] for s in S) == list(range(S[0]["nshards"])), "every shard exactly once"
TOPN = S[0]["topn"]
def pooled(parts):   # [(mean, sd, n)] -> (mean, sd), elementwise for lists
    n = sum(p[2] for p in parts); mu = sum(np.array(p[0], dtype=float) * p[2] for p in parts) / n
    ex2 = sum((np.array(p[1], dtype=float) ** 2 + np.array(p[0], dtype=float) ** 2) * p[2] for p in parts) / n
    return mu, np.sqrt(np.maximum(ex2 - mu ** 2, 1e-24)), n
out = {k: S[0][k] for k in ("vec", "method", "topn")}; out.update(nshards=len(S), corpora={})
for cname in S[0]["corpora"]:
    C = [s["corpora"][cname] for s in S]; layers = list(C[0]["layers"])
    lab = {}
    for c in C:
        for k, v in c["label_counts"].items(): lab[k] = lab.get(k, 0) + v
    res = {"n_texts": sum(c["n_texts"] for c in C), "label_counts": lab, "layers": {}}
    MU, SD = {}, {}
    for l in layers:
        mu, sd, n = pooled([(c["layers"][l]["mean"], c["layers"][l]["sd"], c["layers"][l]["n_tokens"]) for c in C]); MU[l], SD[l] = mu, sd
        res["layers"][l] = {"mean": mu.tolist(), "sd": sd.tolist(), "n_tokens": n}
    def reprof(r):   # layer profile from the raw per-layer values, against the pooled steering statistics
        if "layer_raw" not in r: return r
        z = [(x - MU[l][0]) / SD[l][0] for x, l in zip(r["layer_raw"], layers)]
        r["layer_z"] = {l: round(float(v), 2) for l, v in zip(layers, z)}
        r["top_layers"] = [int(layers[k]) for k in np.argsort(z)[::-1][:3]]; r["bottom_layers"] = [int(layers[k]) for k in np.argsort(z)[:3]]
        return r
    for l in layers:
        for key in C[0]["layers"][l]:
            if key in ("mean", "sd", "n_tokens"): continue
            col = 0 if key.startswith("steer") else int(key.split()[0][4:]) + 1; top = key.endswith("top")
            rows = [r for c in C for r in c["layers"][l][key]]; rows.sort(key=lambda r: r["value"], reverse=top)
            rows = rows[: TOPN if col == 0 else 8]
            for r in rows: r["z"] = round((r["value"] - MU[l][col]) / SD[l][col], 2); reprof(r)
            res["layers"][l][key] = rows
    cm, csd, cn = pooled([(c["combined"]["mean"], c["combined"]["sd"], c["combined"]["n_tokens"]) for c in C])
    res["combined"] = {"mean": float(cm), "sd": float(csd), "n_tokens": cn}
    for pole in ("top", "bottom"):
        rows = [r for c in C for r in c["combined"][pole]]; rows.sort(key=lambda r: r["value"], reverse=(pole == "top")); rows = rows[:TOPN]
        for r in rows: r["z"] = round((r["value"] - cm) / csd, 2); reprof(r)
        res["combined"][pole] = rows
    out["corpora"][cname] = res
json.dump(out, open(outp, "w"), indent=1)
print("merged", len(S), "shards ->", outp, {c: out["corpora"][c]["n_texts"] for c in out["corpora"]})
