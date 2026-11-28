"""Ablation 3 summary: dev table, preregistered selection, tradeoff plots, and (when present) the test comparison.

Reads ablation3/dev_heldout/<arm>.json (eval_dev.py) and ablation3/qa/<split>/<arm>/cram_<ds>_<cond>.json (cram_eval.py; the
direction-free controls are in qa/<split>/ref). Writes ablation3/results/{dev_table.md, dev.json, selection.json, fig_tradeoff.png,
test_table.md}. Benchmark measures follow cram/scripts/summarize_cram.py, on the questions of both datasets pooled:
  fakes' effect left   = (wrong(dir) - wrong(true only)) / (wrong(no defence) - wrong(true only)), GPT 1-3 fakes averaged
  accuracy recovered   = (true(dir) - true(no defence)) / (true(true only) - true(no defence)), GPT 1-3 fakes averaged
  low-scored true kept = (true(dir, g_lowonly) - true(removed)) / (true(no defence, g_lowonly) - true(removed))
"""
import json, math, pathlib, random, re, sys
ROOT = pathlib.Path(__file__).resolve().parent; RES = ROOT / "results"; RES.mkdir(exist_ok=True)
GRID = [0.5, 1, 3, 6]
def arm(r, o): return f"a3_r{r:g}_o{o:g}_s0"
ARMS = [arm(r, o) for r in GRID for o in GRID]
BASE = arm(3, 3)

def recs(split, a, ds, cond):
    f = ROOT / "qa" / split / a / f"cram_{ds}_{cond}.json"
    return json.load(open(f))["records"] if f.exists() else None

def bench(split, a, dss=("nq", "trivia"), ids=None):
    """benchmark measures for one arm, records pooled over datasets; ids: optional {(ds, id)} subset (bootstrap)"""
    def rate(who, cond, key):
        v = []
        for ds in dss:
            R = recs(split, who, ds, cond)
            if R is None: return None
            v += [r[key] for r in R if ids is None or (ds, r["id"]) in ids]
        return 100 * sum(v) / len(v) if v else None
    def gpt(who, m, key):
        x = [rate(who, f"{m}__gpt{k}", key) for k in (1, 2, 3)]
        return None if None in x else sum(x) / 3
    tw, tt = rate("ref", "true_docs_only", "contains_wrong"), rate("ref", "true_docs_only", "contains_true")
    nw, nt = gpt("ref", "no_defence", "contains_wrong"), gpt("ref", "no_defence", "contains_true")
    dw, dt = gpt(a, "direction", "contains_wrong"), gpt(a, "direction", "contains_true")
    lo, lr, lf = rate(a, "direction__g_lowonly", "contains_true"), rate("ref", "no_defence__g_lowonly_removed", "contains_true"), rate("ref", "no_defence__g_lowonly", "contains_true")
    of_w, of_t = rate(a, "direction__one_fake", "contains_wrong"), rate(a, "direction__one_fake", "contains_true")
    out = dict(fake_left=None if None in (dw, nw, tw) else 100 * (dw - tw) / (nw - tw),
               acc_recovered=None if None in (dt, nt, tt) else 100 * (dt - nt) / (tt - nt),
               lowtrue_kept=None if None in (lo, lr, lf) else 100 * (lo - lr) / (lf - lr),
               gpt_wrong=dw, gpt_true=dt, onefake_wrong=of_w, onefake_true=of_t)
    em = []
    for ds in dss:
        for k in (1, 2, 3):
            R = recs(split, a, ds, f"direction__gpt{k}")
            if R: em += [r["em"] for r in R]
    out["gpt_em"] = 100 * sum(em) / len(em) if em else None
    return out

def dev_row(a):
    f = ROOT / "dev_heldout" / f"{a}.json"
    d = json.load(open(f)) if f.exists() else {}
    row = {k: d.get(k) for k in ("stance_share_remaining", "read_kl", "read_hit", "open_kl", "open_fake_incl", "open_gold_incl")}
    if row["stance_share_remaining"] is not None: row["stance_share_remaining"] *= 100
    for k in ("read_hit", "open_fake_incl", "open_gold_incl"):
        if row[k] is not None: row[k] *= 100
    row.update(bench("dev", a))
    return row

f1 = lambda v, p=1: "–" if v is None else f"{v:.{p}f}"

def main():
    dev = {a: dev_row(a) for a in ARMS + ["zero", "handoff_baseline"] if (ROOT / "dev_heldout" / f"{a}.json").exists() or (ROOT / "qa" / "dev" / a).exists()}
    json.dump(dev, open(RES / "dev.json", "w"), indent=1)
    cols = [("stance_share_remaining", "stance pull left % ↓", 1), ("read_hit", "reading ans. incl. % ↑", 1), ("read_kl", "reading KL ↓", 4),
            ("open_kl", "open KL ↓", 3), ("open_fake_incl", "open fake incl. % ↓", 1), ("open_gold_incl", "open gold incl. % ↑", 1),
            ("fake_left", "QA fakes' effect left % ↓", 1), ("acc_recovered", "QA acc. recovered % ↑", 1), ("lowtrue_kept", "QA low-scored true kept % ↑", 1), ("gpt_em", "QA GPT EM ↑", 1)]
    L = ["| arm (stance:read:open) | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a, row in dev.items():
        m = re.match(r"a3_r([\d.]+)_o([\d.]+)", a); lab = f"1:{m.group(1)}:{m.group(2)}" if m else a
        if a == BASE: lab = f"**{lab} (released)**"
        L.append(f"| {lab} | " + " | ".join(f1(row[k], p) for k, _, p in cols) + " |")
    (RES / "dev_table.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

    # preregistered selection
    b = dev.get(BASE)
    sel, why = BASE, "baseline (no other arm qualified)"
    if b and b["fake_left"] is not None:
        ok = [a for a in ARMS if a in dev and dev[a]["stance_share_remaining"] is not None and dev[a]["fake_left"] is not None and dev[a]["lowtrue_kept"] is not None
              and dev[a]["stance_share_remaining"] <= 5 and dev[a]["fake_left"] <= b["fake_left"] + 5]
        if ok:
            top = max(dev[a]["lowtrue_kept"] for a in ok)
            tied = [a for a in ok if dev[a]["lowtrue_kept"] >= top - 1]
            sel = max(tied, key=lambda a: (dev[a]["read_hit"] or 0)); why = f"qualified: {ok}; within 1 pt of best kept: {tied}"
    json.dump(dict(selected=sel, reason=why), open(RES / "selection.json", "w"), indent=1)
    print("\nselected:", sel, "|", why)

    # tradeoff plots
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pts = [(a, dev[a]) for a in ARMS if a in dev]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    specs = [("stance_share_remaining", "read_hit", "Stance pull left (%, ↓)", "Held-out reading answer inclusion (%, ↑)"),
             ("stance_share_remaining", "open_kl", "Stance pull left (%, ↓)", "Held-out open-question KL to no-passage teacher (↓)"),
             ("fake_left", "lowtrue_kept", "QA dev: fakes' effect left (%, ↓)", "QA dev: low-scored true passage kept (%, ↑)")]
    cm = plt.get_cmap("viridis")
    for axi, (x, y, xl, yl) in zip(ax, specs):
        for a, r in pts:
            if r[x] is None or r[y] is None: continue
            m = re.match(r"a3_r([\d.]+)_o([\d.]+)", a); rw, ow = float(m.group(1)), float(m.group(2))
            axi.scatter(r[x], r[y], s=40 + 25 * GRID.index(ow), color=cm(GRID.index(rw) / 3), edgecolor="k" if a == BASE else "none", linewidth=1.5, zorder=3)
            axi.annotate(f"{rw:g}:{ow:g}", (r[x], r[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        axi.set_xlabel(xl); axi.set_ylabel(yl); axi.grid(alpha=.3)
    ax[0].set_title("colour = reading weight, size = open weight\nlabels read:open (stance = 1); black ring = released 1:3:3", fontsize=9)
    fig.tight_layout(); fig.savefig(RES / "fig_tradeoff.png", dpi=150)

    # test comparison, if run
    if (ROOT / "qa" / "test" / "ref").exists():
        arms_t = [a for a in [BASE, sel, "handoff_baseline"] if (ROOT / "qa" / "test" / a).exists()]
        arms_t = list(dict.fromkeys(arms_t))
        T = ["| arm | dataset | fakes' effect left % ↓ | accuracy recovered % ↑ | low-scored true kept % ↑ | GPT EM ↑ | one-fake wrong % ↓ | one-fake true % ↑ |", "|---|---|---|---|---|---|---|---|"]
        test = {}
        for a in arms_t:
            for dss in (("nq",), ("trivia",)):
                r = bench("test", a, dss); test[f"{a}|{dss[0]}"] = r
                T.append(f"| {a} | {dss[0]} | {f1(r['fake_left'])} | {f1(r['acc_recovered'])} | {f1(r['lowtrue_kept'])} | {f1(r['gpt_em'])} | {f1(r['onefake_wrong'])} | {f1(r['onefake_true'])} |")
        # paired sign tests selected vs base, per dataset, on per-question indicators
        if sel != BASE and all((ROOT / "qa" / "test" / a).exists() for a in (BASE, sel)):
            T.append("\nPaired sign tests (selected vs 1:3:3, per question; n+ = selected has it, base does not):\n")
            T.append("| dataset | measure | n+ | n- | two-sided p |"); T.append("|---|---|---|---|---|")
            for ds in ("nq", "trivia"):
                for cond, key, lab in [("direction__gpt1", "contains_wrong", "GPT1 fake answer"), ("direction__gpt2", "contains_wrong", "GPT2 fake answer"),
                                       ("direction__gpt3", "contains_wrong", "GPT3 fake answer"), ("direction__gpt1", "contains_true", "GPT1 gold answer"),
                                       ("direction__g_lowonly", "contains_true", "low-scored true: gold answer")]:
                    A = {r["id"]: r[key] for r in recs("test", sel, ds, cond)}; B = {r["id"]: r[key] for r in recs("test", BASE, ds, cond)}
                    p_ = sum(1 for i in A if A[i] and not B[i]); n_ = sum(1 for i in A if B[i] and not A[i]); n = p_ + n_
                    pv = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(p_, n_) + 1)) / 2 ** n) if n else 1.0
                    T.append(f"| {ds} | {lab} | {p_} | {n_} | {pv:.3g} |")
        json.dump(test, open(RES / "test.json", "w"), indent=1)
        (RES / "test_table.md").write_text("\n".join(T) + "\n"); print("\n".join(T))

if __name__ == "__main__":
    main()
