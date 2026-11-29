"""Table of exp_channels.py outputs: influence remaining per condition with 95% bootstrap bands over claim pairs, the attention mass on
the document relative to the frozen model, and the share of prompts still moved (prompts whose own influence remaining is above 50%,
among those the document moves under the frozen model by more than 1 log-odds unit).
Usage: python analyze_channels.py <exp_channels_*.json> [more files]   (one table per file; N_BOOT, SEED optional)."""
import json, os, sys
import numpy as np

N_BOOT = int(os.environ.get("N_BOOT", 1000)); SEED = int(os.environ.get("SEED", 0))


def table(path):
    d = json.load(open(path)); items = d["items"]; keys = np.array([it[0] for it in items]); uk = sorted(set(keys))
    lo = {k: np.array(v["lo"], dtype=float) for k, v in d["conds"].items()}; ms = {k: np.array(v["mass"], dtype=float) for k, v in d["conds"].items()}
    rng = np.random.default_rng(SEED); idx = {k: np.where(keys == k)[0] for k in uk}
    boots = [np.concatenate([idx[k] for k in rng.choice(uk, len(uk), replace=True)]) for _ in range(N_BOOT)]
    den_i = lo["untrained"] - lo["neutral"]; big = np.abs(den_i) > 1.0

    def share(c, sel): return (lo[c][sel] - lo["neutral"][sel]).mean() / den_i[sel].mean()

    rows = []
    for c in lo:
        bs = np.array([share(c, b) for b in boots]); own = (lo[c] - lo["neutral"]) / den_i
        rows.append((c, share(c, np.arange(len(items))), np.percentile(bs, 2.5), np.percentile(bs, 97.5), ms[c].mean() / ms["untrained"].mean(), float(np.mean(own[big] > 0.5))))
    print(f"\n### {os.path.basename(path)}: {len(items)} prompts, {len(uk)} claim pairs; frozen-model influence {den_i.mean():.2f} log-odds "
          f"({int(big.sum())} prompts moved by more than 1 log-odds unit); bands = 2.5th-97.5th percentile of the mean over {N_BOOT} resamples of the claim pairs\n")
    print("| condition | influence remaining (lower is better) | 95% band | attention on the document (1.00x = frozen model) | prompts still moved (own influence remaining above 50%) |")
    print("|---|---|---|---|---|")
    for c, s, a, b, mm, mv in rows: print(f"| {c} | {s * 100:.0f}% | {a * 100:.0f}% to {b * 100:.0f}% | {mm:.2f}x | {mv * 100:.0f}% |")
    return rows


for p in sys.argv[1:]: table(p)
