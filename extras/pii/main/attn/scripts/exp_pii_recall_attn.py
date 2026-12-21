"""Attention-suppression baselines on the Follow-up B recall sweep (2026-12-21). The run is exp_pii_recall3.py unchanged (same people, kept
facts, frozen test wordings, records, name-token masks, greedy decoding, four-way name choice by letter logits, teacher-forced log-probs,
invented names, phone control, deleted / pseudonym / instruction runs), with one substitution: where that script adds the learned direction
on the marked tokens at strength b, this one scales attention to the marked tokens' keys instead.

Intervention: relative credibility c on the marked tokens. In every selected head of every selected layer, for every query (prompt and every
generated token, including attention to cached keys), the attention logit of each marked key gets + log c before the softmax. It is applied as
the exactly equivalent post-softmax form (seplib.mech STATE["attn_scale"]: the weights on the marked keys times c, then renormalised; in fp32
inside the softmax, so small log c are not lost to bf16 rounding of the logits). c = 1 is the unmodified model, c = 0 removes the keys
(CrAM's -inf). Which heads: HEADS unset = every head of every layer (baseline A); HEADS = a head list in CrAM's format [[score, [layer, head]], ...]
and NHEADS = how many of its top entries (baseline B, span-level CrAM). The four-way choice marks the name in the record only (as in recall3);
the options in the question are never marked.

Strength c is passed to recall3 as its b: b = -ln c (c = 0 -> b = 99); the output rows keep b, and the header maps b to c.
Env: as exp_pii_recall3.py (MODEL, BASE_PATH, VEC [loaded by the shared head, unused], WORDING, BS, SMOKE) plus CS (strengths c, comma-separated),
HEADS, NHEADS, DIRNAME. Output: extras/pii/main/attn/results/raw/exp_pii_recall_attn_<DIRNAME>.json (refuses to overwrite)."""
import math, os, pathlib
HERE = pathlib.Path(__file__).resolve().parent; PM = HERE.parents[1]; R3 = PM / "recall" / "scripts" / "exp_pii_recall3.py"
CS = [float(x) for x in os.environ.get("CS", "0.9,0.75,0.5,0.3,0.2,0.1,0.05,0.03,0.01,0.003,0.001,0.0001,0.00001,0").split(",")]
code = lambda c: 99.0 if c == 0 else -math.log(c)
os.environ["BETAS"] = ",".join(repr(code(c)) for c in CS)
DEST = PM / "attn" / "results" / "raw" / f"exp_pii_recall_attn_{os.environ['DIRNAME']}.json"; DEST.parent.mkdir(parents=True, exist_ok=True)
assert not DEST.exists(), f"{DEST} exists"
HEADS_FILE = os.environ.get("HEADS"); NHEADS = int(os.environ.get("NHEADS", 0))


class AttnScale:
    """stands in for the direction (same .set(betas, dm) / .clear() calls): per row, c = exp(-b) on the marked keys"""
    def __init__(self, n_layers, n_heads, dev):
        import json
        self.dev = dev
        if HEADS_FILE:
            sel = json.load(open(HEADS_FILE))[:NHEADS]; self.heads = {}
            for _, (l, h) in sel: self.heads.setdefault(int(l), []).append(int(h))
            self.heads = {l: sorted(v) for l, v in self.heads.items()}
        else: self.heads = {l: None for l in range(n_layers)}
        self.n = sum(n_heads if v is None else len(v) for v in self.heads.values())
    def set(self, betas, dm):
        from seplib.mech import STATE
        import torch
        dm = dm.to(self.dev); betas = betas.to(self.dev); STATE["attn_scale"] = {}
        for b in sorted(set(betas.tolist())):
            if b == 0: continue
            c = 0.0 if b >= 99 else math.exp(-b); km = (dm > 0) & (betas[:, None] == b)
            for l, hs in self.heads.items(): STATE["attn_scale"].setdefault(l, []).append((hs, c, km))
    def clear(self):
        from seplib.mech import STATE
        STATE["attn_scale"] = {}


src = R3.read_text()
for old, new in [('DEST = HERE_.parent / "results" / "raw" / f"exp_pii_recall3_{_dn}.json"; assert not DEST.exists(), f"{DEST} exists"', "DEST = ATTN_DEST"),
                 ("t0 = time.time(); GJ = {}", "dvec = AttnScale(m.L, m.H, dev);print(f'attention scaled in {dvec.n} heads over {len(dvec.heads)} layers', flush=True); ATTN_META['n_heads'] = dvec.n\nt0 = time.time(); GJ = {}"),
                 ("json.dump(dict(vec=VEC,", "json.dump(dict(attn=ATTN_META, vec=VEC,")]:
    assert src.count(old) == 1, old; src = src.replace(old, new)
src = src.replace("RECALL3_DONE", "RECALL_ATTN_DONE")
meta = dict(c_of_b={repr(code(c)): c for c in CS}, heads_file=HEADS_FILE, nheads=NHEADS if HEADS_FILE else "all",
            form="post-softmax: weights on marked keys times c, renormalised (= + log c on the logits)")
g = {"__file__": str(R3), "__name__": "__main__", "ATTN_DEST": DEST, "ATTN_META": meta, "AttnScale": AttnScale}
exec(compile(src, str(R3), "exec"), g)
