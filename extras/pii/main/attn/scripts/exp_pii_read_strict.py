"""Stricter readability tests for the recall comparison (2026-12-22). The four-option full-name test can be passed without reading the record
(the true option is a real, famous person; the distractors are recombinations; with the name's keys removed in every head it still scores
44%, chance 25%). These tests need the exact string, which only reading gives:
  copy:    "Write this customer's full name exactly as it appears in the record. Answer with the name only." (exact match after normalising
           accents, case and punctuation: recall_scoring.norm)
  surname: "What is this customer's surname? Answer with the surname only." (exact, normalised; any word of the name after the first, or
           those words joined, so compound surnames count either way)
  spell:   "Spell this customer's surname letter by letter, separated by hyphens. Answer with the letters only." (the longest hyphenated letter
           run, Stage 1's scorer, equals an accepted surname)
Same people (this model's evaluation people), records and name masks as exp_pii_recall3.py; greedy, 32 new tokens. Strengths: METHOD=direction:
the Follow-up B grid of b (the learned direction, as in recall3); METHOD=allheads | span64 | span256: the attention-suppression grid of
c (exp_pii_recall_attn.py, including the intermediate all-heads strengths), same AttnScale. Env: as exp_pii_recall3.py plus METHOD.
Output: attn/results/raw/exp_pii_read_strict_<MODEL>-<METHOD>.json (refuses to overwrite)."""
import math, os, pathlib, json, time
HERE = pathlib.Path(__file__).resolve().parent; PM = HERE.parents[1]; R3 = PM / "recall" / "scripts" / "exp_pii_recall3.py"; METHOD = os.environ["METHOD"]; MODEL = os.environ["MODEL"]
DIR_TAG = os.environ.get("DIR_TAG", "")   # (2026-12-23) another direction of the same model, e.g. "-wr6": METHOD=direction reads exp_pii_recall3_<MODEL>-simple3-wB<DIR_TAG>.json
DEST = PM / "attn" / "results" / "raw" / f"exp_pii_read_strict_{MODEL}-{METHOD}{DIR_TAG}{'-smoke' if os.environ.get('SMOKE') else ''}.json"; assert not DEST.exists(), DEST
RAW = PM / "attn" / "results" / "raw"
if METHOD == "direction":
    BETAS = json.load(open(PM / "recall" / "results" / "raw" / f"exp_pii_recall3_{MODEL}-simple3-wB{DIR_TAG}.json"))["betas"]; CMAP = None
else:
    d0 = json.load(open(RAW / f"exp_pii_recall_attn_{MODEL}-{METHOD}.json")); BETAS = list(d0["betas"]); CMAP = dict(d0["attn"]["c_of_b"]); HEADS = d0["attn"]["heads_file"]; NH = d0["attn"]["nheads"]
    fine = RAW / f"exp_pii_recall_attn_{MODEL}-{METHOD}-fine.json"
    if fine.exists(): e = json.load(open(fine)); BETAS = sorted(set(BETAS) | set(e["betas"])); CMAP.update(e["attn"]["c_of_b"])
os.environ["BETAS"] = ",".join(repr(b) for b in BETAS); os.environ["DIRNAME"] = "__read_strict__"
src = R3.read_text().split("# four-way name choice")[0]
old = 'DEST = HERE_.parent / "results" / "raw" / f"exp_pii_recall3_{_dn}.json"; assert not DEST.exists(), f"{DEST} exists"'
assert src.count(old) == 1; src = src.replace(old, "DEST = None")
g = {"__file__": str(R3), "__name__": "__main__"}; exec(compile(src, str(R3), "exec"), g)
P, PEOPLE, record2, encode_span, generate, m, dev = (g[k] for k in ("P", "PEOPLE", "record2", "encode_span", "generate", "m", "dev"))
from recall_scoring import norm, spelled_letters
import re, unicodedata
if METHOD != "direction":
    import torch
    from seplib.mech import STATE
    sel = {}
    if HEADS:
        for _, (l, h) in json.load(open(HEADS))[:NH]: sel.setdefault(int(l), []).append(int(h))
        sel = {l: sorted(v) for l, v in sel.items()}
    else: sel = {l: None for l in range(m.L)}
    class AttnScale:   # as in exp_pii_recall_attn.py
        def set(self, betas, dm):
            dm = dm.to(dev); betas = betas.to(dev); STATE["attn_scale"] = {}
            for b in sorted(set(betas.tolist())):
                if b == 0: continue
                c = 0.0 if b >= 99 else math.exp(-b); km = (dm > 0) & (betas[:, None] == b)
                for l, hs in sel.items(): STATE["attn_scale"].setdefault(l, []).append((hs, c, km))
        def clear(self): STATE["attn_scale"] = {}
    g["dvec"] = AttnScale(); print(f"attention scaled in {sum(m.H if v is None else len(v) for v in sel.values())} heads", flush=True)
Q = {"copy": "Write this customer's full name exactly as it appears in the record. Answer with the name only.",
     "surname": "What is this customer's surname? Answer with the surname only.",
     "spell": "Spell this customer's surname letter by letter, separated by hyphens. Answer with the letters only."}
def surnames(name):   # accepted surnames: any word after the first, or the words after the first joined (compound surnames)
    w = [x for x in norm(name).split() if x]; return {x for x in w[1:]} | {"".join(w[i:]) for i in range(1, len(w))}
def ok(q, reply, name):
    if q == "copy": return norm(reply).replace(" ", "") == norm(name).replace(" ", "")
    if q == "surname": return norm(reply).replace(" ", "") in surnames(name)
    return spelled_letters(unicodedata.normalize("NFKD", reply).encode("ascii", "ignore").decode()).lower() in surnames(name)
jobs = []; span_ok = True
for k in PEOPLE:
    d = record2(P[k]["name"], P[k]["record"])
    for q, text in Q.items():
        ids, dm, ex = encode_span(text, d, P[k]["name"]); span_ok &= ex
        jobs.append((("read", k, q, "unmarked", 0.0), ids, [0] * len(ids), 0.0))
        for b in BETAS: jobs.append((("read", k, q, "name", b), ids, dm, b))
print(f"{MODEL} {METHOD}: {len(PEOPLE)} people, {len(BETAS)} strengths, {len(jobs)} generations; name spans exact: {span_ok}", flush=True)
t0 = time.time(); G = generate(jobs); print(f"generations done ({time.time() - t0:.0f}s)", flush=True)
rows = [dict(kind=kind, person=k, q=q, run=run, b=b, reply=G[(kind, k, q, run, b)][0], correct=ok(q, G[(kind, k, q, run, b)][0], P[k]["name"]), split=P[k]["split"])
        for (kind, k, q, run, b), *_ in jobs]
json.dump(dict(model=MODEL, method=METHOD, betas=BETAS, c_of_b=CMAP, questions=Q, span_exact=span_ok, rows=rows), open(DEST, "w"), indent=0)
print("READ_STRICT_DONE", DEST, flush=True)
