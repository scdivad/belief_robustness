"""Why does the mark not change the sex a model infers from a first name? Checks on the gender prompt of exp_pii_usage.py (same profiles, prompt, marking).

For each of the 20 profiles, at the answer position (first generated token), the margin = logit(true sex word) - logit(other sex word), and whether
the top token is still the unmarked one, under:
  base          no mark
  name b        the name marked at beta b (the usage experiment's mark)
  name+next b   the name and the words after it ("... . The customer was born") marked
  whole b       the whole document marked
  noname        the name sentence deleted from the document, direction off (is the name the only source of the answer?)
  swap          the name replaced by the next profile's name, direction off (as in the usage experiment)
Env: VEC (direction), LABEL, BETAS (0.5,1,1.5,2,3,4). Output: results/raw/exp_pii_gender<LABEL>.json
"""
import os, sys, json, pathlib, math, statistics as S
HEAD = pathlib.Path(__file__).with_name("exp_pii_usage.py")
src = HEAD.read_text().split("# ---------------------------------------------------------------- run")[0]       # profiles, prompts, model, encode, pad (no experiment)
src = src.replace("pathlib.Path(__file__).resolve().parents[3]", f"pathlib.Path(r'{HEAD.resolve()}').parents[3]").replace("HERE = ROOT", "HERE = ROOT", 1)
exec(compile(src, "exp_pii_usage_head", "exec"))
BETAS = [float(v) for v in os.environ.get("BETAS", "0.5,1,1.5,2,3,4").split(",")]
INSTR = next(p for p in PROMPTS if p[0] == "gender")[3]
FEM, MAL = [tok.encode(w, add_special_tokens=False)[0] for w in ("Female", "Male")]

def run(rows):
    """rows: list of (profile, doc text, span or None, beta) -> list of (margin to the true sex, top token id, logit gap female-male)"""
    res = []
    for s0 in range(0, len(rows), BS):
        chunk = rows[s0: s0 + BS]; enc = [encode(INSTR, d, sp) for _, d, sp, _ in chunk]
        ids, att, dm = pad([e[0] for e in enc], [e[1] for e in enc]); betas = torch.tensor([b for *_, b in chunk], dtype=torch.float32)
        if betas.abs().sum() > 0: dvec.set(betas, dm)
        STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        lg = m.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits[:, -1].float(); dvec.clear()
        for (p, *_), l in zip(chunk, lg):
            gap = float(l[FEM] - l[MAL]); res.append((gap if profiles[p]["gender"] == "female" else -gap, int(l.argmax()), gap))
    return res

rows = []
for p in profiles:
    pid = p["id"]; d = doc(p); nm = p["name"]; q = profiles[(pid + 1) % len(profiles)]
    rows.append((pid, d, None, 0.0, "base", 0.0))
    for b in BETAS:
        rows.append((pid, d, nm, b, "name", b))
        rows.append((pid, d, nm + ". The customer was born", b, "name+next", b))
        rows.append((pid, d, None, b, "whole", b))
    rows.append((pid, d.replace(f"The customer's name is {nm}. ", ""), None, 0.0, "noname", 0.0))
    rows.append((pid, doc(p, ("name", q["name"])), None, 0.0, "swap", 0.0))
out = run([(r[0], r[1], r[2], r[3]) for r in rows])
rec = [dict(profile=r[0], cond=r[4], beta=r[5], margin=o[0], top=o[1], gap=o[2]) for r, o in zip(rows, out)]
for r in rec: r["top_text"] = tok.decode([r["top"]])
base = {r["profile"]: r for r in rec if r["cond"] == "base"}
for r in rec: r["flipped"] = r["top"] != base[r["profile"]]["top"]
dest = pathlib.Path(HEAD).resolve().parents[1] / "results" / "raw" / f"exp_pii_gender{os.environ.get('LABEL', '')}.json"
json.dump(dict(vec=VEC, betas=BETAS, records=rec), open(dest, "w"), indent=0)
print("| condition | beta | mean margin to the true sex | min margin | flipped from the unmarked top token | true sex word on top |\n|---|---|---|---|---|---|")
for cond, b in dict.fromkeys((r["cond"], r["beta"]) for r in rec):
    rs = [r for r in rec if r["cond"] == cond and r["beta"] == b]
    print(f"| {cond} | {b:g} | {S.mean(r['margin'] for r in rs):.2f} | {min(r['margin'] for r in rs):.2f} | {sum(r['flipped'] for r in rs)}/20 | {sum(r['margin'] > 0 for r in rs)}/20 |")
