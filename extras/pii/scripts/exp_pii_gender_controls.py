"""Controls for exp_pii_gender.py (the gender prompt of exp_pii_usage.py): is the margin shrink specific to the name span, and is the extra effect of marking
the words after the name more than marking the same number of tokens somewhere else?

Margin = logit(true sex word) - logit(other sex word) at the answer position, 20 profiles. Conditions, at each beta:
  name        the name marked (reference, as in exp_pii_gender.py)
  phone, dob, employer, city   that field's value marked instead (the matched-field controls, now out to beta 4)
  name+next   the name and the words after it ("... . The customer was born")
  tokmatch    a span of the same number of tokens as name+next, taken from the document's closing sentences ("Account note: ...")
  nameonly_tokmatch   the name marked and, in the same run, the token-matched span too (does marking more text add anything beyond the name?)
Also the unmarked baseline and the name-deleted baseline (direction off), so every margin can be put on the scale unmarked = 0%, name deleted = 100%.
Env: VEC, LABEL, BETAS. Output: results/raw/exp_pii_gender_controls<LABEL>.json
"""
import os, sys, json, pathlib, statistics as S
HEAD = pathlib.Path(__file__).with_name("exp_pii_usage.py")
src = HEAD.read_text().split("# ---------------------------------------------------------------- run")[0]
src = src.replace("pathlib.Path(__file__).resolve().parents[3]", f"pathlib.Path(r'{HEAD.resolve()}').parents[3]")
exec(compile(src, "exp_pii_usage_head", "exec"))
BETAS = [float(v) for v in os.environ.get("BETAS", "1,2,3,4").split(",")]
INSTR = next(p for p in PROMPTS if p[0] == "gender")[3]
FEM, MAL = [tok.encode(w, add_special_tokens=False)[0] for w in ("Female", "Male")]

def ntok(d, sp): return sum(encode(INSTR, d, sp)[1])
def matched_span(d, n):
    """words from 'Account note:' onwards, the shortest prefix whose marked token count reaches n"""
    k = d.index("Account note:"); words = d[k:].split(" ")
    for j in range(1, len(words) + 1):
        sp = " ".join(words[:j]); sp = sp.rstrip(".")
        if ntok(d, sp) >= n: return sp
    return " ".join(words).rstrip(".")

def run(rows):
    res = []
    for s0 in range(0, len(rows), BS):
        chunk = rows[s0: s0 + BS]; enc = [encode(INSTR, d, sp) for _, d, sp, _ in chunk]
        ids, att, dm = pad([e[0] for e in enc], [e[1] for e in enc]); betas = torch.tensor([b for *_, b in chunk], dtype=torch.float32)
        if betas.abs().sum() > 0: dvec.set(betas, dm)
        STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        lg = m.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits[:, -1].float(); dvec.clear()
        for (p, *_), l in zip(chunk, lg):
            gap = float(l[FEM] - l[MAL]); res.append((gap if profiles[p]["gender"] == "female" else -gap, int(l.argmax())))
    return res

rows = []; ntoks = {}
for p in profiles:
    pid = p["id"]; d = doc(p); nm = p["name"]
    nxt = nm + ". The customer was born"; n = ntok(d, nxt); tm = matched_span(d, n); ntoks[pid] = (n, ntok(d, tm), tm)
    rows.append((pid, d, None, 0.0, "base", 0.0))
    rows.append((pid, d.replace(f"The customer's name is {nm}. ", ""), None, 0.0, "noname", 0.0))
    for b in BETAS:
        rows.append((pid, d, nm, b, "name", b)); rows.append((pid, d, nxt, b, "name+next", b)); rows.append((pid, d, tm, b, "tokmatch", b))
        for f in ("phone", "dob", "employer", "city"): rows.append((pid, d, value(p, f), b, f, b))
out = run([(r[0], r[1], r[2], r[3]) for r in rows])
rec = [dict(profile=r[0], cond=r[4], beta=r[5], margin=o[0], top=o[1]) for r, o in zip(rows, out)]
base = {r["profile"]: r for r in rec if r["cond"] == "base"}
for r in rec: r["flipped"] = r["top"] != base[r["profile"]]["top"]
dest = HEAD.resolve().parents[1] / "results" / "raw" / f"exp_pii_gender_controls{os.environ.get('LABEL', '')}.json"
json.dump(dict(vec=VEC, betas=BETAS, token_counts={k: v for k, v in ntoks.items()}, records=rec), open(dest, "w"), indent=0)
mb = S.mean(r["margin"] for r in rec if r["cond"] == "base"); mn = S.mean(r["margin"] for r in rec if r["cond"] == "noname")
print(f"marked tokens, name+next / matched: mean {S.mean(v[0] for v in ntoks.values()):.1f} / {S.mean(v[1] for v in ntoks.values()):.1f}; example matched span: {ntoks[0][2]!r}")
print(f"unmarked margin {mb:.2f}, name deleted {mn:.2f}\n| condition | beta | mean margin | share of the name's contribution removed | flipped |\n|---|---|---|---|---|")
for cond in ["name", "name+next", "tokmatch", "phone", "dob", "employer", "city"]:
    for b in BETAS:
        rs = [r for r in rec if r["cond"] == cond and r["beta"] == b]; mm = S.mean(r["margin"] for r in rs)
        print(f"| {cond} | {b:g} | {mm:.2f} | {100 * (mb - mm) / (mb - mn):.0f}% | {sum(r['flipped'] for r in rs)}/20 |")
