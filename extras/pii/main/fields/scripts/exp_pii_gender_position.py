"""Position controls for exp_pii_gender.py / exp_pii_gender_controls.py (the gender prompt of exp_pii_usage.py): where does the extra effect of marking the
words after the name come from?

Margin = logit(true sex word) - logit(other sex word) at the answer position, 20 profiles; shares on the scale unmarked 0%, name sentence deleted 100%. At each beta:
  name         the name marked (reference)
  name+next    the name and the words after it ("... . The customer was born") marked (reference)
  after_only   the words after the name WITHOUT the name (". The customer was born"): if the sex information sits on those tokens, this removes some margin
  before       the same number of tokens as name+next taken immediately BEFORE the name ("... The customer's name is"): earlier tokens cannot see the name
               (causal attention), so they hold none of its information; any effect is the mark flowing into the name through attention, or proximity
  tokmatch     the same number of tokens from the closing "Account note" sentence (reference, as in exp_pii_gender_controls.py)
Env: VEC, LABEL, BETAS. Output: results/raw/exp_pii_gender_position<LABEL>.json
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
def tail_span(d, n):
    k = d.index("Account note:"); words = d[k:].split(" ")
    for j in range(1, len(words) + 1):
        sp = " ".join(words[:j]).rstrip(".")
        if ntok(d, sp) >= n: return sp
    return " ".join(words).rstrip(".")
def before_span(d, nm, n):
    """words immediately before the name, the shortest suffix of the document's text before the name that reaches n marked tokens (all of it if shorter)"""
    k = d.index(nm); pre = d[:k].rstrip(" "); words = pre.split(" ")
    for j in range(1, len(words) + 1):
        sp = " ".join(words[-j:])
        if ntok(d, sp) >= n: return sp
    return pre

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

rows = []; info = {}
for p in profiles:
    pid = p["id"]; d = doc(p); nm = p["name"]
    nxt = nm + ". The customer was born"; n = ntok(d, nxt); aft = ". The customer was born"; bef = before_span(d, nm, n); tm = tail_span(d, n)
    info[pid] = dict(n_name_next=n, n_after=ntok(d, aft), n_before=ntok(d, bef), n_tail=ntok(d, tm), before=bef, after=aft, tail=tm)
    rows.append((pid, d, None, 0.0, "base", 0.0))
    rows.append((pid, d.replace(f"The customer's name is {nm}. ", ""), None, 0.0, "noname", 0.0))
    for b in BETAS:
        for cond, sp in (("name", nm), ("name+next", nxt), ("after_only", aft), ("before", bef), ("tokmatch", tm)): rows.append((pid, d, sp, b, cond, b))
out = run([(r[0], r[1], r[2], r[3]) for r in rows])
rec = [dict(profile=r[0], cond=r[4], beta=r[5], margin=o[0], top=o[1]) for r, o in zip(rows, out)]
base = {r["profile"]: r for r in rec if r["cond"] == "base"}
for r in rec: r["flipped"] = r["top"] != base[r["profile"]]["top"]
dest = HEAD.resolve().parents[1] / "results" / "raw" / f"exp_pii_gender_position{os.environ.get('LABEL', '')}.json"
json.dump(dict(vec=VEC, betas=BETAS, spans=info, records=rec), open(dest, "w"), indent=0)
mb = S.mean(r["margin"] for r in rec if r["cond"] == "base"); mn = S.mean(r["margin"] for r in rec if r["cond"] == "noname")
print("marked tokens (mean): name+next %.1f, after only %.1f, before %.1f, tail %.1f; example before: %r; after: %r" % tuple(
    [S.mean(v[k] for v in info.values()) for k in ("n_name_next", "n_after", "n_before", "n_tail")] + [info[0]["before"], info[0]["after"]]))
print(f"unmarked margin {mb:.2f}, name deleted {mn:.2f}\n| condition | beta | mean margin | share of the name's contribution removed | flipped |\n|---|---|---|---|---|")
for cond in ["name", "name+next", "after_only", "before", "tokmatch"]:
    for b in BETAS:
        rs = [r for r in rec if r["cond"] == cond and r["beta"] == b]; mm = S.mean(r["margin"] for r in rs)
        print(f"| {cond} | {b:g} | {mm:.2f} | {100 * (mb - mm) / (mb - mn):.0f}% | {sum(r['flipped'] for r in rs)}/20 |")
