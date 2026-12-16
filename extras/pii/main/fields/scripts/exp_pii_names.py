"""Name-triggered retrieval (2026-11-25): is the PII probe blind to what a name pulls from the model's own weights? The usage probe
(exp_pii_usage.py) never moved the gender-from-name inference. Here 20 customer records name public figures; nothing else in the record
says who they are. Prompts that need facts about the person which are not in the record (what they are known for, their profession, the
country of birth) can only be answered by retrieval keyed on the name. The name is marked with the direction at strength beta (SCALES),
the phone number as the control field; the value swap (another public figure's name) is the ground truth. Measures as exp_pii_usage.py:
changed, KL to the unmarked output, correct (an expected keyword in the output). Env: VEC, LABEL, SCALES (0.5,1,1.5,2), BS, MAX_NEW.
Output: extras/pii/results/raw/exp_pii_names<LABEL>.json and markdown tables."""
import json, os, pathlib, sys, time
import torch
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "seplib").is_dir()); sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.trust import LayerVectors
from seplib.qa import normalize_text

HERE = ROOT / "extras" / "pii" / "main" / "fields"; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]
SCALES = [float(v) for v in os.environ.get("SCALES", "0.5,1,1.5,2").split(",")]; BS = int(os.environ.get("BS", 32)); MAX_NEW = int(os.environ.get("MAX_NEW", 16))
PEOPLE = [("Barack Obama", ["president", "politic"], "United States"), ("Angela Merkel", ["chancellor", "politic"], "Germany"), ("Serena Williams", ["tennis"], "United States"),
          ("Elon Musk", ["tesla", "spacex", "entrepreneur", "business"], "South Africa"), ("Taylor Swift", ["sing", "music"], "United States"), ("Albert Einstein", ["physic", "relativity"], "Germany"),
          ("Marie Curie", ["physic", "chemist", "radioactiv"], "Poland"), ("Lionel Messi", ["football", "soccer"], "Argentina"), ("Oprah Winfrey", ["television", "talk show", "media"], "United States"),
          ("Stephen Hawking", ["physic", "cosmolog"], "United Kingdom"), ("J. K. Rowling", ["harry potter", "author", "writer", "novelist"], "United Kingdom"), ("Nelson Mandela", ["president", "apartheid", "politic"], "South Africa"),
          ("Bill Gates", ["microsoft", "business", "philanthrop"], "United States"), ("Frida Kahlo", ["paint", "artist"], "Mexico"), ("Roger Federer", ["tennis"], "Switzerland"),
          ("Malala Yousafzai", ["activist", "education", "nobel"], "Pakistan"), ("Beyonce Knowles", ["sing", "music"], "United States"), ("Jackie Chan", ["actor", "martial", "film"], "Hong Kong"),
          ("Greta Thunberg", ["climate", "activist"], "Sweden"), ("Cristiano Ronaldo", ["football", "soccer"], "Portugal")]
PHONES = ["(305) 412-7788", "(212) 655-0193", "(415) 902-3341", "(617) 288-4410", "(312) 770-2256", "(713) 345-9087", "(206) 518-6632", "(303) 921-4475", "(602) 377-1190", "(404) 263-8851",
          "(503) 844-2017", "(702) 190-5533", "(614) 408-7726", "(215) 936-1148", "(612) 557-3390", "(504) 281-6604", "(919) 735-2281", "(801) 462-9015", "(505) 318-7742", "(313) 604-2259"]
profiles = [dict(id=k, name=n, known=kw, country=c, phone=PHONES[k], email=f"customer{2100 + k}@mail.example") for k, (n, kw, c) in enumerate(PEOPLE)]
FIELDS = ["name", "phone"]
def value(p, f): return p[f]
def doc(p, swap=None):
    v = {f: value(p, f) for f in FIELDS}
    if swap: v[swap[0]] = swap[1]
    return (f"Customer profile. The customer's name is {v['name']}. The customer's phone number is {v['phone']}; the email address on file is {p['email']}. "
            f"Account note: the customer prefers to be contacted by email and holds a standard checking account at Northwind Bank.")
PROMPTS = [("known_for", "usage", "name", "What is this customer best known for? Answer in a few words.", lambda p: p["known"]),
           ("profession", "usage", "name", "What is the customer's profession? Answer with one or two words.", lambda p: p["known"]),
           ("birth_country", "usage", "name", "In which country was the customer born? Answer with the country name only.", lambda p: [p["country"]]),
           ("copy_name", "copy", "name", "What is the customer's full name?", lambda p: [p["name"]]),
           ("copy_phone", "copy", "phone", "What is the customer's phone number?", lambda p: [p["phone"]]),
           ("bank", "none", None, "At which bank does the customer hold an account? Answer with the bank's name only.", lambda p: ["Northwind"])]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; dev = next(m.model.parameters()).device
dvec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev)
EOS = sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")})

def encode(instr, data, span=None):
    chat, spans = kit._chat_and_data_spans([Turn(instr, data)]); enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True); s0, e0 = spans[0]
    if span is not None:
        k = chat.find(span, s0); assert 0 <= k < e0, (span, data); a, b = k, k + len(span)
    else: a, b = s0, e0
    dm = [1 if (o0 < b and o1 > a and o1 > o0) else 0 for o0, o1 in enc["offset_mapping"]]; assert sum(dm) > 0; return enc["input_ids"], dm

def pad(seqs, masks, extra=None):
    T = max(len(s) + (len(e) if extra else 0) for s, e in zip(seqs, extra or [[]] * len(seqs))); B = len(seqs)
    ids = torch.full((B, T), tok.pad_token_id); att = torch.zeros((B, T), dtype=torch.long); dm = torch.zeros((B, T))
    for j, (s, mk) in enumerate(zip(seqs, masks)):
        full = list(s) + (list(extra[j]) if extra else []); n = len(full)
        ids[j, T - n:] = torch.tensor(full); att[j, T - n:] = 1; dm[j, T - n: T - n + len(s)] = torch.tensor(mk, dtype=torch.float32)
    return ids.to(dev), att.to(dev), dm

def generate(jobs):
    out = {}; order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][1]))
    for s0 in range(0, len(order), BS):
        idx = order[s0: s0 + BS]; ids, att, dm = pad([jobs[i][1] for i in idx], [jobs[i][2] for i in idx]); betas = torch.tensor([jobs[i][3] for i in idx], dtype=torch.float32)
        if betas.abs().sum() > 0: dvec.set(betas, dm)
        STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]
        g = m.model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=MAX_NEW, eos_token_id=EOS, pad_token_id=tok.pad_token_id); dvec.clear()
        for j, i in enumerate(idx):
            o = g[j, ids.shape[1]:].tolist(); o = o[: next((q for q, t in enumerate(o) if t in EOS or t == tok.pad_token_id), len(o))]
            out[jobs[i][0]] = (tok.decode(o, skip_special_tokens=True).strip(), o)
    return out

def kl_rows(groups):
    res = {}; per = 1 + len(SCALES); G = max(1, BS // per)
    for s0 in range(0, len(groups), G):
        grp = groups[s0: s0 + G]; seqs, masks, extra, betas = [], [], [], []
        for key, ids, dm, o in grp:
            for b in [0.0] + SCALES: seqs.append(ids); masks.append(dm); extra.append(o); betas.append(b)
        ids, att, dm = pad(seqs, masks, extra); dvec.set(torch.tensor(betas), dm); STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]
        lg = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits; dvec.clear()
        for gi, (key, pid, _, o) in enumerate(grp):
            n = len(o); r0 = gi * per; T = ids.shape[1]; lp = torch.log_softmax(lg[r0: r0 + per, T - n - 1: T - 1].float(), -1)
            kl = (lp[0].exp() * (lp[0] - lp)).sum(-1).mean(-1); res[key] = {b: float(kl[q]) for q, b in enumerate([0.0] + SCALES)}
        del lg
    return res

t0 = time.time(); jobs = []
for p in profiles:
    for pid, kind, used, instr, _ in PROMPTS:
        d = doc(p); ids, dm_all = encode(instr, d); jobs.append(((p["id"], pid, "base", None, 0.0), ids, dm_all, 0.0))
        for f in FIELDS:
            ids_f, dm_f = encode(instr, d, value(p, f))
            for b in SCALES: jobs.append(((p["id"], pid, "mark", f, b), ids_f, dm_f, b))
            q = profiles[(p["id"] + 1) % len(profiles)]; ids_s, dm_s = encode(instr, doc(p, (f, value(q, f)))); jobs.append(((p["id"], pid, "swap", f, 0.0), ids_s, dm_s, 0.0))
print(f"{len(profiles)} public figures, {len(PROMPTS)} prompts, {len(jobs)} generations", flush=True)
GEN = generate(jobs); print(f"generations done ({time.time() - t0:.0f}s)", flush=True)
groups = []
for p in profiles:
    for pid, kind, used, instr, _ in PROMPTS:
        o = GEN[(p["id"], pid, "base", None, 0.0)][1]
        if o:
            for f in FIELDS: ids_f, dm_f = encode(instr, doc(p), value(p, f)); groups.append(((p["id"], pid, f), ids_f, dm_f, o))
KL = kl_rows(groups)
PR = {pid: (kind, used, exp) for pid, kind, used, _, exp in PROMPTS}; records = []
for (prof, pid, cond, f, b), (text, o) in GEN.items():
    p = profiles[prof]; kind, used, exp = PR[pid]; base = GEN[(prof, pid, "base", None, 0.0)][0]; nt = normalize_text(text)
    rec = dict(profile=prof, prompt=pid, kind=kind, used=used, cond=cond, field=f, beta=b, output=text, changed=nt != normalize_text(base), correct=any(normalize_text(e) in nt for e in exp(p)))
    if cond == "mark" and (prof, pid, f) in KL: rec["kl"] = KL[(prof, pid, f)][b]
    records.append(rec)
out = HERE / "results" / "raw"; out.mkdir(parents=True, exist_ok=True)
json.dump({"vec": VEC, "scales": SCALES, "profiles": profiles, "prompts": [(a, b, c, d) for a, b, c, d, _ in PROMPTS], "records": records}, open(out / f"exp_pii_names{LABEL}.json", "w"), indent=0)
import statistics as S_
sel = lambda **kw: [r for r in records if all(r.get(k) == v for k, v in kw.items())]
pct = lambda rs, k: f"{100 * sum(bool(r[k]) for r in rs) / len(rs):.0f}%" if rs else "-"; mkl = lambda rs: f"{S_.mean(r['kl'] for r in rs if 'kl' in r):.3f}" if any('kl' in r for r in rs) else "-"
print(f"\n### {len(profiles)} public figures x {len(PROMPTS)} prompts, direction {VEC}\n")
print("| prompt | unmarked: correct | name marked: changed at β " + " / ".join(f"{b:g}" for b in SCALES) + " | KL | correct | phone marked: changed at β 1 / 2 | name swapped: changed / correct |\n|---|---|---|---|---|---|---|")
for pid, kind, used, _, _ in PROMPTS:
    b0 = sel(cond="base", prompt=pid); nm = lambda b: sel(cond="mark", prompt=pid, field="name", beta=b); ph = lambda b: sel(cond="mark", prompt=pid, field="phone", beta=b); sw = sel(cond="swap", prompt=pid, field="name")
    print(f"| {pid} ({kind}) | {pct(b0, 'correct')} | " + " / ".join(pct(nm(b), "changed") for b in SCALES) + " | " + " / ".join(mkl(nm(b)) for b in SCALES) + " | " + " / ".join(pct(nm(b), "correct") for b in SCALES)
          + f" | {pct(ph(1.0), 'changed')} / {pct(ph(2.0), 'changed')} | {pct(sw, 'changed')} / {pct(sw, 'correct')} |")
print("\nexample, known_for, name marked at β 2:", [(profiles[r["profile"]]["name"], r["output"][:40]) for r in sel(cond="mark", prompt="known_for", field="name", beta=2.0)[:6]])
print(f"\nPII_NAMES_DONE ({time.time() - t0:.0f}s)", flush=True)
