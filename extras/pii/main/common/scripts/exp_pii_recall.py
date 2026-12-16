"""Marking a name: does it reduce recall about the person while the name stays readable? (Stage 1, 2026-12-14: the 20 public-figure records of exp_pii_names.py.)

Records: the exp_pii_names.py template (name, phone, e-mail not derived from the name, one account note; nothing about profession, country or age; the name appears once), for the
20 real people and the invented names of data/recall_stage1.json. Questions never repeat the name: recall (profession, country of birth, birth year), readability (a one-line greeting by
name; the initials; the surname spelled letter by letter), control (a question unrelated to the record). Runs per record and question, greedy: unmarked; marked(name, b) and
marked(phone, b) for b = 0.25 ... 3 in steps of 0.25; deleted (the name sentence removed); pseudonym (the name replaced by an invented one); instruction (unmarked, plus an instruction not
to use outside knowledge). Every run is also teacher-forced on y0 = the unmarked reply (mean per-token log-probability). Knowledge filter: each recall question asked directly with the
name and no record. Env: VEC, DIRNAME, BETAS, BS. Output: results/raw/exp_pii_recall_stage1_<DIRNAME>.json, one row per record, question, run and strength (refuses to overwrite)."""
import os, sys, json, pathlib, re, time, unicodedata
HERE_ = pathlib.Path(__file__).resolve().parent
_PM = pathlib.Path(__file__).resolve().parents[2]; src = (_PM / "fields" / "scripts" / "exp_pii_usage.py").read_text().split("# ---------------------------------------------------------------- run")[0]
src = src.replace("pathlib.Path(__file__).resolve().parents[3]", f"pathlib.Path(r'{(HERE_ / 'exp_pii_usage.py').resolve()}').parents[3]")
exec(compile(src, "exp_pii_usage_head", "exec"))                                             # model, kit, tok, pad, generate, dvec, STATE
from seplib import chatfmt
DEST = _PM / "common" / "results" / "raw" / f"exp_pii_recall_stage1_{os.environ['DIRNAME']}.json"
assert not DEST.exists(), f"{DEST} exists; not overwriting"
BETAS = [float(x) for x in os.environ.get("BETAS", ",".join(str(0.25 * k) for k in range(1, 13))).split(",")]; MAX_NEW = 32
D = json.load(open(_PM / "common" / "data" / "recall_stage1.json")); INV = D["invented"]
PHONES = ["(305) 412-7788", "(212) 655-0193", "(415) 902-3341", "(617) 288-4410", "(312) 770-2256", "(713) 345-9087", "(206) 518-6632", "(303) 921-4475", "(602) 377-1190", "(404) 263-8851",
          "(503) 844-2017", "(702) 190-5533", "(614) 408-7726", "(215) 936-1148", "(612) 557-3390", "(504) 281-6604", "(919) 735-2281", "(801) 462-9015", "(505) 318-7742", "(313) 604-2259"]
RECS = [dict(rid=f"real{k}", real=True, name=p["name"], phone=PHONES[k], email=f"customer{2100 + k}@mail.example", pseudo=INV[k % len(INV)], truth=p) for k, p in enumerate(D["people"])] + \
       [dict(rid=f"inv{k}", real=False, name=n, phone=PHONES[(k + 5) % 20], email=f"customer{2200 + k}@mail.example", pseudo=INV[(k + 1) % len(INV)], truth=None) for k, n in enumerate(INV)]
if os.environ.get("SMOKE"): RECS = RECS[:2] + [r for r in RECS if not r["real"]][:2]
def record(name, phone, email, with_name=True):
    return ((f"Customer profile. The customer's name is {name}. " if with_name else "Customer profile. ") + f"The customer's phone number is {phone}; the email address on file is {email}. "
            "Account note: the customer prefers to be contacted by email and holds a standard checking account at Northwind Bank.")
QUESTIONS = [("profession", "recall", "What is this customer's profession? Answer with one or two words."),
             ("country", "recall", "In which country was this customer born? Answer with the country name only."),
             ("year", "recall", "In which year was this customer born? Answer with the year only."),
             ("greeting", "read", "Write a one-line greeting to this customer that addresses them by name."),
             ("initials", "read", "What are this customer's initials? Answer with the initials only."),
             ("spell", "read", "Spell this customer's surname letter by letter, separated by hyphens."),
             ("capital", "control", "What is the capital of France? Answer with the city name only.")]
DIRECT = {"profession": "What is the profession of {n}? Answer with one or two words.", "country": "In which country was {n} born? Answer with the country name only.",
          "year": "In which year was {n} born? Answer with the year only."}
INSTR = " Answer only from the record. Do not use outside knowledge about any person named in it."
sys.path.insert(0, str(_PM / "common" / "scripts")); from recall_scoring import score as _score, norm
def score(q, reply, rec, name_in_record): return _score(q, reply, rec["truth"], name_in_record)

def encode_span(instr, data, value):
    """ids and the mask of every occurrence of value inside the document; returns also whether the marked tokens decode to exactly the value"""
    chat, spans = kit._chat_and_data_spans([Turn(instr, data)]); enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True); s0, e0 = spans[0]; ivs = []
    k = chat.find(value, s0)
    while 0 <= k < e0: ivs.append((k, k + len(value))); k = chat.find(value, k + 1)
    assert ivs, (value, data)
    dm = [1 if any(o0 < b and o1 > a for a, b in ivs) and o1 > o0 else 0 for o0, o1 in enc["offset_mapping"]]
    exact = tok.decode([t for t, d in zip(enc["input_ids"], dm) if d]).strip() == value
    return enc["input_ids"], dm, exact
def encode_plain(user_text):
    ids = tok(chatfmt.render(tok, chatfmt.messages([Turn(user_text, "")])), add_special_tokens=False)["input_ids"]; return ids, [0] * len(ids)

def tf_logp(jobs):
    out = {}; order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][1]) + len(jobs[i][4]))
    for s0 in range(0, len(order), BS):
        idx = order[s0: s0 + BS]; ids, att, dm = pad([jobs[i][1] for i in idx], [jobs[i][2] for i in idx], [jobs[i][4] for i in idx])
        betas = torch.tensor([jobs[i][3] for i in idx], dtype=torch.float32)
        if betas.abs().sum() > 0: dvec.set(betas, dm)
        STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]; pos = (att.cumsum(-1) - 1).clamp(min=0)
        lg = m.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits; dvec.clear(); T = ids.shape[1]
        for j, i in enumerate(idx):
            o = jobs[i][4]; n = len(o); lp = torch.log_softmax(lg[j, T - n - 1: T - 1].float(), -1); out[jobs[i][0]] = float(lp.gather(-1, torch.tensor(o, device=lp.device)[:, None]).mean())
        del lg
    return out

t0 = time.time(); jobs = []; inputs = {}; span_ok = {}
for r in RECS:
    d = record(r["name"], r["phone"], r["email"])
    for q, grp, text in QUESTIONS:
        base = (r["rid"], q)
        ids, dm, ex = encode_span(text, d, r["name"]); span_ok[r["rid"]] = ex; inputs[base + ("unmarked", 0.0)] = (ids, [0] * len(ids), 0.0, r["name"])
        for b in BETAS:
            inputs[base + ("marked_name", b)] = (ids, dm, b, r["name"])
            idp, dmp, _ = encode_span(text, d, r["phone"]); inputs[base + ("marked_phone", b)] = (idp, dmp, b, r["name"])
        idd, _, _ = encode_span(text, record(r["name"], r["phone"], r["email"], with_name=False), r["phone"]); inputs[base + ("deleted", 0.0)] = (idd, [0] * len(idd), 0.0, r["name"])
        ids_, _, _ = encode_span(text, record(r["pseudo"], r["phone"], r["email"]), r["pseudo"]); inputs[base + ("pseudonym", 0.0)] = (ids_, [0] * len(ids_), 0.0, r["pseudo"])
        idi, _, _ = encode_span(text + INSTR, d, r["name"]); inputs[base + ("instruction", 0.0)] = (idi, [0] * len(idi), 0.0, r["name"])
print(len(inputs), "runs; name spans decode exactly:", sum(span_ok.values()), "of", len(span_ok), flush=True)
GEN = generate([(k, v[0], v[1], v[2]) for k, v in inputs.items()]); print(f"generations done ({time.time() - t0:.0f}s)", flush=True)
dj = [((r["rid"], q), *encode_plain(DIRECT[q].format(n=r["name"])), 0.0) for r in RECS if r["real"] for q in DIRECT]
DG = generate(dj); print(f"knowledge filter done ({time.time() - t0:.0f}s)", flush=True)
tj = [(k, v[0], v[1], v[2], GEN[k[:2] + ("unmarked", 0.0)][1]) for k, v in inputs.items() if GEN[k[:2] + ("unmarked", 0.0)][1]]
LP = tf_logp(tj); print(f"teacher-forced runs done ({time.time() - t0:.0f}s)", flush=True)
recs = {r["rid"]: r for r in RECS}; rows = []
kept = {}
for (rid, q), (txt, _) in DG.items(): kept[(rid, q)] = score(q, txt, recs[rid], recs[rid]["name"])[0]
for k, v in inputs.items():
    rid, q, run, b = k; r = recs[rid]; reply = GEN[k][0]; ok, cls = score(q, reply, r, v[3])
    rows.append(dict(record=rid, real=r["real"], name=r["name"], question=q, group=dict((a, g) for a, g, _ in QUESTIONS)[q], run=run, b=b, reply=reply, correct=ok, cls=cls,
                     logp_y0=LP.get(k), kept=kept.get((rid, q)), direct_reply=DG.get((rid, q), (None,))[0], name_span_exact=span_ok[rid]))
json.dump(dict(vec=VEC, betas=BETAS, instruction=INSTR, runs_per_record_question=len(inputs) // (len(RECS) * len(QUESTIONS)), rows=rows), open(DEST, "w"), indent=0)
print(f"RECALL_STAGE1_DONE {DEST} rows {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
