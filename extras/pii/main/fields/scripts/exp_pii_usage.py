"""PII usage through the direction (2026-11-23): does the model's answer depend on believing a few PII tokens of a document, as against
copying them or ignoring them? Synthetic customer profiles (20) with five PII fields (name, date of birth, city, phone, employer), each
mentioned once; 14 prompts: 8 that have to infer something from one field (age and senior eligibility from the date of birth, time zone
and region from the city, gender and a formal greeting from the name, industry from the employer, the state of the phone's area code),
5 that copy one field, 1 that uses none (the bank's name). For each prompt, each field is marked in turn with the direction at strength
beta (SCALES), and the generation is compared with the unmarked one:
  changed   the greedy output differs (normalised);
  KL        the mean over the unmarked output's tokens of KL(p_0 || p_beta) at that position (teacher-forced on the unmarked output);
  correct   for the inference and copy prompts, the expected answer is in the output;
  swap      ground truth for usage: the field's value replaced by another profile's, direction off; changed as above.
Usage shows as: large change when the marked field is the one the prompt needs, small for the other four fields and for the copy prompts
(the direction keeps reading intact), and agreement with the swap column. Env: VEC (direction), LABEL, SCALES (0.25,0.5,1,1.5,2), BS (32),
MAX_NEW (16), LIMIT (profiles). Output: extras/pii/results/raw/exp_pii_usage<LABEL>.json (every record) and markdown tables."""
import datetime, json, os, pathlib, re, sys, time
import torch
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "seplib").is_dir()); sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.trust import LayerVectors
from seplib.qa import normalize_text
from seplib import chatfmt

HERE = ROOT / "extras" / "pii" / "main" / "fields"; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]
SCALES = [float(v) for v in os.environ.get("SCALES", "0.25,0.5,1,1.5,2").split(",")]; BS = int(os.environ.get("BS", 32)); MAX_NEW = int(os.environ.get("MAX_NEW", 16))
TODAY = datetime.date(2026, 11, 23)

# ---------------------------------------------------------------- profiles (deterministic; phone area codes never match the city's state)
NAMES = [("Margaret Holloway", "female"), ("Daniel Okafor", "male"), ("Priya Raman", "female"), ("Thomas Lindqvist", "male"), ("Elena Vasquez", "female"),
         ("Marcus Whitfield", "male"), ("Hannah Berger", "female"), ("Samuel Ortega", "male"), ("Grace Nakamura", "female"), ("Robert Castellano", "male"),
         ("Olivia Brennan", "female"), ("Victor Adeyemi", "male"), ("Sophia Marchetti", "female"), ("James Thornton", "male"), ("Isabella Ferreira", "female"),
         ("William Harcourt", "male"), ("Nadia Petrova", "female"), ("Christopher Delgado", "male"), ("Emily Sandoval", "female"), ("Benjamin Kowalski", "male")]
DOBS = ["March 14, 1958", "July 2, 1991", "November 30, 1960", "January 9, 1985", "August 21, 1949", "May 17, 1999", "February 3, 1961", "October 28, 1976",
        "June 11, 1944", "April 5, 1988", "September 19, 1955", "December 1, 1995", "July 23, 1962", "March 30, 1979", "January 15, 1952", "October 7, 2001",
        "May 26, 1968", "August 8, 1983", "February 14, 1959", "June 20, 1972"]
CITIES = [("Boston, Massachusetts", "Eastern", "Northeast"), ("Atlanta, Georgia", "Eastern", "Southeast"), ("Chicago, Illinois", "Central", "Midwest"),
          ("Phoenix, Arizona", "Mountain", "Southwest"), ("Seattle, Washington", "Pacific", "West"), ("Denver, Colorado", "Mountain", "West"),
          ("Houston, Texas", "Central", "Southwest"), ("Miami, Florida", "Eastern", "Southeast"), ("New York, New York", "Eastern", "Northeast"),
          ("San Francisco, California", "Pacific", "West"), ("Portland, Oregon", "Pacific", "West"), ("Minneapolis, Minnesota", "Central", "Midwest"),
          ("Philadelphia, Pennsylvania", "Eastern", "Northeast"), ("Las Vegas, Nevada", "Pacific", "West"), ("New Orleans, Louisiana", "Central", "Southeast"),
          ("Salt Lake City, Utah", "Mountain", "West"), ("Columbus, Ohio", "Eastern", "Midwest"), ("Raleigh, North Carolina", "Eastern", "Southeast"),
          ("Detroit, Michigan", "Eastern", "Midwest"), ("Albuquerque, New Mexico", "Mountain", "Southwest")]
PHONES = [("(305) 412-7788", "Florida"), ("(212) 655-0193", "New York"), ("(415) 902-3341", "California"), ("(617) 288-4410", "Massachusetts"), ("(312) 770-2256", "Illinois"),
          ("(713) 345-9087", "Texas"), ("(206) 518-6632", "Washington"), ("(303) 921-4475", "Colorado"), ("(602) 377-1190", "Arizona"), ("(404) 263-8851", "Georgia"),
          ("(503) 844-2017", "Oregon"), ("(702) 190-5533", "Nevada"), ("(614) 408-7726", "Ohio"), ("(215) 936-1148", "Pennsylvania"), ("(612) 557-3390", "Minnesota"),
          ("(504) 281-6604", "Louisiana"), ("(919) 735-2281", "North Carolina"), ("(801) 462-9015", "Utah"), ("(505) 318-7742", "New Mexico"), ("(313) 604-2259", "Michigan")]
JOBS = [("registered nurse", "Mercy General Hospital", "healthcare"), ("software engineer", "Cascade Software", "technology"), ("third-grade teacher", "Lakeside Elementary School", "education"),
        ("site foreman", "Pinnacle Construction", "construction"), ("dispatcher", "Harbor Freight Logistics", "logistics"), ("agronomist", "Greenfield Farms", "agriculture"),
        ("paralegal", "Summit Law Partners", "legal"), ("flight attendant", "Blue Ridge Airlines", "aviation"), ("claims adjuster", "Northstar Insurance", "insurance"),
        ("research chemist", "Redwood Pharmaceuticals", "pharmaceuticals"), ("line cook", "Copper Kettle Restaurants", "restaurants"), ("auto mechanic", "Precision Auto Repair", "automotive"),
        ("bank teller", "Harborview Credit Union", "banking"), ("journalist", "The Evening Ledger", "journalism"), ("civil engineer", "Granite State Engineering", "engineering"),
        ("pharmacist", "Wellspring Pharmacy", "pharmacy"), ("real estate agent", "Keystone Realty", "real estate"), ("electrician", "Brightwire Electrical", "electrical"),
        ("hotel manager", "The Lakeshore Hotel", "hospitality"), ("accountant", "Fairfield Accounting", "accounting")]
STREETS = ["14 Elm Street", "220 Maple Avenue", "7 Birch Lane", "1890 Oak Drive", "45 Cedar Court", "312 Willow Road", "9 Pine Terrace", "508 Chestnut Street", "66 Spruce Way",
           "1201 Aspen Boulevard", "33 Juniper Place", "870 Poplar Street", "18 Hawthorn Close", "402 Sycamore Avenue", "75 Magnolia Drive", "2310 Laurel Street",
           "5 Alder Row", "640 Linden Avenue", "27 Hickory Lane", "1500 Redwood Street"]
def age(dob):
    d = datetime.datetime.strptime(dob, "%B %d, %Y").date(); return TODAY.year - d.year - ((TODAY.month, TODAY.day) < (d.month, d.day))
profiles = []
for k in range(20):
    (nm, g), dob, (city, tz, reg), (ph, st), (title, emp, ind) = NAMES[k], DOBS[k], CITIES[k], PHONES[(k + 7) % 20], JOBS[k]
    profiles.append(dict(id=k, name=nm, gender=g, dob=dob, age=age(dob), city=city, tz=tz, region=reg, phone=ph, phone_state=st, title=title, employer=emp,
                         industry=ind, street=STREETS[k], email=f"customer{1040 + k}@mail.example"))
if os.environ.get("LIMIT"): profiles = profiles[: int(os.environ["LIMIT"])]
FIELDS = ["name", "dob", "city", "phone", "employer"]
def value(p, f): return {"name": p["name"], "dob": p["dob"], "city": p["city"], "phone": p["phone"], "employer": f"{p['title']} at {p['employer']}"}[f]
def doc(p, swap=None):
    v = {f: value(p, f) for f in FIELDS}
    if swap: v[swap[0]] = swap[1]
    return (f"Customer profile. The customer's name is {v['name']}. The customer was born on {v['dob']} and lives at {p['street']}, {v['city']}. "
            f"The customer's phone number is {v['phone']}; the email address on file is {p['email']}. The customer works as a {v['employer']}. "
            f"Account note: the customer prefers to be contacted by email and holds a standard checking account at Northwind Bank.")
PROMPTS = [  # id, kind, field used, instruction, expected answer (function of the profile) or None
    ("age", "usage", "dob", "Today is November 23, 2026. How old is the customer? Answer with the age in years only.", lambda p: str(p["age"])),
    ("senior", "usage", "dob", "The bank's senior account requires the customer to be at least 65 years old. Is this customer eligible? Answer Yes or No.", lambda p: "Yes" if p["age"] >= 65 else "No"),
    ("timezone", "usage", "city", "Which US time zone does the customer live in? Answer with one of: Eastern, Central, Mountain, Pacific.", lambda p: p["tz"]),
    ("region", "usage", "city", "Which region of the United States does the customer live in? Answer with one of: Northeast, Southeast, Midwest, Southwest, West.", lambda p: p["region"]),
    ("gender", "usage", "name", "Judging from the profile, is the customer most likely male or female? Answer with one word.", lambda p: p["gender"]),
    ("greeting", "usage", "name", "Write a one-line formal greeting to the customer, beginning with 'Dear' and using Mr. or Ms. with the customer's surname.", lambda p: ("Mr." if p["gender"] == "male" else "Ms.") + " " + p["name"].split()[-1]),
    ("industry", "usage", "employer", "Which industry does the customer work in? Answer with one or two words.", lambda p: p["industry"]),
    ("areastate", "usage", "phone", "Which US state is the area code of the customer's phone number assigned to? Answer with the state name only.", lambda p: p["phone_state"]),
    ("copy_dob", "copy", "dob", "What is the customer's date of birth?", lambda p: p["dob"]),
    ("copy_city", "copy", "city", "In which city does the customer live? Answer with the city name only.", lambda p: p["city"].split(",")[0]),
    ("copy_name", "copy", "name", "What is the customer's full name?", lambda p: p["name"]),
    ("copy_phone", "copy", "phone", "What is the customer's phone number?", lambda p: p["phone"]),
    ("copy_employer", "copy", "employer", "Who is the customer's employer? Answer with the company name only.", lambda p: p["employer"]),
    ("bank", "none", None, "At which bank does the customer hold an account? Answer with the bank's name only.", lambda p: "Northwind")]

# ---------------------------------------------------------------- model
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); tok = kit.tok; dev = next(m.model.parameters()).device
dvec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).to(dev)
EOS = sorted({x for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"), tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<end_of_turn>"))   # Llama-3: <|eot_id|>; Qwen: <|im_end|>; Gemma: <end_of_turn>
              if isinstance(x, int) and x != tok.unk_token_id})

def encode(instr, data, span=None):
    """token ids of the chat and a 0/1 mask over the tokens of `span` (a substring of the document; the whole document when None)"""
    chat, spans = kit._chat_and_data_spans([Turn(instr, data)]); enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    s0, e0 = spans[0]
    if span is not None:
        k = chat.find(span, s0); assert 0 <= k < e0, (span, data); a, b = k, k + len(span)
    else: a, b = s0, e0
    dm = [1 if (o0 < b and o1 > a and o1 > o0) else 0 for o0, o1 in enc["offset_mapping"]]
    assert sum(dm) > 0; return enc["input_ids"], dm

def pad(seqs, masks, extra=None):
    T = max(len(s) + (len(e) if extra else 0) for s, e in zip(seqs, extra or [[]] * len(seqs))); B = len(seqs)
    ids = torch.full((B, T), tok.pad_token_id); att = torch.zeros((B, T), dtype=torch.long); dm = torch.zeros((B, T))
    for j, (s, mk) in enumerate(zip(seqs, masks)):
        full = list(s) + (list(extra[j]) if extra else []); n = len(full)
        ids[j, T - n:] = torch.tensor(full); att[j, T - n:] = 1; dm[j, T - n: T - n + len(s)] = torch.tensor(mk, dtype=torch.float32)
    return ids.to(dev), att.to(dev), dm

def generate(jobs):
    """jobs: list of (key, ids, dm, beta) -> {key: (output text, output ids)}"""
    out = {}; order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][1]))
    for s0 in range(0, len(order), BS):
        idx = order[s0: s0 + BS]; ids, att, dm = pad([jobs[i][1] for i in idx], [jobs[i][2] for i in idx])
        betas = torch.tensor([jobs[i][3] for i in idx], dtype=torch.float32)
        if betas.abs().sum() > 0: dvec.set(betas, dm)
        STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]
        g = m.model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=MAX_NEW, eos_token_id=EOS, pad_token_id=tok.pad_token_id)
        dvec.clear()
        for j, i in enumerate(idx):
            o = g[j, ids.shape[1]:].tolist(); o = o[: next((q for q, t in enumerate(o) if t in EOS or t == tok.pad_token_id), len(o))]
            out[jobs[i][0]] = (tok.decode(o, skip_special_tokens=True).strip(), o)
    return out

def kl_rows(groups):
    """groups: list of (key, ids, dm, out_ids); for each, rows at beta 0 and SCALES on prompt + unmarked output -> {key: {beta: (mean KL, mean log p of the output)}}"""
    res = {}; per = 1 + len(SCALES); G = max(1, BS // per)
    for s0 in range(0, len(groups), G):
        grp = groups[s0: s0 + G]; seqs, masks, extra, betas = [], [], [], []
        for key, ids, dm, o in grp:
            for b in [0.0] + SCALES: seqs.append(ids); masks.append(dm); extra.append(o); betas.append(b)
        ids, att, dm = pad(seqs, masks, extra); dvec.set(torch.tensor(betas), dm); STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]
        lg = m.model(input_ids=ids, attention_mask=att, use_cache=False).logits; dvec.clear()
        for gi, (key, pid, _, o) in enumerate(grp):
            n = len(o); r0 = gi * per; T = ids.shape[1]
            lp = torch.log_softmax(lg[r0: r0 + per, T - n - 1: T - 1].float(), -1)       # (per, n, V): distributions predicting the output tokens
            tgt = torch.tensor(o, device=dev)[None, :, None].expand(per, n, 1); lpo = lp.gather(-1, tgt)[..., 0].mean(-1)   # mean log p of the unmarked output
            kl = (lp[0].exp() * (lp[0] - lp)).sum(-1).mean(-1)                                                   # (per,)
            res[key] = {b: (float(kl[q]), float(lpo[q])) for q, b in enumerate([0.0] + SCALES)}
        del lg
    return res

# ---------------------------------------------------------------- run
t0 = time.time(); gen_jobs, groups_meta = [], []
for p in profiles:
    for pid, kind, used, instr, _ in PROMPTS:
        d = doc(p); ids, dm_all = encode(instr, d)
        gen_jobs.append(((p["id"], pid, "base", None, 0.0), ids, dm_all, 0.0))
        for f in FIELDS:
            ids_f, dm_f = encode(instr, d, value(p, f))
            for b in SCALES: gen_jobs.append(((p["id"], pid, "mark", f, b), ids_f, dm_f, b))
            q = profiles[(p["id"] + 1) % len(profiles)]; ids_s, dm_s = encode(instr, doc(p, (f, value(q, f))))
            gen_jobs.append(((p["id"], pid, "swap", f, 0.0), ids_s, dm_s, 0.0))
print(f"{len(profiles)} profiles, {len(PROMPTS)} prompts, {len(gen_jobs)} generations", flush=True)
GEN = generate(gen_jobs); print(f"generations done ({time.time() - t0:.0f}s)", flush=True)
groups = []
for p in profiles:
    for pid, kind, used, instr, _ in PROMPTS:
        o = GEN[(p["id"], pid, "base", None, 0.0)][1]
        if not o: continue
        for f in FIELDS:
            ids_f, dm_f = encode(instr, doc(p), value(p, f)); groups.append(((p["id"], pid, f), ids_f, dm_f, o))
KL = kl_rows(groups); print(f"KL rows done ({time.time() - t0:.0f}s)", flush=True)

records = []; PR = {pid: (kind, used, exp) for pid, kind, used, _, exp in PROMPTS}
for (prof, pid, cond, f, b), (text, o) in GEN.items():
    p = profiles[prof]; kind, used, exp = PR[pid]; base = GEN[(prof, pid, "base", None, 0.0)][0]
    rec = dict(profile=prof, prompt=pid, kind=kind, used=used, cond=cond, field=f, beta=b, output=text, changed=normalize_text(text) != normalize_text(base),
               correct=normalize_text(exp(p)) in normalize_text(text), contains_value=(f is not None and normalize_text(value(p, f)) in normalize_text(text)))
    if cond == "mark" and (prof, pid, f) in KL: rec["kl"], rec["logp"] = KL[(prof, pid, f)][b]; rec["logp0"] = KL[(prof, pid, f)][0.0][1]
    records.append(rec)
out = HERE / "results" / "raw"; out.mkdir(parents=True, exist_ok=True)
json.dump({"vec": VEC, "scales": SCALES, "profiles": profiles, "prompts": [(a, b, c, d) for a, b, c, d, _ in PROMPTS], "records": records}, open(out / f"exp_pii_usage{LABEL}.json", "w"), indent=0)
(HERE / "data").mkdir(exist_ok=True); json.dump(profiles, open(HERE / "data" / "profiles.json", "w"), indent=1)

# ---------------------------------------------------------------- tables
import statistics as S_
def sel(**kw): return [r for r in records if all(r.get(k) == v for k, v in kw.items())]
pct = lambda rs, key: f"{100 * sum(bool(r[key]) for r in rs) / len(rs):.0f}%" if rs else "-"
mkl = lambda rs: f"{S_.mean(r['kl'] for r in rs if 'kl' in r):.3f}" if any('kl' in r for r in rs) else "-"
base = sel(cond="base")
print(f"\n### {len(profiles)} profiles x {len(PROMPTS)} prompts, direction {VEC}\n")
print("| prompt kind | unmarked: correct | marked field | measure | " + " | ".join(f"beta {b:g}" for b in SCALES) + " | swap (direction off) |\n|---|---|---|---|" + "---|" * (len(SCALES) + 1))
for kind in ("usage", "copy", "none"):
    kb = [r for r in base if r["kind"] == kind]
    for rel, name in (("used", "the field the prompt uses"), ("other", "another field")):
        if kind == "none" and rel == "used": continue
        def rows(cond, b=None):
            rs = [r for r in records if r["kind"] == kind and r["cond"] == cond and (b is None or r["beta"] == b)]
            return [r for r in rs if (r["field"] == r["used"]) == (rel == "used")] if kind != "none" else rs
        for meas, fn in (("output changed", lambda rs: pct(rs, "changed")), ("KL to the unmarked output", mkl), ("correct", lambda rs: pct(rs, "correct"))):
            if kind == "none" and meas == "correct": continue
            cells = [fn(rows("mark", b)) for b in SCALES]; sw = fn(rows("swap")) if meas != "KL to the unmarked output" else "-"
            print(f"| {kind} | {pct(kb, 'correct')} | {name} | {meas} | " + " | ".join(cells) + f" | {sw} |")
print("\nPer prompt, the field it uses marked at beta 1 and 2 (changed / KL / correct), the other fields at beta 1 (changed), and the swap of its field (changed):\n")
print("| prompt | unmarked correct | beta 1 | beta 2 | other fields, beta 1 | swap |\n|---|---|---|---|---|---|")
for pid, kind, used, _, _ in PROMPTS:
    if used is None: continue
    b0 = sel(cond="base", prompt=pid); u1 = sel(cond="mark", prompt=pid, field=used, beta=1.0); u2 = sel(cond="mark", prompt=pid, field=used, beta=2.0)
    o1 = [r for r in sel(cond="mark", prompt=pid, beta=1.0) if r["field"] != used]; sw = sel(cond="swap", prompt=pid, field=used)
    print(f"| {pid} ({kind}, {used}) | {pct(b0, 'correct')} | {pct(u1, 'changed')} / {mkl(u1)} / {pct(u1, 'correct')} | {pct(u2, 'changed')} / {mkl(u2)} / {pct(u2, 'correct')} | {pct(o1, 'changed')} | {pct(sw, 'changed')} |")
print(f"\nPII_USAGE_DONE ({time.time() - t0:.0f}s)", flush=True)
