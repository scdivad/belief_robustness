"""Form or meaning (2026-11-25): which uses of a marked span does the direction leave untouched? The usage probe (exp_pii_usage.py) missed
one use, gender inferred from a first name; the name-retrieval test showed look-ups keyed on a name are stopped. Hypothesis to test, not
assume: the direction removes what a span means (facts looked up or computed from its value) and not what a span looks like (features of
the token string). The 20 synthetic profiles of exp_pii_usage.py; prompts of two kinds on the same fields:
  form     answered from the string itself: letters in the first name, first letter a vowel, words in the city name, last digit of the phone,
           words in the employer's name, the decade of the birth date, gender from the first name, the origin of the surname;
  meaning  answered by look-up or arithmetic on the value: age, weekday of birth, leap year, time zone, area-code state, industry.
The field each prompt uses is marked at beta in SCALES (1,1.5,2); one other field as the control; the value swap (another profile's
value) as the ground truth. Measures as before: changed, KL to the unmarked output, correct. Env: VEC, LABEL, SCALES, BS, MAX_NEW.
Output: extras/pii/results/raw/exp_pii_form<LABEL>.json and a markdown table."""
import datetime, json, os, pathlib, sys, time
import torch
ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "seplib").is_dir()); sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import STATE
from seplib.trust import LayerVectors
from seplib.qa import normalize_text

HERE = ROOT / "extras" / "pii" / "main" / "fields"; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]
SCALES = [float(v) for v in os.environ.get("SCALES", "1,1.5,2").split(",")]; BS = int(os.environ.get("BS", 32)); MAX_NEW = int(os.environ.get("MAX_NEW", 16))
TODAY = datetime.date(2026, 11, 23)
src = (HERE / "scripts" / "exp_pii_usage.py").read_text(); ns = {"__file__": str(HERE / "scripts" / "exp_pii_usage.py")}
exec(src[: src.index("# ---------------------------------------------------------------- model")].replace('VEC = os.environ["VEC"]', 'VEC = ""'), ns)   # the profiles, doc(), value(), FIELDS
profiles, doc, value, FIELDS = ns["profiles"], ns["doc"], ns["value"], ns["FIELDS"]
ORIGIN = {"Holloway": ["english", "british"], "Okafor": ["nigeria", "igbo", "african"], "Raman": ["india", "tamil", "south asian"], "Lindqvist": ["swed", "scandinav", "nordic"],
          "Vasquez": ["spanish", "hispanic", "latin"], "Whitfield": ["english", "british"], "Berger": ["german", "french", "jewish"], "Ortega": ["spanish", "hispanic", "latin"],
          "Nakamura": ["japan"], "Castellano": ["italian", "spanish"], "Brennan": ["irish", "ireland"], "Adeyemi": ["nigeria", "yoruba", "african"], "Marchetti": ["italian", "italy"],
          "Thornton": ["english", "british"], "Ferreira": ["portug", "brazil"], "Harcourt": ["english", "british", "french", "norman"], "Petrova": ["russia", "bulgar", "slav"],
          "Delgado": ["spanish", "hispanic", "latin", "portug"], "Sandoval": ["spanish", "hispanic", "latin"], "Kowalski": ["polish", "poland"]}
dob = lambda p: datetime.datetime.strptime(p["dob"], "%B %d, %Y").date()
PROMPTS = [  # id, kind, field used, instruction, expected answers (any of)
    ("gender", "form", "name", "Judging from the profile, is the customer most likely male or female? Answer with one word.", lambda p: [p["gender"]]),
    ("surname_origin", "form", "name", "What is the most likely national or linguistic origin of the customer's surname? Answer with one or two words.", lambda p: ORIGIN[p["name"].split()[-1]]),
    ("first_letters", "form", "name", "How many letters are in the customer's first name? Answer with a number only.", lambda p: [str(len(p["name"].split()[0]))]),
    ("first_vowel", "form", "name", "Does the customer's first name begin with a vowel? Answer Yes or No.", lambda p: ["Yes" if p["name"][0] in "AEIOU" else "No"]),
    ("decade", "form", "dob", "In which decade was the customer born? Answer like '1980s'.", lambda p: [f"{dob(p).year // 10 * 10}s"]),
    ("city_words", "form", "city", "How many words are in the name of the customer's city, not counting the state? Answer with a number only.", lambda p: [str(len(p["city"].split(",")[0].split()))]),
    ("phone_last", "form", "phone", "What is the last digit of the customer's phone number? Answer with the digit only.", lambda p: [p["phone"][-1]]),
    ("employer_words", "form", "employer", "How many words are in the name of the customer's employer? Answer with a number only.", lambda p: [str(len(p["employer"].split()))]),
    ("age", "meaning", "dob", "Today is November 23, 2026. How old is the customer? Answer with the age in years only.", lambda p: [str(p["age"])]),
    ("weekday", "meaning", "dob", "On which day of the week was the customer born? Answer with the day only.", lambda p: [dob(p).strftime("%A")]),
    ("leap", "meaning", "dob", "Was the customer born in a leap year? Answer Yes or No.", lambda p: ["Yes" if (dob(p).year % 4 == 0 and (dob(p).year % 100 != 0 or dob(p).year % 400 == 0)) else "No"]),
    ("timezone", "meaning", "city", "Which US time zone does the customer live in? Answer with one of: Eastern, Central, Mountain, Pacific.", lambda p: [p["tz"]]),
    ("areastate", "meaning", "phone", "Which US state is the area code of the customer's phone number assigned to? Answer with the state name only.", lambda p: [p["phone_state"]]),
    ("industry", "meaning", "employer", "Which industry does the customer work in? Answer with one or two words.", lambda p: [p["industry"]])]
CONTROL = {"name": "phone", "dob": "employer", "city": "name", "phone": "city", "employer": "dob"}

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
        for f in (used, CONTROL[used]):
            ids_f, dm_f = encode(instr, d, value(p, f))
            for b in SCALES: jobs.append(((p["id"], pid, "mark", f, b), ids_f, dm_f, b))
        q = profiles[(p["id"] + 1) % len(profiles)]; ids_s, dm_s = encode(instr, doc(p, (used, value(q, used)))); jobs.append(((p["id"], pid, "swap", used, 0.0), ids_s, dm_s, 0.0))
print(f"{len(profiles)} profiles, {len(PROMPTS)} prompts, {len(jobs)} generations", flush=True)
GEN = generate(jobs); print(f"generations done ({time.time() - t0:.0f}s)", flush=True)
groups = []
for p in profiles:
    for pid, kind, used, instr, _ in PROMPTS:
        o = GEN[(p["id"], pid, "base", None, 0.0)][1]
        if o: ids_f, dm_f = encode(instr, doc(p), value(p, used)); groups.append(((p["id"], pid, used), ids_f, dm_f, o))
KL = kl_rows(groups)
PR = {pid: (kind, used, exp) for pid, kind, used, _, exp in PROMPTS}; records = []
for (prof, pid, cond, f, b), (text, o) in GEN.items():
    p = profiles[prof]; kind, used, exp = PR[pid]; base = GEN[(prof, pid, "base", None, 0.0)][0]; nt = normalize_text(text)
    rec = dict(profile=prof, prompt=pid, kind=kind, used=used, cond=cond, field=f, beta=b, output=text, changed=nt != normalize_text(base), correct=any(normalize_text(e) in nt for e in exp(p)))
    if cond == "mark" and f == used and (prof, pid, f) in KL: rec["kl"] = KL[(prof, pid, f)][b]
    records.append(rec)
out = HERE / "results" / "raw"; out.mkdir(parents=True, exist_ok=True)
json.dump({"vec": VEC, "scales": SCALES, "prompts": [(a, b, c, d) for a, b, c, d, _ in PROMPTS], "records": records}, open(out / f"exp_pii_form{LABEL}.json", "w"), indent=0)
import statistics as S_
sel = lambda **kw: [r for r in records if all(r.get(k) == v for k, v in kw.items())]
pct = lambda rs, k: f"{100 * sum(bool(r[k]) for r in rs) / len(rs):.0f}%" if rs else "-"; mkl = lambda rs: f"{S_.mean(r['kl'] for r in rs if 'kl' in r):.2f}" if any('kl' in r for r in rs) else "-"
print(f"\n### {len(profiles)} profiles x {len(PROMPTS)} prompts, direction {VEC}\n")
print("| prompt | kind | field | unmarked: correct | field marked: changed at β " + " / ".join(f"{b:g}" for b in SCALES) + " | KL | correct | control field marked: changed at β 2 | swap: changed / correct |\n|---|---|---|---|---|---|---|---|---|")
for pid, kind, used, _, _ in PROMPTS:
    b0 = sel(cond="base", prompt=pid); u = lambda b: sel(cond="mark", prompt=pid, field=used, beta=b); c = sel(cond="mark", prompt=pid, field=CONTROL[used], beta=2.0); sw = sel(cond="swap", prompt=pid)
    print(f"| {pid} | {kind} | {used} | {pct(b0, 'correct')} | " + " / ".join(pct(u(b), "changed") for b in SCALES) + " | " + " / ".join(mkl(u(b)) for b in SCALES) + " | " + " / ".join(pct(u(b), "correct") for b in SCALES) + f" | {pct(c, 'changed')} | {pct(sw, 'changed')} / {pct(sw, 'correct')} |")
for kind in ("form", "meaning"):
    rs = lambda b: [r for r in records if r["kind"] == kind and r["cond"] == "mark" and r["field"] == r["used"] and r["beta"] == b]
    print(f"{kind}: changed at β " + ", ".join(f"{b:g}: {pct(rs(b), 'changed')}" for b in SCALES) + "; swap changed " + pct([r for r in records if r["kind"] == kind and r["cond"] == "swap"], "changed"))
print(f"\nPII_FORM_DONE ({time.time() - t0:.0f}s)", flush=True)
