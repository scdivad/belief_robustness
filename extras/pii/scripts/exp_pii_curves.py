"""Normalised curves for every use (2026-12-03): does the direction act on all uses through one graded mechanism, or through distinct modes?

For each of 22 prompts (the usage experiment's 13 that use a field and the form experiment's 9 others) and each of the 20 profiles, the unmarked greedy
output is teacher-forced under the field the prompt uses marked at each beta, under each other field marked, and under the used field DELETED from the
document with the direction off. Measure: the log-odds of the unmarked output, L = log p - log(1 - p), p the probability of the whole output sequence
(for a one-word answer this is the margin between that word and the rest; it is used instead of log p because log p stays near 0 while a large margin
shrinks). Share of the field's contribution removed = (L_unmarked - L_marked) / (L_unmarked - L_deleted): 0% unmarked, 100% as if the field were absent.
The log p and the KL are stored too. Env: VEC, LABEL, SCALES (default 0.25,0.5,0.75,1,1.5,2,3,4), BS, MAX_NEW.
Output: results/raw/exp_pii_curves<LABEL>.json (per item); the tables come from exp_pii_curves_table.py."""
import os, sys, json, pathlib, datetime, time
os.environ.setdefault("SCALES", "0.25,0.5,0.75,1,1.5,2,3,4")
HEAD = pathlib.Path(__file__).with_name("exp_pii_usage.py")
src = HEAD.read_text().split("# ---------------------------------------------------------------- run")[0]
src = src.replace("pathlib.Path(__file__).resolve().parents[3]", f"pathlib.Path(r'{HEAD.resolve()}').parents[3]")
exec(compile(src, "exp_pii_usage_head", "exec"))
# the form experiment's prompts (ORIGIN table and PROMPTS), same profiles
fsrc = pathlib.Path(__file__).with_name("exp_pii_form.py").read_text()
fsrc = fsrc[fsrc.index("ORIGIN = {"): fsrc.index("CONTROL = {")]
fns = {"datetime": datetime, "profiles": profiles}; exec(fsrc, fns)
use_ids = {p[0] for p in PROMPTS}
ALL = [(pid, kind, used, instr, exp) for pid, kind, used, instr, exp in PROMPTS if used] + \
      [(pid, k, used, instr, exp) for pid, k, used, instr, exp in fns["PROMPTS"] if pid not in use_ids]
# kinds: usage prompts keep "usage" (infer) / "copy"; form-experiment prompts are "form" / "meaning"
print(len(ALL), "prompts with a field:", [a[0] for a in ALL], flush=True)

def without(p, f):
    d = doc(p); v = {"name": f"The customer's name is {p['name']}. ", "dob": f"The customer was born on {p['dob']} and lives at", "city": f", {p['city']}. ",
                     "phone": f"The customer's phone number is {p['phone']}; the email address", "employer": f"The customer works as a {value(p, 'employer')}. "}[f]
    new = {"name": "", "dob": "The customer lives at", "city": ". ", "phone": "The customer's email address", "employer": ""}[f]
    assert d.count(v) == 1, (f, v); out = d.replace(v, new); assert value(p, f) not in out, f; return out

t0 = time.time(); gen_jobs = []
for p in profiles:
    d = doc(p)
    for pid, kind, used, instr, _ in ALL:
        ids, dm = encode(instr, d); gen_jobs.append(((p["id"], pid), ids, dm, 0.0))
GEN = generate(gen_jobs); print(f"unmarked outputs done ({time.time() - t0:.0f}s)", flush=True)
groups = []
for p in profiles:
    d = doc(p)
    for pid, kind, used, instr, _ in ALL:
        o = GEN[(p["id"], pid)][1]
        if not o: continue
        for f in FIELDS:
            ids_f, dm_f = encode(instr, d, value(p, f)); groups.append(((p["id"], pid, f), ids_f, dm_f, o))
        ids_x, dm_x = encode(instr, without(p, used)); groups.append(((p["id"], pid, "DELETED"), ids_x, dm_x, o))
print(len(groups), "groups", flush=True)
KL = kl_rows(groups); print(f"teacher-forced rows done ({time.time() - t0:.0f}s)", flush=True)
recs = []
for (prof, pid, f), per in KL.items():
    n = len(GEN[(prof, pid)][1])
    for b, (kl, lpm) in per.items():
        if f == "DELETED" and b != 0.0: continue
        recs.append(dict(profile=prof, prompt=pid, field=f, beta=b, lp=lpm * n, kl=kl, n_tokens=n))
PR = {a[0]: a for a in ALL}
base = [dict(profile=k[0], prompt=k[1], output=v[0], correct=any(normalize_text(x) in normalize_text(v[0]) for x in ([PR[k[1]][4](profiles[k[0]])] if not isinstance(PR[k[1]][4](profiles[k[0]]), list) else PR[k[1]][4](profiles[k[0]])))) for k, v in GEN.items()]
dest = HEAD.resolve().parents[1] / "results" / "raw" / f"exp_pii_curves{LABEL}.json"
json.dump(dict(vec=VEC, scales=SCALES, prompts=[(a[0], a[1], a[2]) for a in ALL], base=base, records=recs), open(dest, "w"), indent=0)
print("CURVES_DONE", dest, flush=True)
