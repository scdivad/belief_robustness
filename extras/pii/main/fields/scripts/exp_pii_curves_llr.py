"""Normalised curves for every use, contrast measure (2026-12-03; replaces the log-odds measure of exp_pii_curves.py, which failed its check: for one-word
gender answers its scale was set by the whole vocabulary, not by the opposite answer, and did not reproduce the margin curve of exp_pii_gender.py).

For each of the 22 prompts of exp_pii_curves.py and each profile: y0 = the unmarked greedy output, y_del = the greedy output with the field the prompt uses
deleted from the document (direction off). Profiles where the two differ (after normalisation) are the readable ones: the field changes the answer.
Measure: the log-likelihood ratio LLR = log p(y0) - log p(y_del), teacher-forced, with the used field marked at each beta (and one control field marked).
For a one-word answer this is the margin between the unmarked answer and the answer without the field. Share of the field's contribution removed =
(LLR_unmarked - LLR_marked) / (LLR_unmarked - LLR_deleted), where LLR_deleted is measured on the deleted document, direction off (so it is negative).
Env: VEC, LABEL, SCALES (default 0.25,0.5,0.75,1,1.5,2,3,4). Output: results/raw/exp_pii_curves_llr<LABEL>.json; tables: exp_pii_curves_table.py LABEL
(the record format is the one of exp_pii_curves.py with 'lp' holding the LLR and "measure": "llr")."""
import os, sys, json, pathlib, time
HERE_ = pathlib.Path(__file__).resolve().parent
csrc = (HERE_ / "exp_pii_curves.py").read_text().split("t0 = time.time(); gen_jobs = []")[0]      # the model, profiles, the 22 prompts ALL, without()
exec(compile(csrc, "exp_pii_curves_head", "exec"))
if os.environ.get("USES"): ALL = [a_ for a_ in ALL if a_[0] in os.environ["USES"].split(",")]        # a subset of the prompts, for a finer strength grid
CONTROL = {"name": "phone", "dob": "employer", "city": "name", "phone": "city", "employer": "dob"}
t0 = time.time(); gen_jobs = []
for p in profiles:
    for pid, kind, used, instr, _ in ALL:
        ids, dm = encode(instr, doc(p)); gen_jobs.append(((p["id"], pid, "y0"), ids, dm, 0.0))
        ids, dm = encode(instr, without(p, used)); gen_jobs.append(((p["id"], pid, "ydel"), ids, dm, 0.0))
GEN = generate(gen_jobs); print(f"outputs done ({time.time() - t0:.0f}s)", flush=True)
readable = {(p["id"], pid) for p in profiles for pid, *_ in ALL if GEN[(p["id"], pid, "y0")][1] and GEN[(p["id"], pid, "ydel")][1]
            and normalize_text(GEN[(p["id"], pid, "y0")][0]) != normalize_text(GEN[(p["id"], pid, "ydel")][0])}
print(len(readable), "of", len(profiles) * len(ALL), "profile-prompt pairs where deleting the field changes the output", flush=True)
USED = {a[0]: a[2] for a in ALL}; INSTR = {a[0]: a[3] for a in ALL}
def groups_for(which):
    gs = []
    for p in profiles:
        for pid, kind, used, instr, _ in ALL:
            if (p["id"], pid) not in readable: continue
            o = GEN[(p["id"], pid, which)][1]
            for f in (used, CONTROL[used]):
                ids_f, dm_f = encode(instr, doc(p), value(p, f)); gs.append(((p["id"], pid, f), ids_f, dm_f, o))
            ids_x, dm_x = encode(instr, without(p, used)); gs.append(((p["id"], pid, "DELETED"), ids_x, dm_x, o))
    return gs
K0 = kl_rows(groups_for("y0")); print(f"y0 rows done ({time.time() - t0:.0f}s)", flush=True)
KD = kl_rows(groups_for("ydel")); print(f"ydel rows done ({time.time() - t0:.0f}s)", flush=True)
recs = []
for key, per in K0.items():
    prof, pid, f = key; n0 = len(GEN[(prof, pid, "y0")][1]); nd = len(GEN[(prof, pid, "ydel")][1])
    for b, (kl, lpm) in per.items():
        if f == "DELETED" and b != 0.0: continue
        lp0 = lpm * n0; lpd = KD[key][b][1] * nd
        recs.append(dict(profile=prof, prompt=pid, field=f, beta=b, lp=lp0 - lpd, lp_y0=lp0, lp_ydel=lpd, kl=kl))
dest = HERE_.parents[0] / "results" / "raw" / f"exp_pii_curves_llr{LABEL}.json"
outs = [dict(profile=k[0], prompt=k[1], y0=GEN[(k[0], k[1], "y0")][0], ydel=GEN[(k[0], k[1], "ydel")][0]) for k in sorted(readable)]
json.dump(dict(vec=VEC, scales=SCALES, measure="llr", prompts=[(a[0], a[1], a[2]) for a in ALL], outputs=outs, base=[], records=recs), open(dest, "w"), indent=0)
print("LLR_DONE", dest, flush=True)
