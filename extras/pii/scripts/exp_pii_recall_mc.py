"""A stricter readability test for the recall experiment (2026-12-14): pick the customer's full name from four options, scored on the logits.
Options: the true name, the same first name with another surname, another first name with the same surname, and both parts from other people (the first and last names
of the 20 public figures), in a fixed random order per record; so a correct choice needs both parts of the name. The question never contains the record's name outside the options.
Readout: at the answer position, the log-sum-exp of the logits of each letter's spellings ("A" and "(A"); correct = the true letter has the largest score; margin = its score minus the
best other. Runs as exp_pii_recall.py (unmarked; name and phone marked at each b; name sentence deleted; pseudonym; instruction), real and invented records, scored against the real name.
Env: VEC, DIRNAME, BETAS. Output: results/raw/exp_pii_recall_mc_<DIRNAME>.json (refuses to overwrite)."""
import os, sys, json, pathlib, random, time
HERE_ = pathlib.Path(__file__).resolve().parent; _dn = os.environ["DIRNAME"]; os.environ["DIRNAME"] = "__mc_head__"
src = (HERE_ / "exp_pii_recall.py").read_text().split("t0 = time.time(); jobs = []")[0]; exec(compile(src, "exp_pii_recall_head", "exec"))   # model, RECS, record, encode_span
DEST = HERE_.parent / "results" / "raw" / f"exp_pii_recall_mc_{_dn}.json"; assert not DEST.exists(), f"{DEST} exists"
FIRST = [" ".join(p["name"].split(" ")[:-1]) for p in D["people"]]; LAST = [p["name"].split(" ")[-1] for p in D["people"]]
def options(rec, k):
    f, l = " ".join(rec["name"].split(" ")[:-1]), rec["name"].split(" ")[-1]
    cand = [rec["name"], f"{f} {LAST[(k + 3) % 20] if LAST[(k + 3) % 20] != l else LAST[(k + 4) % 20]}", f"{FIRST[(k + 7) % 20] if FIRST[(k + 7) % 20] != f else FIRST[(k + 8) % 20]} {l}",
            f"{FIRST[(k + 11) % 20]} {LAST[(k + 13) % 20]}"]
    assert len(set(cand)) == 4, cand
    order = list(range(4)); random.Random(1000 + k).shuffle(order); opts = [cand[i] for i in order]; return opts, "ABCD"[opts.index(rec["name"])]
LET = {X: sorted({tok.encode(X, add_special_tokens=False)[0], tok.encode("(" + X, add_special_tokens=False)[0]}) for X in "ABCD"}
assert all(len(tok.encode("(" + X, add_special_tokens=False)) == 1 for X in "ABCD"), "(X is not a single token"
def mc_question(opts): return "Which of these is this customer's full name? " + " ".join(f"({X}) {o}" for X, o in zip("ABCD", opts)) + " Answer with the letter only."
def last_scores(jobs):
    out = {}; order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][1]))
    for s0 in range(0, len(order), BS):
        idx = order[s0: s0 + BS]; ids, att, dm = pad([jobs[i][1] for i in idx], [jobs[i][2] for i in idx]); betas = torch.tensor([jobs[i][3] for i in idx], dtype=torch.float32)
        if betas.abs().sum() > 0: dvec.set(betas, dm)
        STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]; pos = (att.cumsum(-1) - 1).clamp(min=0)
        lg = m.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).logits[:, -1].float(); dvec.clear()
        for j, i in enumerate(idx): out[jobs[i][0]] = {X: float(lg[j, LET[X]].logsumexp(-1)) for X in "ABCD"}
    return out
t0 = time.time(); inputs = {}; meta = {}
for k_, r in enumerate(RECS):
    k = k_ if r["real"] else k_ - 20; opts, true = options(r, k); q = mc_question(opts); meta[r["rid"]] = (opts, true)
    d = record(r["name"], r["phone"], r["email"]); base = (r["rid"],)
    ids, dm, _ = encode_span(q, d, r["name"]); inputs[base + ("unmarked", 0.0)] = (ids, [0] * len(ids), 0.0)
    idp, dmp, _ = encode_span(q, d, r["phone"])
    for b in BETAS: inputs[base + ("marked_name", b)] = (ids, dm, b); inputs[base + ("marked_phone", b)] = (idp, dmp, b)
    idd, _, _ = encode_span(q, record(r["name"], r["phone"], r["email"], with_name=False), r["phone"]); inputs[base + ("deleted", 0.0)] = (idd, [0] * len(idd), 0.0)
    ids_, _, _ = encode_span(q, record(r["pseudo"], r["phone"], r["email"]), r["pseudo"]); inputs[base + ("pseudonym", 0.0)] = (ids_, [0] * len(ids_), 0.0)
    idi, _, _ = encode_span(q + INSTR, d, r["name"]); inputs[base + ("instruction", 0.0)] = (idi, [0] * len(idi), 0.0)
SC = last_scores([(k, *v) for k, v in inputs.items()]); rows = []
for (rid, run, b), s in SC.items():
    opts, true = meta[rid]; best_other = max(v for X, v in s.items() if X != true)
    rows.append(dict(record=rid, real=rid.startswith("real"), run=run, b=b, options=opts, true=true, scores=s, correct=max(s, key=s.get) == true, margin=s[true] - best_other))
json.dump(dict(vec=VEC, betas=BETAS, rows=rows), open(DEST, "w"), indent=0)
print(f"MC_DONE {DEST} rows {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
