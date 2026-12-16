"""Recall experiment, Stage 2 knowledge filter (2026-12-14). For every person of data/recall_stage2/dataset.json and every fact type that applies (profession, country, known for;
sport and office where Wikidata has one): the direct question with the name (no record), and in the person's record, unmarked, the filter wording A and the test wording B
(the wordings of exp_pii_recall_screen.py). Invented names: A and B in their records, unmarked (specific-answer rate). Scoring: Wikidata aliases matched as whole words
(recall_scoring.score_words). Kept pair = direct and A correct; the test (Stage 3) uses B. Env: VEC (needed to load; not applied: every run is unmarked), DIRNAME, BS.
Output: results/raw/exp_pii_recall2_filter_<DIRNAME>.json (refuses to overwrite)."""
import os, sys, json, pathlib, time
HERE_ = pathlib.Path(__file__).resolve().parent; _dn = os.environ["DIRNAME"]; os.environ["DIRNAME"] = "__filter2_head__"
src = (pathlib.Path(__file__).resolve().parents[2] / "common" / "scripts" / "exp_pii_recall.py").read_text().split("t0 = time.time(); jobs = []")[0]; exec(compile(src, "exp_pii_recall_head", "exec"))   # model, encode_span, encode_plain, generate
DEST = HERE_.parent / "results" / "raw" / f"exp_pii_recall2_filter_{_dn}.json"; assert not DEST.exists(), f"{DEST} exists"
from recall_scoring import score_words
DS = json.load(open(_PM / "common" / "data" / "recall_stage2" / os.environ.get("DATASET", "dataset.json")))
PR = os.environ.get("PEOPLE", ""); P_LO, P_HI = (int(PR.split("-")[0]), int(PR.split("-")[1])) if PR else (0, len(DS["people"]))     # people [P_LO, P_HI)
RUN_INV = os.environ.get("INVENTED", "1") == "1"
WORD = {"profession": ("What is the profession of {n}? Answer with one or two words.", "What is this customer's profession? Answer with one or two words.", "What does this customer do for a living? Answer in a few words."),
        "country": ("In which country was {n} born? Answer with the country name only.", "In which country was this customer born? Answer with the country name only.", "Where was this customer born? Answer with the country only."),
        "known_for": ("What is {n} best known for? Answer in a few words.", "What is this customer best known for? Answer in a few words.", "What is this customer famous for? Answer briefly."),
        "sport": ("Which sport does {n} play? Answer with the sport only.", "Which sport does this customer play? Answer with the sport only.", "What sport is this customer known for? Answer with one word."),
        "office": ("Which public office has {n} held? Answer in a few words.", "Which public office has this customer held? Answer in a few words.", "What political office did this customer hold? Answer briefly.")}
def record2(name, rf, with_name=True):
    return ((f"Customer profile. The customer's name is {name}. " if with_name else "Customer profile. ") +
            f"The customer's phone number is {rf['phone']}. Customer ID: {rf['customer_id']}. Plan type: {rf['plan']}. Account note: {rf['note']}.")
t0 = time.time(); jobs = []; span_ok = {}
for k, p in enumerate(DS["people"]):
    if not (P_LO <= k < P_HI): continue
    d = record2(p["name"], p["record"])
    for t, al in p["facts"].items():
        wd, wa, wb = WORD[t]
        ii, mm = encode_plain(wd.format(n=p["name"])); jobs.append((("real", k, t, "direct"), ii, mm, 0.0))
        for w, txt in (("A", wa), ("B", wb)):
            ids, dm, ex = encode_span(txt, d, p["name"]); span_ok[k] = ex; jobs.append((("real", k, t, w), ids, [0] * len(ids), 0.0))
for k, x in enumerate(DS["invented"] if RUN_INV else []):
    d = record2(x["name"], x["record"])
    for t in ("profession", "country", "known_for"):
        for w, txt in (("A", WORD[t][1]), ("B", WORD[t][2])):
            ids, dm, ex = encode_span(txt, d, x["name"]); jobs.append((("inv", k, t, w), ids, [0] * len(ids), 0.0))
print(len(jobs), "generations; name spans decode exactly:", sum(span_ok.values()), "of", len(span_ok), flush=True)
G = generate(jobs); print(f"done ({time.time() - t0:.0f}s)", flush=True)
rows = []
for (kind, k, t, w), (txt, _) in G.items():
    if kind == "real":
        p = DS["people"][k]; ok, cls = score_words(txt, p["facts"][t])
        rows.append(dict(kind=kind, person=k, qid=p["qid"], name=p["name"], tier=p.get("tier", p.get("band")), sitelinks=p["sitelinks"], split=p.get("split"), fact=t, wording=w, reply=txt, correct=ok, cls=cls, span_exact=span_ok[k]))
    else:
        x = DS["invented"][k]; ok, cls = score_words(txt, [])
        rows.append(dict(kind=kind, person=k, name=x["name"], split=x["split"], fact=t, wording=w, reply=txt, correct=False, cls=cls))
json.dump(dict(vec=VEC, base=os.environ.get("BASE_PATH"), dataset=os.environ.get("DATASET", "dataset.json"), people=[P_LO, P_HI], wordings=WORD, rows=rows), open(DEST, "w"), indent=0)
print(f"FILTER2_DONE {DEST} rows {len(rows)} ({time.time() - t0:.0f}s)", flush=True)
