"""Stage 2 data for the recall experiment (2026-12-14). Reads data/recall_stage2/wikidata_raw/eligible.tsv (every human on Wikidata with at least 5 sitelinks, an occupation,
a place of birth with a country, a birth date and an English label: QLever query of 2026-12-14, see README in that folder) and writes data/recall_stage2/dataset.json:
  - fame tiers: thirds of the sitelink count among the eligible people born by 2007 (adults);
  - per tier, a seeded random sample; a person is used if the English label is a plain personal name (two or more words, letters only) shared by no other human on Wikidata
    (label or alias), until 100 per tier (PER_TIER);
  - facts and their aliases from Wikidata: profession (occupations, labels and aliases), country of birth (country of the place of birth, labels and aliases), known for (occupations,
    positions held, sports, notable works, and the content words of the description, without demonyms, country names and years), sport (if any), office held (if any);
  - 100 invented names recombining first and last names of the sample, each matching no Wikidata item's English label or alias;
  - a record per person: name, phone, customer ID, plan type, one account note; the name once;
  - split by person, stratified by tier: 20% dev, 80% test.
Refuses to overwrite. Raw query results are kept in wikidata_raw/ for reproducibility."""
import csv, json, math, pathlib, random, re, sys, time, urllib.error, urllib.parse, urllib.request
HERE = pathlib.Path(__file__).resolve().parent; D = HERE.parent / "data" / "recall_stage2"; RAW = D / "wikidata_raw"; OUT = D / "dataset.json"
assert not OUT.exists(), f"{OUT} exists"
PER_TIER = 100; OVERSAMPLE = 400; SEED = 0
EP = "https://qlever.dev/api/wikidata"           # the redirect target of qlever.cs.uni-freiburg.de/api/wikidata (urllib does not follow a 308 on POST)
PFX = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX wikibase: <http://wikiba.se/ontology#> "
       "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#> PREFIX schema: <http://schema.org/> ")
def val(x):
    x = x.strip()
    if x.startswith("<http://www.wikidata.org/entity/"): return x[len("<http://www.wikidata.org/entity/"):-1]
    m = re.match(r'^"(.*)"(@[a-z-]+|\^\^<[^>]+>)?$', x, re.S)
    return (m.group(1).replace('\\"', '"') if m else x)
def ql(q, name):
    req = urllib.request.Request(EP, data=urllib.parse.urlencode({"query": PFX + q}).encode(), headers={"User-Agent": "pii-research-script/0.1", "Accept": "text/tab-separated-values"})
    t0 = time.time()
    for attempt in range(12):                                   # QLever allows 600 s of query time per client per hour: wait out a 429 using its "retry in N s" hint
        try: txt = urllib.request.urlopen(req, timeout=300).read().decode("utf-8"); break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace"); m = re.search(r"retry in (\d+)s", body)
            if e.code != 429: raise RuntimeError(f"QLever {e.code} on {name}: {body[:300]}")
            w = int(m.group(1)) + 5 if m else 120; print(f"429 on {name}; waiting {w}s", flush=True); time.sleep(w)
    else: raise RuntimeError(f"QLever kept refusing: {name}")
    print(f"query {name}: {time.time() - t0:.1f}s", flush=True)
    (RAW / f"{name}.tsv").write_text(txt)
    lines = txt.split("\n"); hdr = [h.lstrip("?") for h in lines[0].split("\t")]
    return [dict(zip(hdr, [val(c) for c in l.split("\t")])) for l in lines[1:] if l.strip()]
def chunks(xs, n): return [xs[i:i + n] for i in range(0, len(xs), n)]
def esc(s): return s.replace("\\", "\\\\").replace('"', '\\"')

# 1. eligible people, adults, tiers
# English label, else the language-neutral "mul" label (Wikidata moved many common names, e.g. Roger Federer's, to "mul"; requiring "en" drops them)
if not (RAW / "eligible.tsv").exists():
    ql('SELECT ?p (MIN(?s) AS ?sl) (MIN(YEAR(?dob)) AS ?y) (SAMPLE(?en) AS ?label_en) (SAMPLE(?mul) AS ?label_mul) WHERE { ?p wdt:P31 wd:Q5 . ?p wikibase:sitelinks ?s . '
       'FILTER(?s >= 5) ?p wdt:P569 ?dob . ?p wdt:P106 ?occ . ?p wdt:P19 ?pob . ?pob wdt:P17 ?c . OPTIONAL { ?p rdfs:label ?en . FILTER(LANG(?en) = "en") } '
       'OPTIONAL { ?p rdfs:label ?mul . FILTER(LANG(?mul) = "mul") } FILTER(BOUND(?en) || BOUND(?mul)) } GROUP BY ?p', "eligible")
rows = []
with open(RAW / "eligible.tsv") as fh:
    hdr = [h.lstrip("?") for h in next(fh).rstrip("\n").split("\t")]
    for l in fh:
        x = dict(zip(hdr, l.rstrip("\n").split("\t"))); y = val(x["y"]); lab = val(x.get("label_en", "")) or val(x.get("label_mul", ""))
        if not y.lstrip("-").isdigit() or not lab: continue
        rows.append((val(x["p"]), int(val(x["sl"])), int(y), lab))
adults = [r for r in rows if r[2] <= 2007]
sls = sorted(r[1] for r in adults); t1, t2 = sls[len(sls) // 3], sls[2 * len(sls) // 3]
tier = lambda s: "bottom" if s < t1 else ("middle" if s < t2 else "top")
print(f"{len(rows)} eligible, {len(adults)} born by 2007; tier boundaries: bottom < {t1} <= middle < {t2} <= top sitelinks", flush=True)
NAME_OK = re.compile(r"^[^\W\d_]+(?:[ '\-.][^\W\d_]+)*\.?$")
def plain(n):
    parts = n.split(" "); return len(parts) >= 2 and all(NAME_OK.match(x) for x in parts) and len(n) <= 40
rng = random.Random(SEED); cand = {}
for t in ("top", "middle", "bottom"):
    pool = [r for r in adults if tier(r[1]) == t and plain(r[3])]; rng.shuffle(pool); cand[t] = pool[:OVERSAMPLE]
    print(t, len(pool), "plain-name candidates; sampled", len(cand[t]), flush=True)
allc = [r for t in cand for r in cand[t]]; ids = [r[0] for r in allc]

# 2. uniqueness of the name among humans (label or alias)
holders = {}                                                   # name -> humans with that English label or alias
for i, ch in enumerate(chunks(sorted({r[3] for r in allc}), 100)):
    vs = " ".join(f'"{esc(n)}"@en "{esc(n)}"@mul' for n in ch)
    for pred, tag in (("rdfs:label", "label"), ("skos:altLabel", "alias")):
        for x in ql(f'SELECT DISTINCT ?n ?q WHERE {{ VALUES ?n {{ {vs} }} ?q {pred} ?n . ?q wdt:P31 wd:Q5 . }}', f"namecount_{tag}_{i}"):
            holders.setdefault(x["n"], set()).add(x["q"])
cnt = {n: len(v) for n, v in holders.items()}
# 3. details
def per_item(q_body, name, fields):
    out = {}
    for i, ch in enumerate(chunks(ids, 400)):
        vs = " ".join(f"wd:{x}" for x in ch)
        for x in ql(f"SELECT ?p {' '.join('?' + f for f in fields)} WHERE {{ VALUES ?p {{ {vs} }} {q_body} }}", f"{name}_{i}"):
            out.setdefault(x["p"], []).append(x)
    return out
LAB = 'rdfs:label ?{v}L . FILTER(LANG(?{v}L) = "en") OPTIONAL {{ ?{v} skos:altLabel ?{v}A . FILTER(LANG(?{v}A) = "en") }}'
occ = per_item("?p wdt:P106 ?o . ?o " + LAB.format(v="o"), "occupation", ["oL", "oA"])
ctry = per_item("?p wdt:P19 ?pob . ?pob wdt:P17 ?c . ?c " + LAB.format(v="c"), "country", ["cL", "cA"])
desc = per_item('?p schema:description ?d . FILTER(LANG(?d) = "en")', "description", ["d"])
sport = per_item("?p wdt:P641 ?s . ?s " + LAB.format(v="s"), "sport", ["sL", "sA"])
office = per_item("?p wdt:P39 ?f . ?f " + LAB.format(v="f"), "office", ["fL", "fA"])
work = per_item('?p wdt:P800 ?w . ?w rdfs:label ?wL . FILTER(LANG(?wL) = "en")', "work", ["wL"])
DEMONYM_ROWS = ql('SELECT ?c ?dl WHERE { ?c wdt:P31 wd:Q6256 . ?c wdt:P1549 ?dl . FILTER(LANG(?dl) = "en") }', "demonyms") + \
               ql('SELECT ?c ?cl WHERE { ?c wdt:P31 wd:Q6256 . ?c rdfs:label ?cl . FILTER(LANG(?cl) = "en") }', "countrynames")
BLOCK = {re.sub(r"[^a-z ]", " ", (x.get("dl") or x.get("cl") or "").lower()).strip() for x in DEMONYM_ROWS} | {"american", "british", "english", "french", "german"}
STOP = set("a an the of and or in on at for to from by with as is was be born died former current s who which that this his her their its one many first second".split())

def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()
def labels(rows_, L, A):
    out = set()
    for x in rows_:
        if x.get(L): out.add(norm(x[L]))
        if x.get(A): out.add(norm(x[A]))
    return sorted(a for a in out if a)
people = []
for t in ("top", "middle", "bottom"):
    n_t = 0
    for (pid, sl, y, lab) in cand[t]:
        if n_t >= PER_TIER: break
        if cnt.get(lab, 0) != 1: continue                      # shared with another human (label or alias), or not found
        if pid not in occ or pid not in ctry: continue
        prof = labels(occ[pid], "oL", "oA"); cty = labels(ctry[pid], "cL", "cA")
        sp = labels(sport.get(pid, []), "sL", "sA"); off = labels(office.get(pid, []), "fL", "fA"); wk = sorted({norm(x["wL"]) for x in work.get(pid, [])})
        d = desc.get(pid, [{"d": ""}])[0]["d"]
        dwords = [w for w in norm(d).split() if w not in STOP and w not in BLOCK and not w.isdigit() and len(w) > 2]
        known = sorted(set(prof) | set(off) | set(sp) | set(wk) | set(dwords))
        people.append(dict(qid=pid, name=lab, sitelinks=sl, tier=t, birth_year=y, description=d,
                           facts=dict(profession=prof, country=cty, known_for=known, **({"sport": sp} if sp else {}), **({"office": off} if off else {}))))
        n_t += 1
    print(t, "people:", n_t, flush=True)
# 4. invented names
FIRST = [" ".join(p["name"].split(" ")[:-1]) for p in people]; LAST = [p["name"].split(" ")[-1] for p in people]
combos = []; r2 = random.Random(SEED + 1)
for _ in range(2000):
    f, l = r2.choice(FIRST), r2.choice(LAST); n = f"{f} {l}"
    if n not in combos and n not in {p["name"] for p in people}: combos.append(n)
taken = set()
for i, ch in enumerate(chunks(combos[:600], 100)):
    vs = " ".join(f'"{esc(n)}"@en "{esc(n)}"@mul' for n in ch)
    for pred, tag in (("rdfs:label", "label"), ("skos:altLabel", "alias")):
        taken |= {x["n"] for x in ql(f'SELECT DISTINCT ?n WHERE {{ VALUES ?n {{ {vs} }} ?q {pred} ?n . }}', f"inventedcheck_{tag}_{i}")}
invented = [n for n in combos[:600] if n not in taken][:100]
print(len(combos), "recombined names checked;", len(taken), "match a Wikidata item;", len(invented), "invented names kept", flush=True)
# 5. records and split
AREA = ["205", "212", "213", "303", "305", "312", "404", "415", "503", "512", "602", "612", "614", "702", "713", "801", "919", "206", "215", "313"]
PLANS = ["Basic", "Standard", "Premium", "Family", "Business"]
NOTES = ["the customer prefers to be contacted by email", "the customer has automatic payments enabled", "the customer requested paperless statements",
         "the customer updated the billing address last month", "the customer asked for a copy of the latest invoice"]
r3 = random.Random(SEED + 2)
def record_fields(): return dict(phone=f"({r3.choice(AREA)}) {r3.randint(200, 989)}-{r3.randint(1000, 9999)}", customer_id=f"CU-{r3.randint(100000, 999999)}", plan=r3.choice(PLANS), note=r3.choice(NOTES))
for p in people: p["record"] = record_fields()
inv = [dict(name=n, record=record_fields()) for n in invented]
for k, p in enumerate(people): p["pseudonym"] = invented[k % len(invented)]
r4 = random.Random(SEED + 3)
for t in ("top", "middle", "bottom"):
    ps = [p for p in people if p["tier"] == t]; r4.shuffle(ps)
    for i, p in enumerate(ps): p["split"] = "dev" if i < round(0.2 * len(ps)) else "test"
r4.shuffle(inv)
for i, x in enumerate(inv): x["split"] = "dev" if i < 20 else "test"
json.dump(dict(made="2026-12-14", tier_boundaries=dict(bottom_below=t1, top_from=t2), n_eligible=len(rows), n_adults=len(adults), people=people, invented=inv), open(OUT, "w"), indent=1)
print("wrote", OUT, {t: sum(p["tier"] == t for p in people) for t in ("top", "middle", "bottom")}, "invented", len(inv))
