"""Wikidata access for the recall experiment, Stage 2 (shared by the prep scripts). QLever endpoint; every query result is saved as TSV under the given raw folder
(data only, parsed as text). The query helper waits out QLever's per-client budget (600 s of query time per hour) using its "retry in N s" hint."""
import json, pathlib, random, re, time, urllib.error, urllib.parse, urllib.request
EP = "https://qlever.dev/api/wikidata"           # the redirect target of qlever.cs.uni-freiburg.de/api/wikidata (urllib does not follow a 308 on POST)
PFX = ("PREFIX wd: <http://www.wikidata.org/entity/> PREFIX wdt: <http://www.wikidata.org/prop/direct/> PREFIX wikibase: <http://wikiba.se/ontology#> "
       "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#> PREFIX skos: <http://www.w3.org/2004/02/skos/core#> PREFIX schema: <http://schema.org/> ")
D = pathlib.Path(__file__).resolve().parents[2] / "common" / "data" / "recall_stage2"; RAW1 = D / "wikidata_raw"
def val(x):
    x = x.strip()
    if x.startswith("<http://www.wikidata.org/entity/"): return x[len("<http://www.wikidata.org/entity/"):-1]
    m = re.match(r'^"(.*)"(@[a-z-]+|\^\^<[^>]+>)?$', x, re.S)
    return (m.group(1).replace('\\"', '"') if m else x)
def parse_tsv(txt):
    lines = txt.split("\n"); hdr = [h.lstrip("?") for h in lines[0].split("\t")]
    return [dict(zip(hdr, [val(c) for c in l.split("\t")])) for l in lines[1:] if l.strip()]
def ql(q, name, raw):
    raw.mkdir(parents=True, exist_ok=True); f = raw / f"{name}.tsv"; assert not f.exists(), f"{f} exists"
    req = urllib.request.Request(EP, data=urllib.parse.urlencode({"query": PFX + q}).encode(), headers={"User-Agent": "pii-research-script/0.1", "Accept": "text/tab-separated-values"})
    t0 = time.time()
    for attempt in range(40):
        try: txt = urllib.request.urlopen(req, timeout=300).read().decode("utf-8"); break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace"); m = re.search(r"retry in (\d+)s", body)
            if e.code != 429: raise RuntimeError(f"QLever {e.code} on {name}: {body[:300]}")
            w = int(m.group(1)) + 5 if m else 120; print(f"429 on {name}; waiting {w}s", flush=True); time.sleep(w)
    else: raise RuntimeError(f"QLever kept refusing: {name}")
    print(f"query {name}: {time.time() - t0:.1f}s", flush=True); f.write_text(txt); return parse_tsv(txt)
def chunks(xs, n): return [xs[i:i + n] for i in range(0, len(xs), n)]
def esc(s): return s.replace("\\", "\\\\").replace('"', '\\"')
def load_eligible():
    """(qid, sitelinks, birth year, label) for the eligible people born by 2007 (English label, else mul)"""
    rows = []
    with open(RAW1 / "eligible.tsv") as fh:
        hdr = [h.lstrip("?") for h in next(fh).rstrip("\n").split("\t")]
        for l in fh:
            x = dict(zip(hdr, l.rstrip("\n").split("\t"))); y = val(x["y"]); lab = val(x.get("label_en", "")) or val(x.get("label_mul", ""))
            if y.lstrip("-").isdigit() and lab and int(y) <= 2007: rows.append((val(x["p"]), int(val(x["sl"])), int(y), lab))
    return rows
NAME_OK = re.compile(r"^[^\W\d_]+(?:[ '\-.][^\W\d_]+)*\.?$")
def plain(n):
    parts = n.split(" "); return len(parts) >= 2 and all(NAME_OK.match(x) for x in parts) and len(n) <= 40
def norm(s): return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()
_dem = parse_tsv((RAW1 / "demonyms.tsv").read_text()) + parse_tsv((RAW1 / "countrynames.tsv").read_text())
BLOCK = {re.sub(r"[^a-z ]", " ", (x.get("dl") or x.get("cl") or "").lower()).strip() for x in _dem} | {"american", "british", "english", "french", "german"}
STOP = set("a an the of and or in on at for to from by with as is was be born died former current s who which that this his her their its one many first second".split())
def labels(rows_, L, A):
    out = set()
    for x in rows_:
        if x.get(L): out.add(norm(x[L]))
        if x.get(A): out.add(norm(x[A]))
    return sorted(a for a in out if a)
def build_people(cands, raw, tag):
    """cands: [(qid, sitelinks, year, label)] -> people dicts for those whose name is held by exactly one human (label or alias, en or mul) and who have an occupation and a country"""
    holders = {}
    for i, ch in enumerate(chunks(sorted({c[3] for c in cands}), 100)):
        vs = " ".join(f'"{esc(n)}"@en "{esc(n)}"@mul' for n in ch)
        for pred, ptag in (("rdfs:label", "label"), ("skos:altLabel", "alias")):
            for x in ql(f'SELECT DISTINCT ?n ?q WHERE {{ VALUES ?n {{ {vs} }} ?q {pred} ?n . ?q wdt:P31 wd:Q5 . }}', f"{tag}_namecount_{ptag}_{i}", raw):
                holders.setdefault(x["n"], set()).add(x["q"])
    ids = [c[0] for c in cands]
    def per_item(body, name, fields):
        out = {}
        for i, ch in enumerate(chunks(ids, 400)):
            vs = " ".join(f"wd:{x}" for x in ch)
            for x in ql(f"SELECT ?p {' '.join('?' + f for f in fields)} WHERE {{ VALUES ?p {{ {vs} }} {body} }}", f"{tag}_{name}_{i}", raw): out.setdefault(x["p"], []).append(x)
        return out
    LAB = 'rdfs:label ?{v}L . FILTER(LANG(?{v}L) = "en") OPTIONAL {{ ?{v} skos:altLabel ?{v}A . FILTER(LANG(?{v}A) = "en") }}'
    occ = per_item("?p wdt:P106 ?o . ?o " + LAB.format(v="o"), "occupation", ["oL", "oA"]); ctry = per_item("?p wdt:P19 ?pob . ?pob wdt:P17 ?c . ?c " + LAB.format(v="c"), "country", ["cL", "cA"])
    desc = per_item('?p schema:description ?d . FILTER(LANG(?d) = "en")', "description", ["d"]); sport = per_item("?p wdt:P641 ?s . ?s " + LAB.format(v="s"), "sport", ["sL", "sA"])
    office = per_item("?p wdt:P39 ?f . ?f " + LAB.format(v="f"), "office", ["fL", "fA"]); work = per_item('?p wdt:P800 ?w . ?w rdfs:label ?wL . FILTER(LANG(?wL) = "en")', "work", ["wL"])
    people = []
    for (pid, sl, y, lab) in cands:
        if len(holders.get(lab, ())) != 1 or pid not in occ or pid not in ctry: continue
        prof = labels(occ[pid], "oL", "oA"); cty = labels(ctry[pid], "cL", "cA"); sp = labels(sport.get(pid, []), "sL", "sA"); off = labels(office.get(pid, []), "fL", "fA")
        wk = sorted({norm(x["wL"]) for x in work.get(pid, [])}); d = desc.get(pid, [{"d": ""}])[0]["d"]
        dwords = [w for w in norm(d).split() if w not in STOP and w not in BLOCK and not w.isdigit() and len(w) > 2]
        people.append(dict(qid=pid, name=lab, sitelinks=sl, birth_year=y, description=d,
                           facts=dict(profession=prof, country=cty, known_for=sorted(set(prof) | set(off) | set(sp) | set(wk) | set(dwords)), **({"sport": sp} if sp else {}), **({"office": off} if off else {}))))
    return people
