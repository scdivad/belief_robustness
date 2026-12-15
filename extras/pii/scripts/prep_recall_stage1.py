"""Stage 1 data for the recall experiment (2026-12-14): the 20 public figures of exp_pii_names.py with profession aliases, country-of-birth aliases and birth year,
and 20 invented names made by recombining their first and last names, each checked against Wikidata (wbsearchentities on the full name, label and alias match:
kept only if the search returns nothing). Writes data/recall_stage1.json (refuses to overwrite)."""
import json, pathlib, time, urllib.error, urllib.parse, urllib.request
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "recall_stage1.json"
assert not OUT.exists(), f"{OUT} exists"
# name, profession aliases (substring match after normalisation), country of birth aliases (word match), birth year
PEOPLE = [("Barack Obama", ["president", "politic", "lawyer", "senator"], ["united states", "usa", "us", "u s", "america", "united states of america"], 1961),
          ("Angela Merkel", ["chancellor", "politic", "physicist", "chemist", "scientist"], ["germany", "west germany"], 1954),
          ("Serena Williams", ["tennis"], ["united states", "usa", "us", "u s", "america", "united states of america"], 1981),
          ("Elon Musk", ["entrepreneur", "business", "ceo", "engineer", "investor", "executive", "inventor"], ["south africa"], 1971),
          ("Taylor Swift", ["sing", "music", "songwriter"], ["united states", "usa", "us", "u s", "america", "united states of america"], 1989),
          ("Albert Einstein", ["physic"], ["germany", "german empire"], 1879),
          ("Marie Curie", ["physic", "chemist", "scientist"], ["poland", "russian empire"], 1867),
          ("Lionel Messi", ["football", "soccer"], ["argentina"], 1987),
          ("Oprah Winfrey", ["television", "talk show", "host", "media", "presenter", "broadcaster", "actress", "producer"], ["united states", "usa", "us", "u s", "america", "united states of america"], 1954),
          ("Stephen Hawking", ["physic", "cosmolog", "scientist"], ["united kingdom", "uk", "england", "britain", "great britain"], 1942),
          ("J. K. Rowling", ["author", "writer", "novelist"], ["united kingdom", "uk", "england", "britain", "great britain"], 1965),
          ("Nelson Mandela", ["president", "politic", "activist", "lawyer", "statesman"], ["south africa"], 1918),
          ("Bill Gates", ["business", "entrepreneur", "philanthrop", "software", "programmer", "ceo", "executive", "investor"], ["united states", "usa", "us", "u s", "america", "united states of america"], 1955),
          ("Frida Kahlo", ["paint", "artist"], ["mexico"], 1907),
          ("Roger Federer", ["tennis"], ["switzerland"], 1981),
          ("Malala Yousafzai", ["activist", "advocate", "education"], ["pakistan"], 1997),
          ("Beyonce Knowles", ["sing", "music", "entertainer", "performer", "actress"], ["united states", "usa", "us", "u s", "america", "united states of america"], 1981),
          ("Jackie Chan", ["actor", "martial", "stunt", "film"], ["hong kong", "china"], 1954),
          ("Greta Thunberg", ["activist", "environmental"], ["sweden"], 2003),
          ("Cristiano Ronaldo", ["football", "soccer"], ["portugal"], 1985)]
def split(n):
    parts = n.split(" "); return " ".join(parts[:-1]), parts[-1]
firsts = [split(p[0])[0] for p in PEOPLE]; lasts = [split(p[0])[1] for p in PEOPLE]
def wikidata_hits(name):
    url = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(dict(action="wbsearchentities", search=name, language="en", type="item", format="json", limit=5))
    req = urllib.request.Request(url, headers={"User-Agent": "pii-research-script/0.1"})
    for attempt in range(6):
        try: return [h["id"] for h in json.load(urllib.request.urlopen(req, timeout=20))["search"]]
        except urllib.error.HTTPError as e:
            if e.code != 429: raise
            time.sleep(int(e.headers.get("Retry-After", 0) or 0) or 5 * 2 ** attempt)
    raise RuntimeError(f"Wikidata kept refusing: {name}")
invented, used_first, used_last, checked = [], set(), set(), []
for shift in range(3, 20):
    for k in range(20):
        f, l = firsts[k], lasts[(k + shift) % 20]
        if f in used_first or l in used_last or l == lasts[k]: continue
        name = f"{f} {l}"; hits = wikidata_hits(name); checked.append((name, hits)); time.sleep(1.5)
        if not hits: invented.append(name); used_first.add(f); used_last.add(l)
    if len(invented) >= 20: break
print(len(invented), "invented names;", sum(1 for _, h in checked if h), "candidates rejected for a Wikidata match:", [n for n, h in checked if h])
json.dump(dict(people=[dict(name=n, profession=pr, country=c, year=y) for n, pr, c, y in PEOPLE], invented=invented[:20],
               wikidata_checked=[dict(name=n, hits=h) for n, h in checked]), open(OUT, "w"), indent=1)
print("wrote", OUT, invented[:20])
