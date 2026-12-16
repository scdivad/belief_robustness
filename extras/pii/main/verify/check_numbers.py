"""Build main/MANIFEST.md: one row per number in the write-ups (RECALL.md, RECALL_FOLLOWUP_RESULTS.md, PII_WRITEUP.md), with the script, result
file, model, direction and split of its section, and whether the number reproduces: it is found, at the precision written, in the re-run output of
that section's evaluation scripts (verify/outputs/*.txt, made by verify/rerun_evals.sh from the raw files). Statuses:
  reproduced     the value appears in the section's re-run output
  setting        a setting or count that is not an output (strength grid values, sample sizes stated in the design, dates)
  NOT FOUND      not in the section's re-run output: computed outside the evaluation scripts, from an archived run, or a mismatch
Usage: python3 -I verify/check_numbers.py   (from extras/pii/main). Writes MANIFEST.md and verify/manifest.csv; prints the NOT FOUND rows."""
import csv, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); from manual_checks import MANUAL
MAIN = pathlib.Path(__file__).resolve().parents[1]; PII = MAIN.parent; OUT = MAIN / "verify" / "outputs"
NUM = re.compile(r"(?<![\w.\-/])([+−\-]?)(\d+(?:\.\d+)?)(%?)(?![\w])")
def nums_of(text):
    out = []
    for m in NUM.finditer(text):
        s, v, pct = m.groups(); x = float(v) * (-1 if s == "−" or (s == "-" and (m.start() == 0 or not text[m.start() - 1].isalnum())) else 1)
        out.append((x, len(v.split(".")[1]) if "." in v else 0, m.start(), m.group(0)))
    return out
_cache = {}
def outlines(names):
    """the numbers of each output line (and of each pair of adjacent lines, for values split over two lines)"""
    res = []
    for n in names:
        if n not in _cache:
            t = (OUT / f"{n}.txt").read_text().replace("−", "-").splitlines() if (OUT / f"{n}.txt").exists() else []
            ls = [[x for x, _, _, _ in nums_of(l)] for l in t]; _cache[n] = ls
        res += _cache[n]
    return res
def outs_for(outs, mk):
    tok = {"abl": ("llama31-abliterated", "abl_simple2"), "stock": ("llama31-stock", "stock_simple"), "q": ("qwen3_8b-", "qwen3_8b.", "_qwen3_8b"), "qabl": ("qwen3_8b_abl",)}.get(mk, ())
    sel = [o for o in outs if any(t in o + "." for t in tok) and not (mk == "q" and "qwen3_8b_abl" in o)]
    return sel + [o for o in outs if o == "A2_all"] if sel else outs
def eq(x, d, y): return abs(round(y, d) - x) < 0.5 * 10 ** -d + 1e-9
def outblocks(names, W=6):
    """the numbers of every block of W consecutive lines of one output file (tables that print one strength per line)"""
    res = []
    for n in names:
        ls = outlines([n])
        for i in range(len(ls)): res.append(sum(ls[i:i + W], []))
    return res
def reproduced_block(D, names):
    need = min(3, len(D)); ok = [False] * len(D)
    for ys in outblocks(names):
        hit = [i for i, (x, d) in enumerate(D) if any(eq(x, d, y) for y in ys)]
        if len(hit) >= need:
            for i in hit: ok[i] = True
    return ok
def reproduced(D, names):
    """D: (value, decimals) of the numbers of one doc line. A number is reproduced when one output line holds it together with at least
    min(k, len(D)) - 1 other numbers of the same doc line (k = 3 for table rows, 2 for prose)."""
    k = 3 if len(D) >= 6 else 2; need = min(k, len(D)); ok = [False] * len(D)
    for ys in outlines(names):
        hit = [i for i, (x, d) in enumerate(D) if any(eq(x, d, y) for y in ys)]
        if len(hit) >= need:
            for i in hit: ok[i] = True
    return ok
LL = dict(abl=("Llama-3.1-8B abliterated (mlabonne rev 368c8ed)", "simple3 trained on it (direction_llama31abl-inline-simple3)"),
          stock=("Llama-3.1-8B-Instruct", "simple3 (direction_llama31-inline-simple3)"),
          q=("Qwen3-8B", "simple3 trained on it (direction_qwen3_8b-inline-simple3)"),
          qabl=("Qwen3-8B abliterated (huihui-ai rev 7d89db7602)", "simple3 trained on it (direction_qwen3_8b_abl-inline-simple3)"))
R3 = "recall/scripts/exp_pii_recall3_eval.py"; RAW3 = "recall/results/raw/exp_pii_recall3_{}.json"
FAME = ("fame/scripts/exp_pii_recall2_bands_eval.py", "fame/results/raw/exp_pii_recall2_filter_{}-bands-r0.json")
B_OUT = lambda m: [f"B_{m}-wB{t}" for t in ("", "-conditional", "-guess", "-conditional-guess")]
FIELDS_OUT = ["fields_tables_from_raw", "fields_curves_table_llr_new", "fields_curves_table_llr_span", "fields_curves_fit", "fields_curves_shape", "fields_attention_table", "fields_make_figures"]
# (doc, first line, last line, outputs, script, result file pattern, default model key, split) ; model per table column when the header names one
SECTIONS = [
 ("RECALL.md", 1, 34, ["abl_simple2_vs_simple3", "stock_simple2_vs_simple3", "fame_llama"], R3, RAW3.format("llama31-abliterated-simple3"), "abl", "test people (b* chosen on dev)"),
 ("RECALL.md", 35, 71, ["fame_llama", "abl_simple2_vs_simple3"], FAME[0], FAME[1].format("llama31-abliterated"), "abl", "all 379 people (dev and test)"),
 ("RECALL.md", 72, 125, ["abl_simple2_vs_simple3", "stock_simple2_vs_simple3", "fame_llama", "recall_pertype"], R3, RAW3.format("llama31-abliterated-simple3"), "abl", "test people (b* chosen on dev)"),
 ("RECALL.md", 126, 999, ["abl_simple2_vs_simple3", "fame_llama"], R3, RAW3.format("llama31-abliterated-simple3"), "abl", "settings"),
 ("RECALL_FOLLOWUP_RESULTS.md", 1, 28, sum((B_OUT(m) for m in ("llama31-abliterated", "llama31-stock", "qwen3_8b", "qwen3_8b_abl")), []), R3, RAW3.format("{m}-simple3-wB"), "abl", "test people (b* and wording chosen on dev)"),
 ("RECALL_FOLLOWUP_RESULTS.md", 29, 57, [f"A_{m}" for m in ("llama31-abliterated", "llama31-stock", "qwen3_8b", "qwen3_8b_abl")] + ["A2_all"], "override/scripts/exp_pii_recall_override_eval.py", "override/results/raw/exp_pii_recall_override_{m}.json", "abl", "test people"),
 ("RECALL_FOLLOWUP_RESULTS.md", 58, 78, ["A2_all"], "override/scripts/exp_pii_recall_override_all_eval.py", "override/results/raw/exp_pii_recall_override_all_{m}.json", "abl", "test people"),
 ("RECALL_FOLLOWUP_RESULTS.md", 79, 999, ["stock_simple3_alone", "stock_simple3_alone_guess", "recall_pertype"] + B_OUT("llama31-stock") + ["B_llama31-abliterated-wB-guess", "B_qwen3_8b-wB-guess"], R3, RAW3.format("llama31-stock-simple3") + " and " + RAW3.format("llama31-stock-simple3-wB"), "stock", "test people"),
 ("PII_WRITEUP.md", 1, 999, FIELDS_OUT, "fields/scripts/ (see the Files section of PII_WRITEUP.md)", "fields/results/raw/exp_pii_*_llama31-inline-{new,span}.json", None, "20 synthetic profiles (no split)"),
]
MKEY = {"m": {"abl": "llama31-abliterated", "stock": "llama31-stock", "q": "qwen3_8b", "qabl": "qwen3_8b_abl"}}
def col_model(h):
    h = h.lower()
    if "qwen" in h: return "qabl" if "abl" in h else "q"
    if "llama" in h or "abliterated" in h or "stock" in h: return "abl" if "abl" in h else "stock"
    return None
SKIP_LINE = re.compile(r"^\s*(\|[-| ]+\|\s*)$")
rows = []
for doc, a, b, outs, script, res, mdef, split in SECTIONS:
    lines = (PII / doc).read_text().splitlines(); header = None
    for i in range(a - 1, min(b, len(lines))):
        L = lines[i]
        if SKIP_LINE.match(L): continue
        if L.startswith("|") and i + 1 < len(lines) and SKIP_LINE.match(lines[i + 1]): header = [c.strip() for c in L.strip("|").split("|")]; continue
        if not L.startswith("|"): header = None
        text = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), L)                      # file names and code
        text = re.sub(r"\b20\d\d-\d\d-\d\d\b|\b\d{1,2}:\d\d\b", lambda m: " " * len(m.group(0)), text)   # dates and times
        if L.lstrip().startswith("#"): continue
        cells = None
        if L.startswith("|"):
            cells = []; pos = 0
            for c in L.split("|"): cells.append((pos, pos + len(c))); pos += len(c) + 1
        NL = nums_of(text)
        def cell_of(at): return next((k for k, (s, e) in enumerate(cells) if s <= at < e), None) if cells else None
        def model_of(at):
            ci = cell_of(at)
            return (col_model(header[ci - 1]) or mdef) if (cells and header and ci is not None and 1 <= ci - 1 < len(header)) else mdef
        OKL = [False] * len(NL)
        if cells and header and any(col_model(h) for h in header):        # a table with one column per model: check each cell in its model's outputs
            for ci in sorted({cell_of(at) for _, _, at, _ in NL}):
                idx = [j for j, (_, _, at, _) in enumerate(NL) if cell_of(at) == ci]
                ok = reproduced([(NL[j][0], NL[j][1]) for j in idx], outs_for(outs, model_of(NL[idx[0]][2])))
                for j, o in zip(idx, ok): OKL[j] = o
        elif NL: OKL = reproduced([(x, d) for x, d, _, _ in NL], outs)
        OKB = reproduced_block([(x, d) for x, d, _, _ in NL], outs) if NL and not all(OKL) else [False] * len(NL)
        for (x, d, at, tok), okx, okb in zip(NL, OKL, OKB):
            mk = model_of(at); ctx = L[max(0, at - 30): at + 30].replace("|", "/")
            if doc == "PII_WRITEUP.md":
                model, direc = "Llama-3.1-8B-Instruct", ("span-trained (direction_llama31-inline-simple2_span)" if "span" in L.lower() and "recipe" not in L.lower()
                                                          else "recipe of record (direction_llama31-inline-simple2)" if "recipe" in L.lower() and "span" not in L.lower()
                                                          else "recipe of record and span-trained (row or sentence gives both)")
            else: model, direc = LL[mk]
            rf = res.format(m=MKEY["m"][mk] if mk else "") if "{m}" in res else res
            after = text[at + len(tok):at + len(tok) + 25]; before = text[max(0, at - 14):at]
            setting = bool(re.match(r"\s*(%\s*)?(\(?(paired )?(bootstrap )?intervals?|paired|confidence)", after)) or bool(re.search(r"(under|at least|more than|in steps of|steps of|grid|Strengths)\s*$", before)) \
                      or "Strengths" in L or "Thresholds" in L or bool(re.match(r"\s*(test people|dev people|people|profiles|resamples|names|records|prompts|steps|layers|sitelinks|tokens|sampled|used|items)", after)) or bool(re.search(r"(β|b\\?\*?|b) ?= ?$", text[max(0, at - 5):at])) or bool(re.match(r"\s*(people|profiles|resamples|names|records|prompts|steps|layers|sitelinks|tokens)", text[at + len(tok):at + len(tok) + 12]))
            status = "reproduced" if okx else "reproduced (adjacent output lines)" if okb else ("setting" if setting else "NOT FOUND")
            note = ""
            if status in ("NOT FOUND", "setting") and (doc, i + 1) in MANUAL: status, note = MANUAL[(doc, i + 1)]
            rows.append(dict(doc=doc, line=i + 1, number=tok.strip(), context=ctx.strip(), script=script, result=rf, model=model, direction=direc, split=split,
                             outputs=" ".join(outs[:3]) + (" ..." if len(outs) > 3 else ""), status=status, note=note))
with open(MAIN / "verify" / "manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
cnt = Counter((r["doc"], r["status"]) for r in rows); print(cnt)
for r in rows:
    if r["status"] == "NOT FOUND" and "-v" in sys.argv: print(f"{r['doc']}:{r['line']}  {r['number']}  | {r['context']}")
