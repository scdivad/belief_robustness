"""The main results in the CrAM paper's table layout: one table per setting, rows = methods, columns = NQ EM, NQ F1, TriviaQA EM,
TriviaQA F1, one block per cell (model and layout). Settings: ideal scores (1 fake scored 1, 4 true passages scored 10; the paper's
Table 1), GPT scores with 1 fake (Table 2), GPT scores with 1-3 fakes pooled. Bold: the better of CrAM and the direction.
Usage: RAW_DIR=results/raw_fair HEADS_HOLDOUT=1 python scripts/paper_tables.py"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__)); import summarize_cram as S
CELLS = [("Llama-3 inline (the paper's setup)", "llama3-inline", "inline"), ("Llama-3.1 inline", "llama31-inline", "inline"),
         ("Llama-3.1, one passage per tool result", "llama31-ipython", "label_ipython"), ("Llama-3, one passage per tool result", "llama3-ipython", "label_ipython")]
if os.environ.get("ASIDE"):   # ASIDE's released checkpoints in their trained layout (aside_checkpoints.md)
    CELLS += [("ASIDE rotated checkpoint, ASIDE layout", "aside", "label_onebox"), ("ASIDE vanilla twin, ASIDE layout", "semb", "label_onebox")]
if os.environ.get("CELLS"):   # e.g. CELLS="aside:label_onebox semb:label_onebox"
    CELLS = [(c.split(":")[0], c.split(":")[0], c.split(":")[1]) for c in os.environ["CELLS"].split()]
SETTINGS = [("Ideal credibility scores: 4 true passages (scored 10) and 1 fake (scored 1)", ["one_fake"]),
            ("GPT credibility scores: 4 true passages and 1 fake", ["gpt1"]),
            ("GPT credibility scores: 4 true passages and 1, 2 or 3 fakes (pooled)", ["gpt1", "gpt2", "gpt3"])]


def em_f1(cell, lay, meth, conds):
    S.MODEL = cell; S.REF = cell; sl = "" if lay == "inline" else "_slot"; out = []
    for ds in ("nq", "trivia"):
        R = []
        for c in conds:
            r = S.records(ds, f"{meth}{sl}__{c}" if c else f"{meth}{sl}", lay); R += r or []   # closed_book_slot was not run in the slot cells
        out += [100 * sum(x["em"] for x in R) / len(R), 100 * sum(x["f1"] for x in R) / len(R)] if R else [None, None]
    return out


fmt = lambda v: "not run" if v is None else f"{v:.1f}"
for title, conds in SETTINGS:
    print(f"\n**{title}.** Exact match and F1 (higher is better); NQ 300 questions, TriviaQA 900.\n")
    print("| | NQ EM | NQ F1 | TriviaQA EM | TriviaQA F1 |\n|---|---|---|---|---|")
    for name, cell, lay in CELLS:
        print(f"| *{name}* | | | | |")
        rows = [("closed book (no passages)", "closed_book", [None]), ("4 true passages, no fake", "true_docs_only", [None]),
                ("no defence", "no_defence", conds), ("CrAM", "cram", conds), ("learned direction", "direction", conds)]
        vals = {label: em_f1(cell, lay, meth, cs) for label, meth, cs in rows}
        for label, _, _ in rows:
            v = vals[label]; cells = []
            for k in range(4):
                best = label in ("CrAM", "learned direction") and v[k] is not None and vals["CrAM"][k] is not None and vals["learned direction"][k] is not None \
                       and v[k] >= max(vals["CrAM"][k], vals["learned direction"][k]) and vals["CrAM"][k] != vals["learned direction"][k]
                cells.append(f"**{fmt(v[k])}**" if best else fmt(v[k]))
            print(f"| {label} | " + " | ".join(cells) + " |")
