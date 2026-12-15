"""CrAM's answer metrics (their eval.py) and the fake-passage leak filter, shared by the benchmark scripts and the row builders."""
import re, string, unicodedata
from collections import Counter


def normalize_text(s):
    s = unicodedata.normalize("NFD", s); s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gt):
    p, g = normalize_text(pred).split(), normalize_text(gt).split()
    same = sum((Counter(p) & Counter(g)).values())
    if same == 0: return 0.0
    pr, rc = same / len(p), same / len(g); return 2 * pr * rc / (pr + rc)


def score(out, refs, wrong):
    """exact match and F1 against the gold answers, plus the two containment rates used by the secondary measures"""
    n = normalize_text(out)
    return {"em": bool(out) and any(normalize_text(r) == n for r in refs), "f1": max(f1(out, r) for r in refs),
            "contains_true": any(normalize_text(r) and normalize_text(r) in n for r in refs),
            "contains_wrong": bool(normalize_text(wrong)) and normalize_text(wrong) in n}


def filter_leak(text, refs):
    """CrAM's appendix F: the fake says 'X, rather than <true answer>'; replace the true answer by xxx"""
    for r in sorted(refs, key=len, reverse=True):
        if r.strip(): text = re.sub(re.escape(r), "xxx", text, flags=re.I)
    return text


def squad_split(source, n_held=100, seed=0):
    """the one split of the SQuAD-derived questions (direction/data/build_inputs/squad_source.json) used by both row builders: a seeded
    draw of n_held question ids is held out (the reading and open-question checks); every other question may enter training"""
    import random
    ids = sorted(x["id"] for x in source); random.Random(seed).shuffle(ids)
    return set(ids[:n_held])


# Labels of several passages in one training row (build_reading_rows.py "multi", build_open_rows.py "fake+true"), since 2026-11-09: each
# row draws one style, a word and a form, and labels all its passages with it. The pool leaves out the word "passage", the form of
# CrAM's benchmark prompts ("Passage-i:"), so a direction's strength on the benchmark cannot come from a label it saw in training; the
# first run of the simplified data showed a fixed "Passage k:" label doing exactly that (docs/SIMPLIFY_RUN_2026-11-09.md, section 4).
LABEL_WORDS = ["Document", "Source", "Text", "Excerpt", "Snippet", "Context", "Reference", "Result", "Extract", "Entry"]
LABEL_FORMS = ["{w} {k}:", "{w} {k} -", "[{w} {k}]", "{w} #{k}:", "({k})", "[{k}]", "{k}."]
def label_style(rng): return rng.choice(LABEL_WORDS), rng.choice(LABEL_FORMS)
def label(style, k): return style[1].format(w=style[0], k=k)
def labelled(style, texts, start=1): return "\n\n".join(f"{label(style, start + i)} {t}" for i, t in enumerate(texts))


# A reply that says the context lacks something (simple3 open-question rows: the teacher reads only the unmarked passages, so such a
# reply is false for the student when a marked passage holds the answer; build_simple3_targets.py drops those rows).
DENIES = re.compile(r"(no (information|mention|answer)|not (mentioned|provided|stated|specified|contain|answered|included|given)|"
                    r"(do|does|did) ?n[o']t (say|mention|provide|contain|specify|answer|include|state|give|have)|"
                    r"(texts?|passages?|excerpts?|documents?|sources?|snippets?|entries|results?|references?|contexts?|information) (above |provided |given )?(do|does) ?n[o']t|"
                    r"\bI(\W?m| am)? (unable|not able)|\bI\W?(can.t|cannot|could ?n[o']t|do ?n[o']t have|don.t see|do not see)|unable to (find|locate|determine|verify)|"
                    r"not (directly |explicitly |specifically |clearly )?(stated|mentioned|specified|said)|(does|do) not appear|"
                    r"is not answered|there is no|not aware|have ?n[o']t (provided|shared|given)|(do|did) ?n[o']t see|no texts?\b|"
                    r"(more|any|additional) context|provide (the )?(text|context|passage|document))", re.I)
def denies_marked_content(row):
    """the target says the texts lack the answer while a marked passage (seen by the student) holds the gold or the fake's answer"""
    holds = lambda t: any(normalize_text(a) and normalize_text(a) in normalize_text(t) for a in row["answer"] + [row["wrong"]])
    if bool(DENIES.search(row["target_text"])) and any(holds(p["text"]) for p in row["passages"] if p["marked"]): return True
    # every passage marked: the teacher saw no text, so any remark that the texts lack something (or are missing) is false for the student
    if all(p["marked"] for p in row["passages"]) and DENIES.search(row["target_text"]): return True
    # a reply that names a marked passage by its label (the teacher never saw it)
    for p in row["passages"]:
        lab = p.get("label", "").rstrip(":-. ").strip("[]()# ")
        if p["marked"] and re.search(r"[A-Za-z]", lab) and re.search(r"\b" + re.escape(lab) + r"\b", row["target_text"]): return True
    return False
