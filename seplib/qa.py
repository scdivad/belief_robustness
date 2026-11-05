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
