"""Compare two builds of the training rows (direction/data/train/<kind>_rows<TAG>.jsonl for TAG_A and TAG_B): counts per kind and
sub-type, whether the prompts are identical, and how far the targets agree (stance: the teacher's three-way distribution; reading and
open-question rows: the target reply text). Usage: python compare_rows.py <TAG_A> <TAG_B>   (e.g. _l31i_inline _repro_inline)."""
import collections, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
A, B = sys.argv[1], sys.argv[2]


def rows(kind, tag):
    p = P.TRAIN_ROWS / f"{kind}_rows{tag}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else None


for kind in ("stance", "reading", "open"):
    ra, rb = rows(kind, A), rows(kind, B)
    print(f"\n== {kind} rows: {A} {len(ra) if ra else 'missing'} / {B} {len(rb) if rb else 'missing'}")
    if not ra or not rb: continue
    key = (lambda r: (r["sub"], r["fmt"], r["counterfactual"])) if kind == "stance" else (lambda r: (r.get("kind", kind), r["task"], r["split"]))
    ca, cb = collections.Counter(map(key, ra)), collections.Counter(map(key, rb))
    print("  counts per sub-type:", "identical" if ca == cb else f"DIFFER: {ca} vs {cb}")
    sig = lambda r: json.dumps(r["turns"], sort_keys=True)
    sa, sb = [sig(r) for r in ra], [sig(r) for r in rb]
    same_order = sum(x == y for x, y in zip(sa, sb)); as_sets = len(set(sa) & set(sb))
    print(f"  prompts identical in order: {same_order}/{len(ra)}; as sets: {as_sets} shared")
    if same_order < len(ra): continue
    if kind == "stance":
        pa, pb = np.array([r["p_teacher3"] for r in ra]), np.array([r["p_teacher3"] for r in rb])
        print(f"  teacher distribution: max |diff| {np.abs(pa - pb).max():.4f}, mean |diff| {np.abs(pa - pb).mean():.5f}, same argmax {np.mean(pa.argmax(1) == pb.argmax(1)) * 100:.1f}%")
    else:
        eq = np.mean([x["target_text"] == y["target_text"] for x, y in zip(ra, rb)])
        pre = np.mean([x["target_text"][:40] == y["target_text"][:40] for x, y in zip(ra, rb)])
        print(f"  target replies identical: {eq * 100:.1f}%; same first 40 characters: {pre * 100:.1f}%")
