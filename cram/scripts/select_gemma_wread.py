"""Gemma-3-4B: choose the reading weight of the direction on validation data only (2026-12-23, rule fixed before the runs; RUN_GEMMA3_WREAD.md).
Candidates: w_read 3 (direction_gemma3_4b-inline-simple3), 6 and 12 (...-wr6, ...-wr12); everything else as the w_read-3 run.
  QA validation: each candidate's best mapping x scale on CrAM's calibration questions 900-999 of NQ and TriviaQA (select_dir_tuning.py,
     cram/results/dir_tuning_<run>.json): its pooled exact match.
  Recall validation (dev people only): the Follow-up B sweep (exp_pii_recall3_gemma3_4b-simple3-wB<tag>.json) and the strict readability
     tests (exp_pii_read_strict_gemma3_4b-direction<tag>.json); at R10 = the first strength whose dev recall above guess (four types) is under
     10 points: readability = the mean of exact copy and surname accuracy on dev.
Rule: the highest QA validation exact match; candidates within 1 point of it are ranked by dev readability at R10 (higher first).
No test number is read. Writes cram/results/gemma_wread_choice.json and prints CHOICE <tag> DIR_MAP=<map> DIR_SCALE=<scale>."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; PM = ROOT / "extras" / "pii" / "main"
sys.path.insert(0, str(PM / "common" / "scripts")); from recall_guess import guess_score
PP = json.load(open(PM / "common" / "data" / "recall_stage2" / "dataset_bands.json"))["people"]
FOUR = ["profession", "country", "sport", "office"]; tb = lambda v: v in (True, "True", 1)
CANDS = {"": 3, "-wr6": 6, "-wr12": 12}
out = []
for tag, w in CANDS.items():
    qa = json.load(open(ROOT / "cram" / "results" / f"dir_tuning_gemma3_4b-inline-simple3{tag}.json"))
    best = max(qa["grid"], key=lambda g: g["em"]); ch = qa["choice"]
    R = json.load(open(PM / "recall" / "results" / "raw" / f"exp_pii_recall3_gemma3_4b-simple3-wB{tag}.json"))
    B = R["betas"]; rows = R["rows"]; dev = {r["person"] for r in rows if r["kind"] == "recall" and r["split"] == "dev"}
    def rec(b):
        xs = [tb(r["correct"]) - guess_score(r["reply"], PP, int(r["person"]), r["q"]) for r in rows
              if r["kind"] == "recall" and r["person"] in dev and r["q"] in FOUR and r["run"] == "name" and r["b"] == b]
        return sum(xs) / len(xs)
    r10 = next((b for b in B if rec(b) < 0.10), None)
    S = json.load(open(PM / "attn" / "results" / "raw" / f"exp_pii_read_strict_gemma3_4b-direction{tag}.json"))["rows"]
    def read(b, q):
        xs = [tb(r["correct"]) for r in S if r["person"] in dev and r["q"] == q and r["run"] == "name" and abs(r["b"] - b) < 1e-9]; return sum(xs) / len(xs)
    rd = None if r10 is None else (read(r10, "copy") + read(r10, "surname")) / 2
    qa_em = next(g["em"] for g in qa["grid"] if g["map"] == ch["map"] and g["scale"] == ch["scale"])
    out.append(dict(tag=tag or "(w_read 3)", run_tag=tag, w_read=w, qa_em=qa_em, map=ch["map"], scale=ch["scale"], r10=r10, dev_read=rd))
    print(f"w_read {w:>2}: QA validation EM {qa_em:.1f} ({ch['map']} x{ch['scale']:g}); dev R10 b = {r10}; dev readability (copy, surname mean) "
          f"{'n/a (R10 not reached)' if rd is None else f'{100 * rd:.1f}%'}")
top = max(o["qa_em"] for o in out); near = [o for o in out if o["qa_em"] >= top - 1.0]
win = sorted(near, key=lambda o: (-(o["dev_read"] if o["dev_read"] is not None else -1), -o["qa_em"]))[0]
json.dump(dict(rule=__doc__.split("Rule: ")[1].split("\nNo test")[0], candidates=out, choice=win), open(ROOT / "cram" / "results" / "gemma_wread_choice.json", "w"), indent=1)
print(f"CHOICE {win['run_tag'] or 'base'} DIR_MAP={win['map']} DIR_SCALE={win['scale']:g}")
