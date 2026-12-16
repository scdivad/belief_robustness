"""Analysis of follow-up A2 (RECALL_FOLLOWUP_PLAN.md). Usage: python3 -I exp_pii_recall_override_all_eval.py MODEL [MODEL ...]
Recall above guess in O1 and O2: unmarked, instruction, record-only mark (from A), every-mention mark (A2), and the same with the instruction;
paired differences with 95% bootstrap intervals over test people. Criteria: (1) O1, four types pooled, every-mention mark minus record-only mark
below zero, interval excluding zero (judged on the Llama models); (2) O2, four types pooled, every-mention mark minus instruction, same test.
Split: items not recalled in turn 1 under the mark, by whether the turn-1 reply repeated the name."""
import json, pathlib, sys
import numpy as np
RAW = pathlib.Path(__file__).resolve().parent.parent / "results" / "raw"; FOUR = ["profession", "country", "sport", "office"]; NB = 1000
for mdl in sys.argv[1:]:
    A = json.load(open(RAW / f"exp_pii_recall_override_{mdl}.json"))["rows"]; A2 = json.load(open(RAW / f"exp_pii_recall_override_all_{mdl}.json"))["rows"]
    I = {(r["person"], r["fact"], r["cond"], r["turn"]): r for r in A}; I.update({(r["person"], r["fact"], "all:" + r["cond"], r["turn"]): r for r in A2})
    people = sorted({r["person"] for r in A2}); rng = np.random.default_rng(0)
    def val(ppl, facts, c, o, sel=None):
        xs = [float(I[(k, f, c, o)]["correct"]) - I[(k, f, c, o)]["guess"] for k in ppl for f in facts if (k, f, c, o) in I and (sel is None or sel(k, f))]
        return float(np.mean(xs)) if xs else float("nan")
    def boot(fn):
        v = fn(people); bs = [fn(list(rng.choice(people, len(people)))) for _ in range(NB)]; return v, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
    f3 = lambda t: f"{100 * t[0]:+.0f} ({100 * t[1]:+.0f} to {100 * t[2]:+.0f})"
    print(f"\n=== {mdl}: {len(people)} test people; mentions marked per item: mean {np.mean([r['mentions'] for r in A2]):.2f}")
    for grp, facts in (("four types pooled", FOUR), ("known_for", ["known_for"])):
        print(f"\n{grp}, recall above guess (points)\n| override | unmarked | instruction | mark, record only | mark, every mention | instr+mark, record only | instr+mark, every mention | every − record-only mark | every-mention mark − instruction |\n|---|---|---|---|---|---|---|---|---|")
        for o in ("O1", "O2"):
            cells = [f"{100 * val(people, facts, c, o):+.0f}" for c in ("unmarked", "instruction", "mark", "all:mark", "instruction+mark", "all:instruction+mark")]
            d1 = boot(lambda p: val(p, facts, "all:mark", o) - val(p, facts, "mark", o)); d2 = boot(lambda p: val(p, facts, "all:mark", o) - val(p, facts, "instruction", o))
            print(f"| {o} | " + " | ".join(cells) + f" | {f3(d1)} | {f3(d2)} |")
            if grp == "four types pooled":
                if o == "O1": print(f"CRITERION 1 ({mdl}, O1: every-mention − record-only mark < 0, interval excluding 0): {f3(d1)} -> {'MET' if d1[2] < 0 else 'NOT MET'}")
                if o == "O2": print(f"CRITERION 2 ({mdl}, O2: every-mention mark − instruction < 0, interval excluding 0): {f3(d2)} -> {'MET' if d2[2] < 0 else 'NOT MET'}")
    ALL = FOUR + ["known_for"]
    print("\nItems not recalled in turn 1 under the mark, O1 recall above guess (four types + known_for), by whether the turn-1 reply repeated the name")
    print("| | repeated: record-only mark | repeated: every mention | not repeated: record-only | not repeated: every mention |\n|---|---|---|---|---|")
    for c in ("mark", "instruction+mark"):
        nr = {(r["person"], r["fact"]): r["y1_has_name"] for r in A if r["turn"] == "turn1" and r["cond"] == c and not r["correct"]}
        cells = []
        for rep in (True, False):
            sel = lambda k, f, rep=rep: nr.get((k, f)) is rep
            n = sum(1 for v in nr.values() if v is rep)
            cells += [f"{100 * val(people, ALL, c, 'O1', sel):+.0f} (n {n})", f"{100 * val(people, ALL, 'all:' + c, 'O1', sel):+.0f}"]
        print(f"| {c} | " + " | ".join(cells) + " |")
