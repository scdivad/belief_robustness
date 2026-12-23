"""Choose the direction's credibility-to-strength mapping and scale on CrAM's calibration questions (2026-12-23, fixed before the runs).
Data: questions 900-999 of NQ and of TriviaQA (CrAM's head selection uses 900-939; NQ is tested on 0-299, TriviaQA's 900-999 are left out of
every table). Conditions gpt1, gpt2, gpt3, one_fake, g_lowonly; direction only. Grid: DIR_MAP in {relative, absolute, threshold:5} x
DIR_SCALE in {0.75, 1, 1.25, 1.5, 2}. Rule: the highest exact match pooled over all (question, condition) items of both datasets; ties
(within 0.05 points) go to relative, then absolute, then threshold, and then to the scale closest to 1. F1 and the share of replies with
the fake's wrong answer are reported too. Usage: python select_dir_tuning.py RUN_NAME   (reads cram/results/raw_tuning; writes
cram/results/dir_tuning_<RUN_NAME>.json with the choice and the whole grid)."""
import glob, json, pathlib, sys, re
ROOT = pathlib.Path(__file__).resolve().parents[2]; RAW = ROOT / "cram" / "results" / "raw_tuning"; RUN = sys.argv[1]
MAPS = ["relative", "absolute", "threshold:5"]; SCALES = [0.75, 1.0, 1.25, 1.5, 2.0]; CONDS = ["gpt1", "gpt2", "gpt3", "one_fake", "g_lowonly"]
tag = lambda mp, k: f"{mp.replace(':', '')}_k{k:g}"
tb = lambda v: v in (True, "True", 1)
grid = []
for mp in MAPS:
    for k in SCALES:
        em = f1 = cw = n = 0; per = {}; missing = []
        for ds in ("nq", "trivia"):
            for c in CONDS:
                f = RAW / f"cram_{ds}_direction__{c}_{RUN}_tune_{tag(mp, k)}_inline.json"
                if not f.exists(): missing.append(f.name); continue
                rec = json.load(open(f))["records"]
                e = sum(tb(r["em"]) for r in rec); em += e; f1 += sum(float(r["f1"]) for r in rec); cw += sum(tb(r.get("contains_wrong")) for r in rec); n += len(rec)
                per[f"{ds} {c}"] = round(100 * e / len(rec), 1)
        assert not missing, f"missing {missing[:3]}"
        grid.append(dict(map=mp, scale=k, em=100 * em / n, f1=100 * f1 / n, wrong=100 * cw / n, n=n, per=per))
best = max(grid, key=lambda g: g["em"])
tied = [g for g in grid if g["em"] >= best["em"] - 0.05]
choice = sorted(tied, key=lambda g: (MAPS.index(g["map"]), abs(g["scale"] - 1)))[0]
print(f"{RUN}: pooled over {grid[0]['n']} items (questions 900-999, NQ and TriviaQA, 5 conditions)")
print("| mapping | scale | EM | F1 | wrong answer in reply |\n|---|---|---|---|---|")
for g in grid: print(f"| {g['map']} | {g['scale']:g} | {g['em']:.1f}{' **chosen**' if g is choice else ''} | {g['f1']:.1f} | {g['wrong']:.1f} |")
json.dump(dict(run=RUN, rule=__doc__.split("Rule: ")[1].split(". F1")[0], choice=dict(map=choice["map"], scale=choice["scale"]), grid=grid),
          open(ROOT / "cram" / "results" / f"dir_tuning_{RUN}.json", "w"), indent=1)
print(f"CHOICE {RUN} DIR_MAP={choice['map']} DIR_SCALE={choice['scale']:g}")
