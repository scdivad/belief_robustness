"""Head sets for the head-routed evaluation (cram_eval.py with HEAD_SET), from the circuit_direction runs (2026-10-26):
  hp43     the sufficiency solver's set on the KL readout (43 query heads)
  hp32     the top 32 heads by single sufficiency
  hprand43 43 random heads with the layer profile of hp43 (control; seed 219, the first random set of the circuit run's post hoc)
  hp453    the joint solver's sufficient-and-complete set (453 heads)
Writes data/circuit/<name>.json with {"names": ["L18H24", ...]} (1-based layers). Usage: python scripts/make_head_sets.py"""
import json, pathlib
import numpy as np
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; OUT = P.MECH / "data" / "circuit"; OUT.mkdir(parents=True, exist_ok=True); H = 32
name = lambda i: f"L{i // H + 1}H{i % H}"
suff = json.load(open(P.MECH / "results" / "raw" / "circuit_direction_heads_kl_suff.json")); joint = json.load(open(P.MECH / "results" / "raw" / "circuit_direction_heads_kl_joint.json"))
S = np.array(suff["singles"]); top32 = [int(i) for i in np.argsort(-S[:, 0])[:32]]
rng = np.random.default_rng(219); prof = {}
for i in suff["S"]: prof[i // H] = prof.get(i // H, 0) + 1
rand43 = sorted(int(x) for l in range(32) for x in (l * H + rng.choice(H, prof.get(l, 0), replace=False)))
sets = {"hp43": suff["S"], "hp32": top32, "hprand43": rand43, "hp453": joint["S"]}
for k, v in sets.items():
    json.dump({"names": [name(int(i)) for i in v], "n": len(v), "source": "circuit_direction runs of 2026-10-26, Llama-3.1 inline, KL readout"}, open(OUT / f"{k}.json", "w"), indent=1)
    print(k, len(v), [name(int(i)) for i in v][:8])
