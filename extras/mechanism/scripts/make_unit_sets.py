"""Unit sets with MLP channels for the unit-routed evaluation (cram_eval.py with HEAD_SET, head_patch.UnitPatch), from the
circuit_direction runs (Llama-3.1 inline, the direction the circuits were found on):
  ch233     the 233 MLP channels of the 295-unit sufficient-and-complete joint set (circuit_direction_both_kl_joint.json), alone
  joint295  that whole set, 62 heads and 233 channels
  ch1754    the sufficiency solver's MLP-only set over all 458,752 channels at all suffix positions (circuit_direction_mlp_kl_suff.json)
  mlpq      the MLP-only search at the question positions, all layers (circuit_direction_mlpq.json), if present
  mlp16     the MLP-only search at the question positions, layers 1-16 (circuit_direction_mlp16.json), if present
  randmlpq  random channels with the layer profile of mlpq (control; seed 219), if mlpq is present
Writes data/circuit/<name>.json with {"names": ["L30C1141", ...]} (1-based layers). Usage: python scripts/make_unit_sets.py"""
import json, pathlib
import numpy as np
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
RAW = P.MECH / "results" / "raw"; OUT = P.MECH / "data" / "circuit"; OUT.mkdir(parents=True, exist_ok=True); D = 14336

def names_of(label): return json.load(open(RAW / f"circuit_direction_{label}.json"))["names"]
sets, src = {}, {}
both = names_of("both_kl_joint"); sets["ch233"] = [n for n in both if "C" in n]; sets["joint295"] = both
src["ch233"] = src["joint295"] = "circuit_direction_both_kl_joint (joint solver, heads + MLP channels, all suffix positions)"
sets["ch1754"] = names_of("mlp_kl_suff"); src["ch1754"] = "circuit_direction_mlp_kl_suff (sufficiency solver, MLP channels, all suffix positions)"
for lab in ("mlpq", "mlp16"):
    if (RAW / f"circuit_direction_{lab}.json").exists():
        sets[lab] = names_of(lab); src[lab] = f"circuit_direction_{lab} (sufficiency solver, MLP channels, question positions, scored against the direction)"
if "mlpq" in sets:
    rng = np.random.default_rng(219); prof = {}
    for n in sets["mlpq"]: l = int(n[1:].split("C")[0]); prof[l] = prof.get(l, 0) + 1
    sets["randmlpq"] = [f"L{l}C{int(c)}" for l in sorted(prof) for c in rng.choice(D, prof[l], replace=False)]
    src["randmlpq"] = "random channels with the layer profile of mlpq, seed 219"
for k, v in sets.items():
    json.dump({"names": v, "n": len(v), "source": src[k]}, open(OUT / f"{k}.json", "w"), indent=1)
    print(k, len(v), "heads", sum("H" in n for n in v), "channels", sum("C" in n for n in v), v[:4])
