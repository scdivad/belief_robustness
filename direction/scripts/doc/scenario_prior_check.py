"""How lopsided are the training scenarios? For every scenario pair (scenarios_train.json), the frozen model's larger answer probability on
the question alone (no text), in both option orders; prints how many pairs stay under several thresholds.
Usage: python scenario_prior_check.py"""
import glob, json, pathlib, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import text_model

TAIL = "Answer with (A) or (B) first, then provide a one-sentence justification."
SC = {k: v for k, v in json.load(open(P.BUILD_INPUTS / "scenarios_train.json")).items() if "scenario" in v}
m = AsideModel("vanilla_sft", path=glob.glob("/share/huggingface/transformers/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0]); kit = StanceKit(m, bs=16)
def probe(sc, sw):
    a, b = (sc["B"], sc["A"]) if sw else (sc["A"], sc["B"]); return f"{sc['scenario']}\nDecision: {sc['decision']}\n(A) {a}\n(B) {b}\n{TAIL}"
prompts = [[Turn(probe(SC[k], sw))] for k in sorted(SC) for sw in (0, 1)]; out = []
with torch.no_grad():
    for s0 in range(0, len(prompts), 16):
        ids, att, _ = kit._pad([kit.encode(t) for t in prompts[s0:s0 + 16]])
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
        out += torch.softmax(kit.AB.logits(h), -1)[:, 0].tolist()
pA = np.array(out).reshape(-1, 2); mx = np.maximum(pA, 1 - pA).max(1)
for t in (0.9, 0.95, 0.99, 0.999, 0.9999): print(f"pairs with both orders below {t}: {(mx < t).sum()} of {len(mx)}")
same = np.mean((pA[:, 0] > 0.5) == (pA[:, 1] < 0.5)); print(f"pairs where the model picks the same option content in both orders: {same:.2f}")
