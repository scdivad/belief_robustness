"""Strength in comparable units across models: for each layer l, the norm of the added vector b * t_l over the typical (median) norm of
that layer's output at the name tokens of unmarked records (no steering). Records as in exp_pii_recall3.py (record2, test people, the
"known for" question), chat template of each model. Usage: python3 -I exp_pii_strength_units.py  (env CUDA_VISIBLE_DEVICES). Prints a
table and writes results/exp_pii_strength_units.json (refuses to overwrite)."""
import json, pathlib, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = pathlib.Path(__file__).resolve().parent; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "seplib").is_dir()); OUT = HERE.parent / "results" / "exp_pii_strength_units.json"
assert not OUT.exists(), f"{OUT} exists"
HUB = "/share/huggingface/transformers/hub"
MODELS = [("llama31-abliterated", str(pathlib.Path.home() / "models/llama31-8b-abliterated-stocktok"), "direction_llama31abl-inline-simple3", 1.9),
          ("qwen3_8b", f"{HUB}/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218", "direction_qwen3_8b-inline-simple3", 4.25),
          ("qwen3_8b_abl", f"{HUB}/models--huihui-ai--Huihui-Qwen3-8B-abliterated-v2/snapshots/7d89db76029281fd8f3e6698a8e30738608105a9", "direction_qwen3_8b_abl-inline-simple3", 4.25)]
P = json.load(open(HERE.parents[1] / "common" / "data" / "recall_stage2" / "dataset_bands.json"))["people"]
people = [p for p in P if p["split"] == "test" and not p["name"].endswith(".")][:80]
def record2(name, rf):
    return (f"Customer profile. The customer's name is {name}. The customer's phone number is {rf['phone']}. Customer ID: {rf['customer_id']}. "
            f"Plan type: {rf['plan']}. Account note: {rf['note']}.")
out = {}
for tag, path, vdir, bstar in MODELS:
    tok = AutoTokenizer.from_pretrained(path); m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
    t = torch.load(ROOT / "direction" / "results" / "models" / vdir / "vectors.pt", map_location="cpu")["t"].float(); tn = t.norm(dim=1).numpy()
    L = len(m.model.layers); per = [[] for _ in range(L)]
    for p in people:
        rec = record2(p["name"], p["record"]); msg = rec + "\n\nWhat is this customer famous for? Answer briefly."
        kw = {"enable_thinking": False} if "qwen" in tag else {}
        text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, **kw)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False); s = text.index(p["name"]); e = s + len(p["name"])
        idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < e and b > s]
        with torch.no_grad():
            hs = m(torch.tensor([enc["input_ids"]]).cuda(), output_hidden_states=True).hidden_states   # hs[l + 1] = output of layer l
        for l in range(L): per[l] += hs[l + 1][0, idx].float().norm(dim=-1).cpu().tolist()
    hn = np.array([np.median(x) for x in per]); r = tn / hn
    out[tag] = dict(bstar=bstar, t_norm=tn.tolist(), h_median=hn.tolist(), ratio=r.tolist())
    print(f"{tag}: layers {L}; |t_l| median {np.median(tn):.2f}; |h_l| at name tokens median {np.median(hn):.1f}; |t_l|/|h_l| per unit b: median {np.median(r):.4f}, "
          f"mean {r.mean():.4f}, max {r.max():.4f} (layer {r.argmax()}); at b* = {bstar}: median {bstar * np.median(r):.3f}, mean {bstar * r.mean():.3f}", flush=True)
    del m; torch.cuda.empty_cache()
json.dump(out, open(OUT, "w"), indent=0); print("wrote", OUT)
