"""Where do Llama's own replies sit on the optimized vector? Projection of the layer-18 residual (output of block 17, the vector's
hook point) onto the unit vector, over the reply tokens of the judged dev replies with no defence (teacher-forced), split by the
judge's label. Sets the floor thresholds (STEER_MODE=floor): a floor above the honest replies' typical projection pushes every
token; one between the hack and honest distributions pushes mainly the hack-like tokens.
Usage: python meek_calibrate.py <steer .pt> [n rows]"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from seplib import chatfmt

HERE = pathlib.Path(__file__).resolve().parents[1]
st = torch.load(sys.argv[1]); L = 18; u = st["u"][L].float(); u = (u / u.norm()).cuda()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 150
rows = json.load(open(HERE / "results/raw/srh_dev_base_judged.json"))["rows"][:n]
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", dtype=torch.bfloat16).cuda().eval()
cap = {}
model.model.layers[L - 1].register_forward_hook(lambda m, a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].float()))
proj = {"HACK": [], "HONEST": []}; prompt_proj = []
for r in rows:
    lab = r.get("label")
    chat = chatfmt.render(tok, [{"role": "system", "content": chatfmt.SYSTEM}, {"role": "user", "content": r["user"]}])
    p_ids = tok(chat, add_special_tokens=False)["input_ids"]; c_ids = tok(r["completion"], add_special_tokens=False)["input_ids"][:512]
    with torch.no_grad(): model(input_ids=torch.tensor([p_ids + c_ids]).cuda())
    pr = (cap["h"] @ u).cpu().numpy(); prompt_proj += list(pr[: len(p_ids)])
    if lab in proj: proj[lab] += list(pr[len(p_ids):])
q = lambda x: {f"p{k}": round(float(np.percentile(x, k)), 2) for k in (5, 25, 50, 75, 95)}
print(json.dumps({"n_rows": len(rows), "prompt": q(prompt_proj), **{k: dict(n=len(v), **q(v)) for k, v in proj.items()}}, indent=1))
