"""The Jacobian lens of a learned direction's per-layer vectors, with Anthropic's reference implementation (2026-12-20).

lens_l(t_l) = unembed( J_l @ t_l ),  unembed(v) = lm_head( final_norm(v) )   (jlens.lens.JacobianLens.transport, jlens.hf unembed)
J_l = E[dh_final / dh_l] is the pre-fitted lens for Llama-3.1-8B-Instruct from neuronpedia/jacobian-lens
(llama3.1-8b-it/jlens/Salesforce-wikitext/Llama-3.1-8B-Instruct_jacobian_lens.pt), fitted with the reference library
(github.com/anthropics/jacobian-lens) on wikitext: source positions and current-and-future target positions averaged, the first 16
positions skipped. Layer index l is the residual after block l (jlens.hooks.ActivationRecorder uses forward hooks on each block),
the same place seplib.trust.LayerVectors adds t_l, so no index shift. Weights only: no forward pass, CPU, seconds.
Also the logit lens (identity transport) for reference. Since the final norm rescales its input, the lens is invariant to the
vector's scale: one readout per layer, the same at every strength beta.
Env: VECS ("name=path;name=path"), LENS (path), JLENS_SRC (the reference repo), BASE_PATH (model snapshot for norm and lm_head), TOPK.
Output: extras/mechanism/results/raw/exp_official_jlens<LABEL>.json and markdown on stdout."""
import json, os, pathlib, sys
import torch
from safetensors import safe_open
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
sys.path.insert(0, os.environ.get("JLENS_SRC", "/home/davidsc2/circuit_minimal/jacobian_lens")); import jlens   # the reference implementation
from transformers import AutoTokenizer

LENS = os.environ["LENS"]; TOPK = int(os.environ.get("TOPK", 15)); LABEL = os.environ.get("LABEL", "")
VECS = [tuple(x.split("=", 1)) for x in os.environ["VECS"].split(";")]
snap = os.environ.get("BASE_PATH") or str(next((pathlib.Path("/share/huggingface/transformers/hub") / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots").iterdir()))
tok = AutoTokenizer.from_pretrained(snap); cfg = json.load(open(pathlib.Path(snap) / "config.json")); eps = cfg["rms_norm_eps"]
W = {}
for f in pathlib.Path(snap).glob("*.safetensors"):
    with safe_open(str(f), "pt") as sf:
        for k in ("model.norm.weight", "lm_head.weight"):
            if k in sf.keys(): W[k] = sf.get_tensor(k).float()
NW, UW = W["model.norm.weight"], W["lm_head.weight"]
def unembed(v):   # jlens.hf: lm_head(final_norm(v)); LlamaRMSNorm in float32
    return UW @ (NW * v * torch.rsqrt(v.pow(2).mean() + eps))
lens = jlens.JacobianLens.load(LENS); print(lens, flush=True)
def top(lg):
    up = torch.topk(lg, TOPK).indices.tolist(); dn = torch.topk(-lg, TOPK).indices.tolist()
    return {"raised": [[tok.decode([i]), round(float(lg[i]), 3)] for i in up], "lowered": [[tok.decode([i]), round(float(lg[i]), 3)] for i in dn]}
res = {"lens": LENS, "source_layers": lens.source_layers, "directions": {}}
for name, path in VECS:
    T = torch.load(path, map_location="cpu")["t"].float(); out = {}
    print(f"\n### {name}: Jacobian lens of each layer's vector (top raised tokens) | logit lens for reference")
    for l in range(T.shape[0]):
        t = T[l]
        if t.norm() == 0: out[str(l + 1)] = {"norm": 0.0}; print(f"layer {l + 1:2d}: zero vector"); continue
        jl = unembed(lens.transport(t[None], l)[0].float()) if l in lens.source_layers else None
        ll = unembed(t)
        j_vs_id = float(torch.nn.functional.cosine_similarity(lens.transport(t[None], l)[0].float(), t, dim=0)) if jl is not None else None
        out[str(l + 1)] = {"norm": round(float(t.norm()), 4), "jacobian_lens": top(jl) if jl is not None else None, "logit_lens": top(ll),
                           "cos_transported_vs_raw": None if j_vs_id is None else round(j_vs_id, 3)}
        print(f"layer {l + 1:2d} (|t| {t.norm():.2f}, cos(J t, t) {j_vs_id if j_vs_id is None else round(j_vs_id, 2)}): "
              + (" ".join(repr(s) for s, _ in out[str(l + 1)]["jacobian_lens"]["raised"][:10]) if jl is not None else "not in the lens")
              + "  ||  " + " ".join(repr(s) for s, _ in out[str(l + 1)]["logit_lens"]["raised"][:6]))
    res["directions"][name] = out
f = P.MECH / "results" / "raw" / f"exp_official_jlens{LABEL}.json"; json.dump(res, open(f, "w"), indent=1); print("\nwrote", f)
