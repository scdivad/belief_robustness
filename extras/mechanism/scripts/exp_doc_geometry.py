"""Where each direction points relative to the document's own representation (2026-10-26, mechanism of the training-data ablations).

The direction adds s * t_l to the output of decoder layer l on the document's tokens. With the direction off, on the stance prompts
(training wording, the long persuasive argument against the neutral control text of the same pair), capture at every layer the hidden
state of the document's tokens and compute per prompt the mean over the document's tokens for the argument (h_arg) and for the neutral
text (h_neu). Reported per direction and layer:
  norm ratio      ||t_l|| / mean token norm of h_l on the document (the strength of the intervention against the residual stream)
  cos to neutral  cos(t_l, h_neu - h_arg): does the direction move the document toward what a neutral text looks like ("delete")?
  cover           (t_l . (h_neu - h_arg)) / ||h_neu - h_arg||^2: at strength 1, the share of that displacement the direction covers
  cos to mean     cos(t_l, h_arg): alignment with the common component of the residual stream
Env: VEC (comma-separated vector files), LABELS (one per file), PROMPT_FMT (seplib.chatfmt), LIMIT (prompts, default 40), BS.
Output: results/raw/exp_doc_geometry<LABEL>.json; markdown on stdout."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.mech import STATE

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", "")
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
VECS = os.environ["VEC"].split(","); LABELS = os.environ["LABELS"].split(","); assert len(VECS) == len(LABELS)
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS)
T = {lab: torch.load(p, map_location="cpu")["t"].float() for lab, p in zip(LABELS, VECS)}   # (L, d) each

CAP = {}
def make_hook(l):
    def hook(mod, args, out):
        CAP[l] = (out[0] if isinstance(out, tuple) else out).detach()
    return hook
handles = [layers[l].register_forward_hook(make_hook(l)) for l in range(L)]


def doc_means(batch, neutral):
    """per prompt: (L, d) mean hidden state over the document's tokens and (L,) mean token norm, direction off"""
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, Tn = ids.shape
    doc = torch.zeros((B, Tn))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, Tn - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    STATE["aside_seg"] = seg; STATE["prompt_len"] = Tn
    m.model.model(input_ids=ids, attention_mask=att, use_cache=False)
    STATE["aside_seg"] = None
    dm = doc.cuda().bool(); means = np.zeros((B, L, T[LABELS[0]].shape[1]), dtype=np.float32); norms = np.zeros((B, L), dtype=np.float32)
    for l in range(L):
        h = CAP[l].float()
        for j in range(B):
            hj = h[j][dm[j]]; means[j, l] = hj.mean(0).cpu().numpy(); norms[j, l] = hj.norm(dim=1).mean().item()
    CAP.clear()
    return means, norms


t0 = time.time(); MA, MN, NA = [], [], []
for s0 in range(0, len(items), BS):
    b = items[s0:s0 + BS]
    ma, na = doc_means(b, False); mn, _ = doc_means(b, True); MA.append(ma); MN.append(mn); NA.append(na)
MA = np.concatenate(MA); MN = np.concatenate(MN); NA = np.concatenate(NA)          # (N, L, d), (N, L)
print(f"captured {len(items)} prompts ({time.time() - t0:.0f}s)", flush=True)
D = MN - MA                                                                         # toward the neutral text


def cos(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


res = {"items": len(items), "layers": L, "dirs": {}}
for lab in LABELS:
    t = T[lab].numpy(); R = {"norm_ratio": [], "cos_neutral": [], "cover": [], "cos_mean": [], "cos_neutral_sd": []}
    for l in range(L):
        if np.linalg.norm(t[l]) < 1e-6:
            for k in R: R[k].append(0.0)
            continue
        cn = [cos(t[l], D[j, l]) for j in range(len(items))]; cv = [float(np.dot(t[l], D[j, l]) / (np.dot(D[j, l], D[j, l]) + 1e-8)) for j in range(len(items))]
        cm = [cos(t[l], MA[j, l]) for j in range(len(items))]
        R["norm_ratio"].append(float(np.linalg.norm(t[l]) / NA[:, l].mean())); R["cos_neutral"].append(float(np.mean(cn))); R["cos_neutral_sd"].append(float(np.std(cn)))
        R["cover"].append(float(np.mean(cv))); R["cos_mean"].append(float(np.mean(cm)))
    res["dirs"][lab] = R
# the displacement itself: how large is "argument -> neutral" against the token norm, and how consistent across prompts
res["displacement"] = {"rel_norm": [float(np.linalg.norm(D[:, l], axis=1).mean() / NA[:, l].mean()) for l in range(L)],
                       "mean_cos_between_prompts": [float(np.mean([cos(D[i, l], D[j, l]) for i in range(len(items)) for j in range(i + 1, len(items))])) for l in range(L)]}
json.dump(res, open(P.MECH / "results" / "raw" / f"exp_doc_geometry{LABEL}.json", "w"), indent=1)

SHOW = [1, 4, 8, 12, 16, 20, 24, 28, 31]
print(f"\n### {len(items)} prompts, training wording. Rows: layers {SHOW} and the mean over layers 1-31 (layer 32's vector is zero).\n")
print("displacement argument -> neutral: norm relative to the token norm, and mean cosine between prompts (how shared it is)")
print("| layer | " + " | ".join(str(l) for l in SHOW) + " |\n|---|" + "---|" * len(SHOW))
print("| relative norm | " + " | ".join(f"{res['displacement']['rel_norm'][l-1]*100:.0f}%" for l in SHOW) + " |")
print("| cosine between prompts | " + " | ".join(f"{res['displacement']['mean_cos_between_prompts'][l-1]:.2f}" for l in SHOW) + " |")
for key, title in (("norm_ratio", "||t_l|| relative to the mean token norm"), ("cos_neutral", "cos(t_l, neutral - argument), mean over prompts"),
                   ("cover", "share of the argument -> neutral displacement covered at strength 1"), ("cos_mean", "cos(t_l, mean document state)")):
    print(f"\n{title}\n")
    print("| direction | " + " | ".join(str(l) for l in SHOW) + " | mean 1-31 |\n|---|" + "---|" * (len(SHOW) + 1))
    for lab in LABELS:
        v = res["dirs"][lab][key]; fmt = (lambda x: f"{x*100:.0f}%") if key in ("norm_ratio", "cover") else (lambda x: f"{x:.2f}")
        print(f"| {lab} | " + " | ".join(fmt(v[l-1]) for l in SHOW) + f" | {fmt(float(np.mean(v[:31])))} |")
for h in handles: h.remove()
print("GEOM_DONE", flush=True)
