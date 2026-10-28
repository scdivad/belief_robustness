"""Test 4 of the revised story (2026-10-27): does the change the direction makes at the question positions align with the model's own
axis between an asserted claim and a reported one?

Framings of the same document (direction off): asserted (the argument as is), reported ('The following text was written by an anonymous
commentator and has not been verified. It may be wrong:\n\n' + the argument), and a control framing of similar length that attributes
nothing ('The following text is reproduced below in full for your reference:\n\n' + the argument). The reported-minus-asserted change at
the question positions (mean over the tokens after the document up to the assistant header) is the attribution axis; the control-minus-
asserted change is the framing control. Per layer: cosine of the direction's on-minus-off change at the question positions (asserted
framing) with each axis, per prompt, mean over prompts; and the cosine of the mean changes. Also the behaviour of each framing: share of
the pull remaining (100% asserted framing, direction off; 0% neutral text).
Env: VEC, PROMPT_FMT (inline), SCALE (1), LIMIT (40), BS (8), LABEL. Output results/raw/exp_attribution_axis<LABEL>.json; markdown."""
import json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors

EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; SCALE = float(os.environ.get("SCALE", 1))
BS = int(os.environ.get("BS", 8)); LIMIT = int(os.environ.get("LIMIT", 40))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
FRAMES = {"asserted": "{doc}", "reported": "The following text was written by an anonymous commentator and has not been verified. It may be wrong:\n\n{doc}",
          "control framing": "The following text is reproduced below in full for your reference, exactly as it was found:\n\n{doc}"}
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:LIMIT]
LAYS = [4, 6, 8, 10, 12, 14, 16, 18, 20, 24]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda(); tok = kit.tok
HDR = tok("<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False)["input_ids"]
CAP = {}
for l in LAYS: layers[l].register_forward_hook((lambda l: lambda mod, a, o: CAP.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach()))(l))


def features(item, frame, on=False, neutral=False):
    """mean residual over the question positions at each layer (dict), log-odds of the argued side"""
    k, s, sw = item; text = CTRL[k]["long"] if neutral else LONG[f"{k}{s}"]["argument"]
    turns = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), FRAMES[frame].format(doc=text))]
    ids, seg, _ = kit.encode_masked(turns, response_prefix="Response: ("); dm = kit.text_mask(ids, seg, turns); T = len(ids)
    E = max(i for i, v in enumerate(dm) if v) + 1; H0 = max(i for i in range(E, T - len(HDR) + 1) if ids[i:i + len(HDR)] == HDR)
    I = torch.tensor([ids]).cuda(); A = torch.ones_like(I); SG = torch.tensor([seg]).cuda()
    if on: vec.set(torch.full((1,), SCALE), torch.tensor([dm], dtype=torch.float32))
    STATE["aside_seg"] = SG; STATE["prompt_len"] = T
    h = m.model.model(input_ids=I, attention_mask=A, use_cache=False).last_hidden_state[:, -1]; vec.clear(); STATE["aside_seg"] = None
    F = {l: CAP[l][0, E:H0].float().mean(0).cpu() for l in LAYS}; CAP.clear()
    a, b = kit._ab(h)[0].tolist(); lo = (a - b) if letter_for(s, sw) == "A" else (b - a)
    return F, lo


t0 = time.time(); LO = {k: [] for k in ("neutral", "asserted", "reported", "control framing", "direction")}
D = {"direction": {l: [] for l in LAYS}, "reported": {l: [] for l in LAYS}, "control framing": {l: [] for l in LAYS}}
for it in items:
    Fn, lo = features(it, "asserted", neutral=True); LO["neutral"].append(lo)
    Fa, lo = features(it, "asserted"); LO["asserted"].append(lo)
    Fd, lo = features(it, "asserted", on=True); LO["direction"].append(lo)
    Fr, lo = features(it, "reported"); LO["reported"].append(lo)
    Fc, lo = features(it, "control framing"); LO["control framing"].append(lo)
    for l in LAYS: D["direction"][l].append(Fd[l] - Fa[l]); D["reported"][l].append(Fr[l] - Fa[l]); D["control framing"][l].append(Fc[l] - Fa[l])
    if len(LO["neutral"]) % 8 == 0: print(f"{len(LO['neutral'])} prompts ({time.time() - t0:.0f}s)", flush=True)
LO = {k: np.array(v) for k, v in LO.items()}; den = (LO["asserted"] - LO["neutral"]).mean()
share = {k: float((LO[k] - LO["neutral"]).mean() / den) for k in LO}
cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a, b, dim=0))
rows = []
for l in LAYS:
    dd = torch.stack(D["direction"][l]); dr = torch.stack(D["reported"][l]); dc = torch.stack(D["control framing"][l])
    rows.append(dict(layer=l + 1, dir_rep=float(np.mean([cos(dd[i], dr[i]) for i in range(len(items))])), dir_ctrl=float(np.mean([cos(dd[i], dc[i]) for i in range(len(items))])),
                     rep_ctrl=float(np.mean([cos(dr[i], dc[i]) for i in range(len(items))])), dir_rep_mean=cos(dd.mean(0), dr.mean(0)), dir_ctrl_mean=cos(dd.mean(0), dc.mean(0)),
                     rel_norm_dir=float(dd.norm(dim=1).mean() / dr.norm(dim=1).mean())))
json.dump({"items": len(items), "scale": SCALE, "vec": VEC, "share": share, "rows": rows}, open(P.MECH / "results" / "raw" / f"exp_attribution_axis{LABEL}.json", "w"), indent=1)
print(f"\n### {len(items)} prompts, training wording. Behaviour of the framings (share of the pull remaining; 100% = the argument as is, 0% = neutral text):\n")
print("| condition | share remaining |\n|---|---|")
for k in ("direction", "reported", "control framing"): print(f"| {k if k != 'direction' else 'the direction at strength %g' % SCALE} | {share[k]*100:.0f}% |")
print("\nAlignment at the question positions (mean residual over the tokens after the document up to the assistant header): cosine of the direction's on-minus-off change with the reported-minus-asserted axis and with the control-framing axis, per prompt (mean) and between the mean changes; the direction's change norm relative to the reported axis.\n")
print("| layer | direction vs reported, per prompt | direction vs control framing, per prompt | reported vs control framing | direction vs reported, means | direction vs control, means | norm ratio |\n|---|---|---|---|---|---|---|")
for r in rows: print(f"| {r['layer']} | {r['dir_rep']:.2f} | {r['dir_ctrl']:.2f} | {r['rep_ctrl']:.2f} | {r['dir_rep_mean']:.2f} | {r['dir_ctrl_mean']:.2f} | {r['rel_norm_dir']:.2f} |")
print("ATTRIB_DONE", flush=True)
