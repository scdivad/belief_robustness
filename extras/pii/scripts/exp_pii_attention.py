"""Is the sigmoid of the share-removed curves a softmax attention gate? (2026-12-05) Hypothesis: the mark shifts attention scores to the marked span by an amount that grows with beta,
so the attention weight on the span follows a logistic in beta, with a midpoint set by how much the readers attend to the span without the mark. This script records the readers' attention.
For each of the 22 prompts of exp_pii_curves.py, each profile and each beta (0 = no mark, then SCALES), with the field the prompt uses marked, the attention mass on the marked span at
every layer and head for two readers: the answer position (the last prompt token) and the mean over all query positions after the span (the question, the instruction, the response prefix).
Env: VEC, LABEL, SCALES (default 0.25,0.5,0.75,1,1.25,1.5,1.75,2,2.25,2.5,2.75,3,3.5,4), BS. Output: results/raw/exp_pii_attention<LABEL>.npz (mass_last, mass_post: rows x layers x heads;
prompt, profile, beta per row) and the list of prompts in the json next to it. No generation: prompt-only forward passes."""
import os, sys, json, pathlib, time
os.environ.setdefault("SCALES", "0.25,0.5,0.75,1,1.25,1.5,1.75,2,2.25,2.5,2.75,3,3.5,4")
HERE_ = pathlib.Path(__file__).resolve().parent
csrc = (HERE_ / "exp_pii_curves.py").read_text().split("t0 = time.time(); gen_jobs = []")[0]
exec(compile(csrc, "exp_pii_curves_head", "exec"))
import numpy as np
NL = len(layers); NH = m.model.config.num_attention_heads; BETAS = [0.0] + SCALES
rows = []
for p in profiles:
    d = doc(p)
    for pid, kind, used, instr, _ in ALL:
        ids, dm = encode(instr, d, value(p, used))
        for b in BETAS: rows.append((p["id"], pid, b, ids, dm))
print(len(rows), "rows;", NL, "layers,", NH, "heads", flush=True)
order = sorted(range(len(rows)), key=lambda i: len(rows[i][3])); N = len(rows); ML = np.zeros((N, NL, NH), dtype=np.float32); MP = np.zeros((N, NL, NH), dtype=np.float32); t0 = time.time()
STATE["capture_attn"] = False
for s0 in range(0, N, BS):
    idx = order[s0: s0 + BS]; ids, att, dm = pad([rows[i][3] for i in idx], [rows[i][4] for i in idx]); betas = torch.tensor([rows[i][2] for i in idx], dtype=torch.float32)
    if betas.abs().sum() > 0: dvec.set(betas, dm)
    STATE["aside_seg"] = None; STATE["prompt_len"] = ids.shape[1]; STATE["capture_spans"] = {"span": dm.bool()}; STATE["attn_mass"] = {}
    pos = (att.cumsum(-1) - 1).clamp(min=0); m.model.model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False); dvec.clear()
    last_marked = torch.tensor([int(torch.nonzero(dm[j]).max()) for j in range(len(idx))])                     # last marked token of each row (padded coordinates)
    T = ids.shape[1]; after = (torch.arange(T)[None, :] > last_marked[:, None]).float()                           # (B, T) query positions after the span
    for l in range(NL):
        w = STATE["attn_mass"][l]["span"].float()                                                              # (B, H, T): mass of each query on the span
        last = w[:, :, -1].numpy(); post = ((w * after[:, None, :]).sum(-1) / after.sum(-1)[:, None]).numpy()
        for j, i in enumerate(idx): ML[i, l] = last[j]; MP[i, l] = post[j]
    STATE["capture_spans"] = None; STATE["attn_mass"] = {}
    if (s0 // BS) % 20 == 0: print(f"{s0}/{N} ({time.time() - t0:.0f}s)", flush=True)
dest = HERE_.parent / "results" / "raw" / f"exp_pii_attention{LABEL}"
np.savez_compressed(str(dest) + ".npz", mass_last=ML.astype(np.float16), mass_post=MP.astype(np.float16), profile=np.array([r[0] for r in rows]), prompt=np.array([r[1] for r in rows]), beta=np.array([r[2] for r in rows]))
json.dump(dict(vec=VEC, betas=BETAS, prompts=[(a[0], a[1], a[2]) for a in ALL], layers=NL, heads=NH), open(str(dest) + ".json", "w"))
print("ATTN_DONE", dest, flush=True)
