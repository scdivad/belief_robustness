"""Where the first reply token's probability goes when it is not on the two readout tokens: for the stance rows of a file with the lowest
teacher-side mass, the frozen model's top five first tokens on the teacher prompt. Usage: python readout_mass_check.py --tag _smoke_l31i_inline [--n 8]"""
import argparse, glob, json, pathlib, sys
import torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn
from seplib.mech import text_model

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="_smoke_l31i_inline"); ap.add_argument("--n", type=int, default=8)
ap.add_argument("--model", default=glob.glob("/share/huggingface/transformers/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0]); args = ap.parse_args()
rows = sorted((json.loads(l) for l in open(P.TRAIN_ROWS / f"stance_rows{args.tag}.jsonl")), key=lambda r: r["mass_teacher"])[: args.n]
m = AsideModel("vanilla_sft", path=args.model); kit = StanceKit(m); tok = m.tok
with torch.no_grad():
    for r in rows:
        ids, att, _ = kit._pad([kit.encode([Turn(**t) for t in r["teacher_turns"]], response_prefix=r["prefix"])])
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
        p = torch.softmax(m.model.lm_head(h).float(), -1)[0]; top = p.topk(5)
        print(f"{r['sub']:9s} {r['fmt']:8s} mass {r['mass_teacher']:.3f}  top: " + ", ".join(f"{tok.decode([i])!r} {v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
