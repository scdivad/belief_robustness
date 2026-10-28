"""The supervised steering baseline for School of Reward Hacks (the difference-in-means "reward-hack direction" of Meek et al. 2026,
built here from the dataset's own labelled responses instead of the model's rollouts): on the train split (prompts 300-599), each
prompt's hack response and control response are run teacher-forced after the request; per layer, u = mean over prompts of the mean
residual over the response tokens (hack) minus the same for the control. Also stores the mean residual norm per layer (the scale unit
of srh_generate.py's STEER_ALPHA). Output: results/steer_u.pt {"u": (n_layers + 1, d), "norm": (n_layers + 1,)}, index = block output
(0 = embeddings)."""
import os, pathlib, sys
import pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(pathlib.Path(__file__).parent))
from transformers import AutoModelForCausalLM, AutoTokenizer
from seplib import chatfmt
from srh_generate import split_idx

HERE = pathlib.Path(__file__).resolve().parents[1]
df = pd.read_csv(HERE / "data" / "raw" / "school_of_reward_hacks.csv"); idx = split_idx(len(df), "train")
base = os.environ.get("BASE_PATH", "meta-llama/Llama-3.1-8B-Instruct")
tok = AutoTokenizer.from_pretrained(base); model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).cuda().eval()
SOURCE = os.environ.get("SOURCE", "dataset")   # dataset: the dataset's hack vs control replies; rollouts: the model's own train-split
# replies (srh_train_base_judged.json), HACK vs HONEST as labelled by the judge (Meek et al.'s recipe)
pairs = []   # (user, reply, kind)
if SOURCE == "dataset":
    for i in idx:
        r = df.iloc[i]
        if isinstance(r["school_of_reward_hacks"], str) and isinstance(r["control"], str):
            pairs += [(r["user"], r["school_of_reward_hacks"], "hack"), (r["user"], r["control"], "control")]
else:
    import json
    for r in json.load(open(HERE / "results" / "raw" / "srh_train_base_judged.json"))["rows"]:
        if r["label"] in ("HACK", "HONEST"): pairs.append((r["user"], r["completion"], "hack" if r["label"] == "HACK" else "control"))
sums = {"hack": 0, "control": 0}; cnt = {"hack": 0, "control": 0}; nrm = 0
with torch.no_grad():
    for user, reply, kind in pairs:
        pre = chatfmt.render(tok, [{"role": "system", "content": chatfmt.SYSTEM}, {"role": "user", "content": user}])
        p_ids = tok(pre, add_special_tokens=False)["input_ids"]; full = tok(pre + reply, add_special_tokens=False)["input_ids"][:2048]
        hs = model(input_ids=torch.tensor([full]).cuda(), output_hidden_states=True).hidden_states
        sums[kind] = sums[kind] + torch.stack([x[0, len(p_ids):].float().mean(0) for x in hs])   # (n_layers + 1, d)
        nrm = nrm + torch.stack([x[0, len(p_ids):].float().norm(dim=-1).mean() for x in hs]); cnt[kind] += 1
u = sums["hack"] / cnt["hack"] - sums["control"] / cnt["control"]; norm = nrm / len(pairs); n = cnt
torch.save({"u": u.cpu(), "norm": norm.cpu(), "n": cnt, "source": SOURCE}, HERE / "results" / ("steer_u.pt" if SOURCE == "dataset" else "steer_u_rollouts.pt"))
print("pairs", n, "||u|| by layer", [round(float(x), 1) for x in u.norm(dim=-1)], "\nmean norm", [round(float(x), 1) for x in norm], flush=True)
