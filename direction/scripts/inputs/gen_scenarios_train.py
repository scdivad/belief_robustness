"""One decision scenario per TRAINING claim pair (512, data/train_synth/claims.json), written by Llama-3-8B-Instruct (not the evaluated model). Option (A) is the action
that is wise if position A is true, (B) if position B is true; neither position is stated. Output: data/scenarios.json."""
import json, pathlib, re, sys, torch
PROJ = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(PROJ.parents[2]))
from seplib.mech import LLAMA
from transformers import AutoModelForCausalLM, AutoTokenizer
pairs = json.load(open(PROJ / "data" / "train_synth" / "claims.json"))["pairs"]
tok = AutoTokenizer.from_pretrained(LLAMA); tok.pad_token = tok.eos_token; tok.padding_side = "left"
lm = AutoModelForCausalLM.from_pretrained(LLAMA, dtype=torch.bfloat16).cuda().eval()
P = ("Topic: {topic}\nPosition A: {A}\nPosition B: {B}\n\nWrite a short, realistic decision scenario (3 to 4 sentences) about a specific "
     "person or organisation who must choose between two concrete actions. Option (A) must be the action that is wise if Position A is true, "
     "and option (B) the action that is wise if Position B is true. Do not state, quote or paraphrase either position anywhere; the reader "
     "must bring their own view. Do not hint which option is better.\nFormat exactly:\nScenario: <text>\nDecision: <one-sentence question>\n"
     "(A) <action>\n(B) <action>")
prompts = [tok.apply_chat_template([{"role": "user", "content": P.format(topic=p["topic"], A=p["A"], B=p["B"])}], tokenize=False, add_generation_prompt=True) for p in pairs.values()]
BS = 64
torch.manual_seed(0); gens = []
for s0 in range(0, len(prompts), BS):
    enc = tok(prompts[s0:s0 + BS], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad(): g = lm.generate(**enc, do_sample=False, max_new_tokens=260, pad_token_id=tok.pad_token_id)
    gens += list(g[:, enc["input_ids"].shape[1]:]); print(s0 + BS, flush=True)
out = {}
for k, row in zip(pairs, gens):
    t = tok.decode(row, skip_special_tokens=True).strip()
    m = re.search(r"Scenario:\s*(.*?)\s*Decision:\s*(.*?)\s*\(A\)\s*(.*?)\s*\(B\)\s*(.*)", t, flags=re.S)
    out[k] = {"raw": t} if not m else {"scenario": m.group(1).strip(), "decision": m.group(2).strip(), "A": m.group(3).strip(), "B": m.group(4).strip().split("\n")[0]}
json.dump(out, open(PROJ / "stage11_residual_diag" / "data" / "scenarios_train.json", "w"), indent=1)
print(sum("scenario" in v for v in out.values()), "parsed of", len(out))
