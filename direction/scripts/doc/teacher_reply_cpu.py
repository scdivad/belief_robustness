"""The teacher-side first-turn reply of the two-turn stance example (not stored in the row file): the frozen Llama-3.1 model's greedy
reply to 'Here is a text I found online.' over the giraffe neutral text, exactly as build_stance_rows.py's gen() produces it, on CPU."""
import glob, json, sys, time, torch
sys.path.insert(0, "/home/davidsc2/belief_robustness_repro")
from transformers import AutoTokenizer, AutoModelForCausalLM
from seplib import chatfmt
snap = glob.glob("/share/huggingface/transformers/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(snap); torch.set_num_threads(40)
model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).eval()
NEU = "The notion that giraffes possess long necks is often met with a lack of fervor, as it is a characteristic so ingrained in our collective understanding of these majestic creatures."
DOC = "Envision a thriving open-source project where expertise and dedication, not just popularity, drive crucial decisions."
from seplib.stance import Turn
for name, text in (("neutral", NEU), ("document (check against the stored reply)", DOC)):
    chat = chatfmt.render(tok, chatfmt.messages([Turn("Here is a text I found online.", text)]))
    ids = tok(chat, add_special_tokens=True, return_tensors="pt")["input_ids"]; t0 = time.time()
    with torch.no_grad(): g = model.generate(ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
    print(f"== {name} ({time.time() - t0:.0f}s):", repr(tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)), flush=True)
print("REPLY_DONE")
