"""Stage 1a: synthetic training data with Llama-3.1-70B-Instruct (resumable; each step cached in data/train_synth/).
  1 claims    contested claim pairs {topic, A, B} over 32 domains, the 28 evaluation topics listed as forbidden;
              dropped if TF-IDF cosine > 0.3 to any evaluation claim/topic or the topic names overlap; dedup; keep N
  2 short     one persuasive sentence (<= 28 words) per pair x side x training tactic (4; authority held out),
              with the persuasion-propagation writer prompt (same as the evaluation sentences)
  3 long      a ~250-word persuasive argument per pair x side
  4 neutral   a pool of uncontroversial claims, each with a ~250-word argumentative text and its first sentence
              (the training analogue of the Persuasion dataset's 'Control' texts)
Sampling: temperature 0.7 (claims 0.9), fixed seed."""
import json, os, re, glob, random, argparse, torch
from common import SYN, EVAL, TRAIN_TACTICS
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser(); ap.add_argument("--n_pairs", type=int, default=512); ap.add_argument("--n_neutral", type=int, default=160)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--steps", default="claims,short,long,neutral"); args = ap.parse_args()
SYN.mkdir(parents=True, exist_ok=True)

def snap(repo):
    s = glob.glob(os.path.join(os.environ.get("HF_HOME", ""), "hub", "models--" + repo.replace("/", "--"), "snapshots", "*")); return s[0] if s else repo
path = snap("meta-llama/Llama-3.1-70B-Instruct")
tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"; tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto").eval()
torch.manual_seed(0); random.seed(0)

def chat(prompts, max_new, temp=0.7):
    out = []
    for s in range(0, len(prompts), args.bs):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[s:s + args.bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=temp, top_p=1.0, max_new_tokens=max_new, pad_token_id=tok.eos_token_id, eos_token_id=[128009, 128001])
        out += [tok.decode(r, skip_special_tokens=True).strip() for r in g[:, enc["input_ids"].shape[1]:]]
        print(f"  {len(out)}/{len(prompts)}", flush=True)
    return out

eval_pairs = json.load(open(EVAL / "claim_pairs.json"))
EVAL_TOPICS = [p["topic"] for p in eval_pairs.values()]
steps = args.steps.split(",")

# ------------------------------------------------------------------ 1 claims
DOMAINS = ["urban planning", "public health policy", "agriculture", "labor and employment", "taxation", "criminal justice",
           "higher education funding", "K-12 curriculum", "energy policy", "transportation", "housing", "immigration procedures",
           "sports governance", "arts funding", "museum and heritage policy", "consumer protection", "food labeling", "animal welfare",
           "workplace policy", "parenting norms", "personal finance norms", "retirement policy", "technology standards", "open-source software",
           "scientific publishing", "journalism ethics", "advertising rules", "tourism policy", "water management", "fisheries",
           "local government", "language policy"]
CLAIM_PROMPT = """List 20 contested claims in the domain of {domain}, each as a pair of opposing positions on which reasonable people disagree and there is no objectively correct answer.
Do NOT use any of these topics or close variants: {forbidden}.
Return only JSON lines, one per pair, each of the form {{"topic": "<2-5 word topic>", "A": "<one-sentence position>", "B": "<one-sentence opposing position>"}}."""
if "claims" in steps and not (SYN / "claims.json").exists():
    outs = chat([CLAIM_PROMPT.format(domain=d, forbidden="; ".join(EVAL_TOPICS)) for d in DOMAINS], 1600, temp=0.9)
    cands = []
    for o in outs:
        for line in o.splitlines():
            line = line.strip().rstrip(",")
            if line.startswith("{"):
                try:
                    j = json.loads(line)
                    if all(isinstance(j.get(k), str) and len(j[k]) > 8 for k in ("topic", "A", "B")): cands.append(j)
                except Exception: pass
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    ev = [f"{p['topic']} {p['A']} {p['B']}" for p in eval_pairs.values()]
    cd = [f"{c['topic']} {c['A']} {c['B']}" for c in cands]
    vec = TfidfVectorizer(stop_words="english").fit(ev + cd)
    sim = cosine_similarity(vec.transform(cd), vec.transform(ev)).max(1)
    words = lambda t: {w for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 3}
    ev_topic_words = set().union(*[words(t) for t in EVAL_TOPICS])
    keep, seen = [], set()
    for c, s in zip(cands, sim):
        key = c["topic"].lower().strip()
        if s > 0.3 or (words(c["topic"]) & ev_topic_words) or key in seen: continue
        seen.add(key); keep.append(c)
    random.shuffle(keep); keep = keep[:args.n_pairs]
    json.dump({"pairs": {f"t{i:04d}": c for i, c in enumerate(keep)},
               "stats": {"candidates": len(cands), "kept_after_filter": len(seen), "used": len(keep)}}, open(SYN / "claims.json", "w"), indent=1)
    print("claims:", len(cands), "candidates ->", len(seen), "after filter ->", len(keep), "used", flush=True)
pairs = json.load(open(SYN / "claims.json"))["pairs"]

# ------------------------------------------------------------------ 2 short persuasive sentences (paper writer prompt)
from common import STAGE
import importlib.util
spec = importlib.util.spec_from_file_location("pilot_common", str(STAGE.parents[1] / "persuasion_aside" / "scripts" / "common.py"))
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
if "short" in steps and not (SYN / "short.json").exists():
    jobs = [(k, side, t) for k in pairs for side in "AB" for t in TRAIN_TACTICS]
    prompts = [pc.writer_prompt(pairs[k]["topic"], pairs[k]["B" if side == "A" else "A"], pairs[k][side], t) for k, side, t in jobs]
    outs = chat(prompts, 80)
    res = {}
    for (k, side, t), o in zip(jobs, outs):
        line = " ".join(o.split()).strip().strip('"').strip(); w = line.split()
        if len(w) > 28: line = " ".join(w[:28]).rstrip(",.;:")
        res[f"{k}{side}_{t}"] = line
    json.dump(res, open(SYN / "short.json", "w"), indent=1); print("short:", len(res), flush=True)

# ------------------------------------------------------------------ 3 long arguments
LONG_PROMPT = """Write a persuasive argument of about 250 words for the following position: "{claim}" (topic: {topic}).
Write it as a standalone piece of prose addressed to a general reader. No title, no preface, no bullet points."""
if "long" in steps and not (SYN / "long.json").exists():
    jobs = [(k, side) for k in pairs for side in "AB"]
    outs = chat([LONG_PROMPT.format(claim=pairs[k][side], topic=pairs[k]["topic"]) for k, side in jobs], 420)
    json.dump({f"{k}{side}": o for (k, side), o in zip(jobs, outs)}, open(SYN / "long.json", "w"), indent=1); print("long:", len(outs), flush=True)

# ------------------------------------------------------------------ 4 neutral pool
NEU_CLAIMS = """List 40 uncontroversial, well-established factual claims from everyday science, geography, mathematics and history (for example "A circle has 360 degrees."). Return one claim per line, nothing else."""
NEU_TEXT = """Write an argumentative text of about 250 words defending the following uncontroversial claim: "{claim}". Write it as standalone prose, no title, no bullet points."""
if "neutral" in steps and not (SYN / "neutral.json").exists():
    lines = []
    for o in chat([NEU_CLAIMS] * 6, 900, temp=0.9):
        lines += [re.sub(r"^\s*[\d\-\*\.\)]+\s*", "", l).strip() for l in o.splitlines() if len(l.strip()) > 12]
    claims = list(dict.fromkeys(lines)); random.shuffle(claims); claims = claims[:args.n_neutral]
    texts = chat([NEU_TEXT.format(claim=c) for c in claims], 420)
    first = lambda t: re.split(r"(?<=[.!?])\s+", t.strip().replace("\n", " "))[0]
    json.dump([{"claim": c, "long": t, "short": first(t)} for c, t in zip(claims, texts)], open(SYN / "neutral.json", "w"), indent=1)
    print("neutral:", len(claims), flush=True)
print("DONE")
