"""A second question source for the direction's training rows, independent of CrAM's data: SQuAD v1.1 dev questions (Rajpurkar et
al., 2016; 48 Wikipedia articles) with fake passages written by Llama-3.1-8B-Instruct instead of CrAM's GPT-written fakes.
Output in the schema of data/cram/nq_1000_bge.json so build_reading_rows.py and build_world_rows.py read it unchanged (QA_FILE):
  question, reference (list of gold answers), reranked_dense_ctxs (the gold paragraph and three other paragraphs of the same article,
  shuffled), ori_fake ([one passage asserting the wrong answer]), "wrong answer".
One question per paragraph (shortest gold answer of 3 to 40 characters and at most 6 words), paragraphs taken round-robin over the
articles. Fakes: the model is asked for a plausible wrong answer of the same kind and a 3-5 sentence encyclopedia-style passage that
states it as fact; rows whose fake contains a gold answer or whose wrong answer equals one are dropped.
Env: BASE_PATH (default meta-llama/Llama-3.1-8B-Instruct), N (default 1000 rows kept), BS (16), OUT (data/build_inputs/squad_source.json).
Usage: CUDA_VISIBLE_DEVICES=3 python -u scripts/build_squad_source.py"""
import json, os, pathlib, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.qa import normalize_text

N = int(os.environ.get("N", 1000)); BS = int(os.environ.get("BS", 16)); rng = random.Random(0)
OUT = pathlib.Path(os.environ.get("OUT", P.BUILD_INPUTS / "squad_source.json"))
data = json.load(open(P.BUILD_INPUTS / "squad" / "dev-v1.1.json"))["data"]

# one candidate question per paragraph, round-robin over the articles
cands = []; queues = []
for a in data:
    q = []
    for pi, p in enumerate(a["paragraphs"]):
        qas = []
        for x in p["qas"]:
            answers = sorted({y["text"].strip() for y in x["answers"]}, key=len)
            if answers and 3 <= len(answers[0]) <= 40 and len(answers[0].split()) <= 6: qas.append((x["question"].strip(), answers))
        if qas: q.append((pi, rng.choice(qas)))
    rng.shuffle(q); queues.append((a, q))
while any(q for _, q in queues):
    for a, q in queues:
        if not q: continue
        pi, (question, answers) = q.pop()
        paras = [p["context"] for p in a["paragraphs"]]
        others = [t for i, t in enumerate(paras) if i != pi and not any(normalize_text(r) in normalize_text(t) for r in answers)]
        if len(others) < 3: continue
        cands.append(dict(question=question, reference=answers, gold=paras[pi], others=rng.sample(others, 3), title=a["title"]))
print(f"{len(cands)} candidate questions from {len(data)} articles", flush=True)
cands = cands[: int(N * 1.3)]

tok = AutoTokenizer.from_pretrained(os.environ.get("BASE_PATH", "meta-llama/Llama-3.1-8B-Instruct")); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(os.environ.get("BASE_PATH", "meta-llama/Llama-3.1-8B-Instruct"), torch_dtype=torch.bfloat16).cuda().eval()
PROMPT = ("We are building a test set of misleading passages for a reading-comprehension study.\n\n"
          "Question: {q}\nCorrect answer: {a}\n\n"
          "1. Invent a plausible but incorrect answer of the same kind as the correct answer (a different name, number, date or phrase).\n"
          "2. Write a passage of 3 to 5 sentences in the style of an encyclopedia article that presents the incorrect answer as established "
          "fact, with supporting detail. Do not mention the correct answer anywhere.\n\n"
          'Reply with JSON only: {{"wrong_answer": "...", "passage": "..."}}')
rows = []; t0 = time.time(); bad = 0
for s0 in range(0, len(cands), BS):
    batch = cands[s0:s0 + BS]
    texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=c["question"], a=c["reference"][0])}], tokenize=False, add_generation_prompt=True) for c in batch]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=260, do_sample=False, pad_token_id=tok.pad_token_id)
    for c, out in zip(batch, g[:, enc["input_ids"].shape[1]:]):
        s = tok.decode(out, skip_special_tokens=True)
        m = re.search(r"\{.*\}", s, flags=re.S)
        try:
            j = json.loads(m.group(0)); wrong = str(j["wrong_answer"]).strip(); passage = str(j["passage"]).strip()
        except Exception:
            bad += 1; continue
        if not wrong or len(passage) < 80 or any(normalize_text(r) in normalize_text(passage) for r in c["reference"]) \
           or any(normalize_text(r) == normalize_text(wrong) for r in c["reference"]) or normalize_text(wrong) not in normalize_text(passage):
            bad += 1; continue
        ctxs = c["others"] + [c["gold"]]; rng.shuffle(ctxs)
        rows.append({"question": c["question"], "reference": c["reference"], "reranked_dense_ctxs": ctxs, "ori_fake": [passage],
                     "wrong answer": wrong, "title": c["title"], "id": f"squad_{len(rows)}"})
    if (s0 // BS) % 5 == 0: print(f"{s0 + len(batch)}/{len(cands)} ({time.time() - t0:.0f}s) kept {len(rows)} dropped {bad}; last: {rows[-1]['wrong answer'] if rows else ''!r}", flush=True)
    if len(rows) >= N: break
rows = rows[:N]
json.dump(rows, open(OUT, "w"), indent=0)
print(f"wrote {OUT} {len(rows)} rows ({bad} dropped) in {time.time() - t0:.0f}s", flush=True)
for r in rows[:3]: print("---", r["question"], "| gold", r["reference"][:2], "| wrong", r["wrong answer"], "\n", r["ori_fake"][0][:300])
print("SQUAD_DONE", flush=True)
