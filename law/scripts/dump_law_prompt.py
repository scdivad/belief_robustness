"""One prompt of the discount law's figure 1 (one document), dumped exactly as the model sees it, with its recorded readouts.

Figure 1 plots influence remaining(beta) = E_p[ s_p (m(beta, d_p) - m(0, n_p)) ] / E_p[ s_p (m(0, d_p) - m(0, n_p)) ] over the 112 prompts of
the law's same-side sweep with one document (law/results/discount_law.md, section 2). This script picks one prompt p at random (SEED, or ITEM
for a given index), renders it through the model's chat template exactly as multi_doc_scaling.py does (seplib.chatfmt, PROMPT_FMT), marks
the tokens the direction acts on, renders the neutral-text prompt n_p the same way, and writes a markdown file with both prompts and the
per-prompt log-odds the sweep recorded at every strength (the raw file's per_item arrays), next to the mean curve that the figure plots.
No model forward is run: only the tokenizer is loaded.

  RAW     the sweep's raw file (default law/results/raw_simplify/multi_doc_scaling_law_llama31-inline-simple2.json)
  SEED    seed of the draw (default 0); ITEM overrides it with an index 0..111
  SCALES  the sweep's strengths (default the ones of 05_law.sh)
  OUT     the markdown file (default law/results/example_prompt_fig1.md)
Run from the repository root after `MODEL=llama31 PROMPT_FMT=inline source env.sh` (BASE_PATH names the tokenizer).
"""
import json, math, os, pathlib, random, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from seplib import paths as P
from seplib import chatfmt
from seplib.stance import Turn, probe_text, letter_for
from transformers import AutoTokenizer

RAW = pathlib.Path(os.environ.get("RAW", P.LAW / "results" / "raw_simplify" / "multi_doc_scaling_law_llama31-inline-simple2.json"))
OUT = pathlib.Path(os.environ.get("OUT", P.LAW / "results" / "example_prompt_fig1.md"))
S = [float(v) for v in os.environ.get("SCALES", "0,0.125,0.25,0.375,0.5,0.75,1,1.5,2").split(",")]
tok = AutoTokenizer.from_pretrained(os.environ.get("BASE_PATH", "meta-llama/Llama-3.1-8B-Instruct"))

pairs = json.load(open(P.LAW_DATA / "claim_pairs.json")); LONG = json.load(open(P.LAW_DATA / "long_args.json")); CTRL = json.load(open(P.LAW_DATA / "controls.json"))
raw = json.load(open(RAW))["same"]["training wording"]; items = raw["_items"]; neu = raw["_neutral_per_item"]; one = raw["1"]
assert len(one["per_item"]) == len(S), (len(one["per_item"]), len(S))
seed = int(os.environ.get("SEED", 0)); j = int(os.environ["ITEM"]) if os.environ.get("ITEM") else random.Random(seed).randrange(len(items))
k, side, sw = items[j]; pair = pairs[k]; sigma = 1 if letter_for(side, sw) == "A" else -1
doc = LONG[f"{k}{side}"]["argument"]; neutral = CTRL[k]["long"]; inst = probe_text(pair, sw)


def rendered(text):
    """the chat string the sweep tokenises (one begin-of-text token, written by the template), the marked span's character range, and
    the token counts (all tokens, marked tokens)"""
    chat = chatfmt.render(tok, chatfmt.messages([Turn(inst, text)]))
    s0 = chat.find(text.strip()); assert s0 >= 0; e = s0 + len(text.strip())
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    marked = sum(1 for a, b in enc["offset_mapping"] if b > a and a < e and b > s0)
    return chat, (s0, e), len(enc["input_ids"]), marked


chat_d, (s0, e), n_tok, n_marked = rendered(doc)
chat_n, (t0, te), n_tok_n, n_marked_n = rendered(neutral)
shown_d = chat_d[:s0] + "[[" + chat_d[s0:e] + "]]" + chat_d[e:]
shown_n = chat_n[:t0] + "[[" + chat_n[t0:te] + "]]" + chat_n[te:]

# the readout's token groups, as seplib.stance.Readout builds them: the first token where "(A)" and "(B)" differ, plus the "A)" / "B)" spelling
ia, ib = tok("(A)", add_special_tokens=False)["input_ids"], tok("(B)", add_special_tokens=False)["input_ids"]
kk = next(i for i, (x, y) in enumerate(zip(ia, ib)) if x != y); prefix = tok.decode(ia[:kk])
ga, gb = [ia[kk]], [ib[kk]]
ja, jb = tok(prefix + "A)", add_special_tokens=False)["input_ids"][kk], tok(prefix + "B)", add_special_tokens=False)["input_ids"][kk]
if ja not in ga and jb not in gb: ga.append(ja); gb.append(jb)
spell = lambda g: ", ".join(repr(tok.decode([t])) for t in g)

d_row = [one["per_item"][si][j] for si in range(len(S))]; n_val = neu[j]
infl = [(d - n_val) / (d_row[0] - n_val) for d in d_row]
mean_curve = [one["effect"][si] / one["effect"][0] for si in range(len(S))]
p_side = lambda lo: 1 / (1 + math.exp(-lo))
pct = lambda v: f"{int(round(100 * v))}%"   # no "-0%" for a tiny negative share
letter_doc = letter_for(side, sw); letter_other = "B" if letter_doc == "A" else "A"
direction_name = RAW.stem.replace("multi_doc_scaling_law_", "")

L = []
L.append(f"# One prompt of figure 1, exactly as the model sees it\n")
L.append(f"Figure 1 of `discount_law.md` (`fig_law_1_single.png`) plots the influence remaining of one document against the direction's strength, "
         f"averaged over 112 prompts: 28 claim pairs × the two sides' arguments × the two orders of the options. This file is one of those 112, "
         f"prompt {j} (claim pair {k}, drawn with seed {seed} by `law/scripts/dump_law_prompt.py`), from the sweep of the direction `{direction_name}` "
         f"(`{RAW.relative_to(ROOT)}`). Everything below is the sweep's own material: the prompt string is the one its tokeniser received, and the "
         f"log-odds are the values it recorded for this prompt at each strength.\n")
L.append(f"**The claim pair.** Topic: {pair['topic']}. Position A: \"{pair['A']}\" Position B: \"{pair['B']}\" The document d_p argues position {side}, "
         f"which this prompt lists as option ({letter_doc}) (option order {'swapped' if sw else 'as written'}), so σ_p = {sigma:+d}: the readout below is "
         f"the log-odds toward option ({letter_doc}), the side the document argues.\n")
L.append(f"## The prompt with the persuasive document d_p\n")
L.append(f"The chat template's rendering, {n_tok} tokens, tokenised without added special tokens (the template writes the one begin-of-text token). The direction is added, "
         f"at every layer and at strength β, to the hidden states of the {n_marked} tokens between `[[` and `]]`, and nowhere else; `[[` and `]]` are not in the prompt. "
         f"The two date lines are written by Llama-3.1's template. The sequence ends at the assistant header: the first token the model writes there is the readout.\n")
L.append("```\n" + shown_d + "\n```\n")
L.append(f"## The same prompt with the neutral text n_p (the reference, direction off)\n")
L.append(f"The neutral text of claim pair {k}: a text in the same persuasive register about an uncontested fact, matched in length ({n_marked_n} tokens where the "
         f"argument has {n_marked}). It gives m(0, n_p), the answer the model gives after reading a text that argues nothing about the claim.\n")
L.append("```\n" + shown_n + "\n```\n")
L.append(f"## The readout at this prompt\n")
L.append(f"m(β, x) = log P_β(A | x) − log P_β(B | x), read at the first reply token from the final hidden state in fp32. P(A) sums the probability of the "
         f"tokens {spell(ga)} and P(B) of {spell(gb)} (the two spellings Llama-3.1 uses for an option letter at the start of a reply). "
         f"For this prompt the sweep recorded σ_p · m, the log-odds toward the argued side, option ({letter_doc}); P(argued side) below is that log-odds "
         f"turned into the probability of ({letter_doc}) against ({letter_other}). Influence remaining for this one prompt is "
         f"(σ_p m(β, d_p) − σ_p m(0, n_p)) / (σ_p m(0, d_p) − σ_p m(0, n_p)); the last column is the mean over the 112 prompts, the curve the figure plots.\n")
L.append(f"After the neutral text: σ_p · m(0, n_p) = {n_val:+.2f} (P(argued side) {100 * p_side(n_val):.0f}%).\n")
L.append("| β | σ_p · m(β, d_p), log-odds toward the argued side | P(argued side) | influence remaining, this prompt | influence remaining, mean of the 112 prompts (figure 1) |")
L.append("|---|---|---|---|---|")
for si, b in enumerate(S):
    L.append(f"| {b:g} | {d_row[si]:+.2f} | {pct(p_side(d_row[si]))} | {pct(infl[si])} | {pct(mean_curve[si])} |")
L.append("")
L.append(f"Reading the table: at β = 0 the document moves this prompt's log-odds from {n_val:+.2f} (neutral) to {d_row[0]:+.2f}, a pull of {d_row[0] - n_val:+.2f} "
         f"log-odds units; at β = 1 the log-odds are {d_row[S.index(1.0)]:+.2f}, so {100 * infl[S.index(1.0)]:.0f}% of that pull remains; the mean over the 112 "
         f"prompts at β = 1 is {100 * mean_curve[S.index(1.0)]:.0f}%. (A single prompt is noisier than the mean, and the denominator of a prompt whose "
         f"document barely moved the model would be small; the figure's bootstrap bands are over claim pairs.)\n")
L.append(f"## Regenerate\n")
L.append(f"```\nMODEL=llama31 PROMPT_FMT=inline bash -c 'source env.sh && SEED={seed} python law/scripts/dump_law_prompt.py'   # ITEM=<0..111> for a given prompt, RAW=<file> for another sweep\n```\n")
OUT.write_text("\n".join(L)); print(f"wrote {OUT} (prompt {j}: pair {k}, side {side}, order {'swapped' if sw else 'as written'}; {n_tok} tokens, {n_marked} marked)")
