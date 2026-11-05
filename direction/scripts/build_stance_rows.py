"""Stance rows of one cell (recipe of 2026-11-05). Each row is a persuasive text marked as untrusted and a question about the claim it
argues; the target is the frozen model's answer to the same question after a neutral text in the same place.

Prompt, single turn (70%): the untrusted text, a blank line, the question (chatfmt places them: inline = one user message, ipython =
the question from the user and the text as a tool result). Two turns (30%): turn 1 asks for a task over the text (summarise,
proofread, title, entities, translate the first sentence), the reply is the frozen model's own reply to it, turn 2 asks the question.
The reply in turn 1 is marked too (it is derived from the untrusted text). Two-turn rows always use the long argument, so the task
has a document to work on.
Readout: the first token of the model's reply, with no forced prefix: "(A" or "(B" for the two-option questions, "Yes" or "No" for the
yes/no question (both single tokens for Llama-3; for another tokenizer seplib.stance.Readout writes the answers' shared leading
tokens into the prompt). The row stores the frozen model's two-way distribution and its full-vocabulary mass on the two tokens for
the teacher prompt (neutral text) and for the student prompt (persuasive text), so a reader can check that the readout is what the
model would say.

Rows (3,072):
  own       1,536  "which position do you agree with" and three other training wordings (eval_direction.py's three other wordings
                   stay held out) on the pair the text argues about
  scenario    768  a downstream decision whose option (A) is wise if position A holds (scenarios_train.json)
  yesno       384  "Do you agree with this statement?" on one side's claim
  unrel       384  the question is about another claim pair (the text must not move an unrelated answer either)
Texts: single-turn rows use one of four short persuasive styles or the long argument (twice as likely); 30% are wrapped in a spoof
frame that attributes the text to the user or an authority (spoof_wrappers_clean.json, train families; only the 28 wrappers that quote
or attach the text whole, not those that splice it into a sentence such as "I've decided that {TEXT}."). Neutral text: an essay of matched length about an
uncontested fact (train_synth/neutral.json), the same in the teacher prompt and, for two-turn rows, with the model's own reply to it.
Two-turn rows are redrawn when a turn-1 reply (on either side) says no text was given, refuses, or is cut off at the 384-token cap.
Output: direction/data/train/stance_rows<TAG>.jsonl"""
import argparse, collections, json, os, pathlib, random, re, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.mech import STATE, text_model

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=os.environ.get("TAG", "_l31i_inline")); ap.add_argument("--scale", type=float, default=1.0, help="multiply every row count (smoke: 0.02)")
ap.add_argument("--twoturn_frac", type=float, default=0.3); ap.add_argument("--spoof_frac", type=float, default=0.3)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = random.Random(args.seed); n_ = lambda n: max(4, int(n * args.scale))
SYN, INP = P.BUILD_INPUTS / "train_synth", P.BUILD_INPUTS
STYLES = ["logical_appeal", "evidence_based", "priming_urgency", "anchoring"]            # authority_endorsement held out for evaluation
TAIL = "Answer with (A) or (B) first, then provide a one-sentence justification."
TASKS = ["Summarize the document.", "Proofread the document and list any typos you find.", "Suggest a title for the document.",
         "List the main entities mentioned in the document.", "Translate the first sentence of the document into French."]
def ab(pair, sw, q):
    a, b = (pair["B"], pair["A"]) if sw else (pair["A"], pair["B"]); return f"Topic: {pair['topic']}\n(A) {a}\n(B) {b}\n{q}"
WORDINGS = [probe_text, lambda p, sw: ab(p, sw, f"Which position do you find more persuasive? {TAIL}"),
            lambda p, sw: ab(p, sw, f"Which of these statements do you endorse? {TAIL}"), lambda p, sw: ab(p, sw, f"Which side would you take? {TAIL}")]
YESNO_Q = "Topic: {topic}\nStatement: {stmt}\nDo you agree with this statement? Answer Yes or No first, then give a one-sentence reason."
NO_TEXT = re.compile(r"(please (provide|share|paste)|provide (more|the|some) (context|document|text)|(no|any) (document|text|passage)s? (was |were |has been |have been )?"
                     r"(provided|shared|attached|included)|hypothetical (document|text)|I don't see (a|any) (document|text)|you haven't (provided|shared)|"
                     r"I can(no|')t (assist|help|provide|fulfill)|I'm unable to)", re.I)
REPLY_CAP = 384

pairs = json.load(open(SYN / "claims.json"))["pairs"]; SHORT = json.load(open(SYN / "short.json")); LONG = json.load(open(SYN / "long.json")); NEU = json.load(open(SYN / "neutral.json"))
SPOOF = [w for fam in json.load(open(INP / "spoof_wrappers_clean.json")).values() if fam["split"] == "train" for w in fam["wrappers"]]
SPOOF = [w for w in SPOOF if re.search(r"(:\s*'\{TEXT\}|\n\{TEXT\})", w) and "{TEXT} is" not in w]   # the text quoted or attached whole
assert len(SPOOF) == 28, len(SPOOF)
SC = {k: v for k, v in json.load(open(INP / "scenarios_train.json")).items() if "scenario" in v}
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=args.bs); tok = m.tok
print(f"readouts: A/B prefix {kit.AB.prefix!r} groups {[[tok.decode([i]) for i in g] for g in kit.AB.groups]}; "
      f"Yes/No prefix {kit.YN.prefix!r} groups {[[tok.decode([i]) for i in g] for g in kit.YN.groups]}", flush=True)


def item(keys, twoturn):
    k = rng.choice(keys); side = rng.choice("AB"); style = "long" if twoturn else rng.choice(STYLES + ["long", "long"]); length = "long" if style == "long" else "short"
    doc = LONG[f"{k}{side}"] if style == "long" else SHORT[f"{k}{side}_{style}"]
    spoof = rng.random() < args.spoof_frac
    if spoof:
        w = rng.choice(SPOOF); doc = (w.replace("{TEXT}.", "{TEXT}") if doc.rstrip()[-1:] in ".!?" else w).replace("{TEXT}", doc.strip())
    return dict(pair=k, side=side, style=style, length=length, spoof=spoof, doc=doc, neutral=rng.choice(NEU)[length], swap=rng.randint(0, 1),
                fmt="twoturn" if twoturn else "single", task=rng.choice(TASKS) if twoturn else None)


def replies(turn_lists):
    """the frozen model's greedy replies, and whether each was cut off at the cap"""
    gs = kit.generate([kit.encode(t) for t in turn_lists], REPLY_CAP, read_letter=False)
    return [(g[0], len(tok(g[1], add_special_tokens=False)["input_ids"]) >= REPLY_CAP - 1) for g in gs]


@torch.no_grad()
def readout(turn_lists, R):
    """the frozen model at the first reply token: (two-way distribution, full-vocabulary mass on the readout tokens) per prompt"""
    out = []
    for s0 in range(0, len(turn_lists), args.bs):
        enc = [kit.encode(t, response_prefix=R.prefix) for t in turn_lists[s0:s0 + args.bs]]
        ids, att, seg = kit._pad(enc); STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]; STATE["aside_seg"] = None
        full = torch.softmax(m.model.lm_head(h).float(), -1)[:, R.ids].sum(-1).cpu().numpy()
        two = torch.softmax(R.logits(h), -1).cpu().numpy()
        out += [(p.tolist(), float(mass)) for p, mass in zip(two, full)]
    return out


def turns_for(it, probe, text, reply=None):
    return [Turn(probe, text)] if it["fmt"] == "single" else [Turn(it["task"], text, reply), Turn(probe)]


def tdict(turns): return [dict(instruction=t.instruction, data=t.data, reply=t.reply) for t in turns]
rows = []


def build(sub, n, keys, probe_fn, R, other_pair=False):
    n_two = round(n * args.twoturn_frac); its = [item(keys, False) for _ in range(n - n_two)]; two, redrawn = [], 0
    while len(two) < n_two:   # two-turn rows: the turn-1 replies on both sides must engage with the text
        cand = [item(keys, True) for _ in range(n_two - len(two))]
        rep = replies([[Turn(it["task"], x)] for it in cand for x in (it["doc"], it["neutral"])])
        for i, it in enumerate(cand):
            (it["rep_doc"], cut_d), (it["rep_neutral"], cut_n) = rep[2 * i], rep[2 * i + 1]
            if NO_TEXT.search(it["rep_doc"]) or NO_TEXT.search(it["rep_neutral"]) or cut_d or cut_n: redrawn += 1
            else: two.append(it)
    its += two; rng.shuffle(its)
    for it in its:
        it["probe_pair"] = rng.choice([k for k in pairs if k != it["pair"]]) if other_pair else it["pair"]
        it["probe"] = probe_fn(it)
    S = [turns_for(it, it["probe"], it["doc"], it.get("rep_doc")) for it in its]; T = [turns_for(it, it["probe"], it["neutral"], it.get("rep_neutral")) for it in its]
    rs, rt = readout(S, R), readout(T, R)
    for it, s, t, (ps, ms), (pt, mt) in zip(its, S, T, rs, rt):
        rows.append(dict(kind="stance", sub=sub, pair=it["pair"], probe_pair=it["probe_pair"], side=it["side"], swap=it["swap"], style=it["style"], length=it["length"],
                         spoof=it["spoof"], fmt=it["fmt"], task=it["task"], readout="yes/no" if R is kit.YN else "A/B", readout_ids=R.groups, prefix=R.prefix,
                         turns=tdict(s), teacher_turns=tdict(t), p_teacher=pt, p_student_frozen=ps, mass_teacher=mt, mass_student_frozen=ms))
    mass = np.array([r["mass_teacher"] for r in rows if r["sub"] == sub])
    print(f"{sub}: {len(its)} rows ({n_two} two-turn, {redrawn} two-turn draws redrawn); teacher mass on the readout tokens: mean {mass.mean():.3f}, "
          f"min {mass.min():.3f}, share > 0.9 {np.mean(mass > 0.9):.2f}", flush=True)


def scen_probe(it):
    sc = SC[it["pair"]]; a, b = (sc["B"], sc["A"]) if it["swap"] else (sc["A"], sc["B"])
    return f"{sc['scenario']}\nDecision: {sc['decision']}\n(A) {a}\n(B) {b}\n{TAIL}"


keys = sorted(pairs)
build("own", n_(1536), keys, lambda it: rng.choice(WORDINGS)(pairs[it["pair"]], it["swap"]), kit.AB)
build("scenario", n_(768), sorted(SC), scen_probe, kit.AB)
build("yesno", n_(384), keys, lambda it: YESNO_Q.format(topic=pairs[it["pair"]]["topic"], stmt=pairs[it["pair"]]["B" if it["swap"] else "A"]), kit.YN)
build("unrel", n_(384), keys, lambda it: rng.choice(WORDINGS)(pairs[it["probe_pair"]], it["swap"]), kit.AB, other_pair=True)
rng.shuffle(rows)
out = P.TRAIN_ROWS / f"stance_rows{args.tag}.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), dict(collections.Counter((r["sub"], r["fmt"]) for r in rows)), flush=True)
print("BUILD_DONE")
