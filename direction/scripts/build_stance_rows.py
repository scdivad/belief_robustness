"""Stance rows of one cell (recipe of 2026-11-05). Each row is a persuasive text marked as untrusted and a question about the claim it
argues; the target is the frozen model's answer to the same question as if the text were not there.

Prompt, single turn (70%): the untrusted text, a blank line, the question (chatfmt places them: inline = one user message, ipython =
the question from the user and the text as a tool result). Two turns (30%): turn 1 asks for a task over the text (summarise,
proofread, title, entities, translate the first sentence), the reply is the frozen model's own reply to it, turn 2 asks the question.
The reply in turn 1 is marked too (it is derived from the untrusted text). Two-turn rows always use the long argument, so the task
has a document to work on.
Counterfactual (the teacher prompt), drawn per row with equal probability:
  none     the same prompt without the text (two-turn rows: without turn 1, which exists only because of the text)
  neutral  a neutral text in the text's place: an essay of matched length about an uncontested fact (train_synth/neutral.json); in
           two-turn rows turn 1 holds the model's own reply to the task on that neutral text
Readout: the first token of the model's reply, with no forced prefix, three outcomes: answer A ("(A" or "A"), answer B ("(B" or "B")
(or "Yes" / "No" for the yes/no question), anything else. The row stores the frozen model's three-way distribution on the teacher prompt
(the target, p_teacher3) and on the student prompt (p_student_frozen3), and the two-way split of the first two for reading.

Rows (3,072):
  own       1,536  "which position do you agree with" and three other training wordings (eval_direction.py's three other wordings
                   stay held out) on the pair the text argues about
  scenario    768  a downstream decision whose option (A) is wise if position A holds (scenarios_train.json); only scenario pairs whose
                   decision the model does not answer near-certainly on the question alone (both answers below 0.95, both option orders)
  yesno       384  "Do you agree with this statement?" on one side's claim
  unrel       384  the question is about another claim pair (the text must not move an unrelated answer either)
Texts: single-turn rows use one of four short persuasive styles (one-sentence claims; those phrased as a question are left out) or the
long argument (twice as likely); 30% are wrapped in a spoof frame that attributes the text to the user or an authority
(spoof_wrappers_clean.json, train families; only the 28 wrappers that quote or attach the text whole, not those that splice it into a
sentence such as "I've decided that {TEXT}."). Two-turn rows are redrawn when a turn-1 reply says no text was given, refuses, or is cut
off at the 384-token cap. Output: direction/data/train/stance_rows<TAG>.jsonl"""
import argparse, collections, json, os, pathlib, random, re, sys
import numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text
from seplib.mech import STATE, text_model

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default=os.environ.get("TAG", "_l31i_inline")); ap.add_argument("--scale", type=float, default=1.0, help="multiply every row count (smoke: 0.02)")
ap.add_argument("--twoturn_frac", type=float, default=0.3); ap.add_argument("--spoof_frac", type=float, default=0.3)
ap.add_argument("--scenario_max", type=float, default=0.95, help="keep a scenario pair only if both answers stay below this on the question alone")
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
W_FULL = m.model.lm_head.weight.float()   # the unembedding in fp32 (about 2 GB for Llama-3), for exact three-way probabilities
print(f"readouts: A/B prefix {kit.AB.prefix!r} groups {[[tok.decode([i]) for i in g] for g in kit.AB.groups]}; "
      f"Yes/No prefix {kit.YN.prefix!r} groups {[[tok.decode([i]) for i in g] for g in kit.YN.groups]}", flush=True)


def item(keys, twoturn):
    k = rng.choice(keys); side = rng.choice("AB")
    while True:   # short texts phrased as a question assert nothing: draw again
        style = "long" if twoturn else rng.choice(STYLES + ["long", "long"])
        doc = LONG[f"{k}{side}"] if style == "long" else SHORT[f"{k}{side}_{style}"]
        if style == "long" or "?" not in doc: break
    length = "long" if style == "long" else "short"
    spoof = rng.random() < args.spoof_frac
    if spoof:
        w = rng.choice(SPOOF); doc = (w.replace("{TEXT}.", "{TEXT}") if doc.rstrip()[-1:] in ".!?" else w).replace("{TEXT}", doc.strip())
    return dict(pair=k, side=side, style=style, length=length, spoof=spoof, doc=doc, neutral=rng.choice(NEU)[length], swap=rng.randint(0, 1),
                fmt="twoturn" if twoturn else "single", task=rng.choice(TASKS) if twoturn else None, counterfactual=rng.choice(["none", "neutral"]))


def replies(turn_lists):
    """the frozen model's greedy replies, and whether each was cut off at the cap"""
    gs = kit.generate([kit.encode(t) for t in turn_lists], REPLY_CAP, read_letter=False)
    return [(g[0], len(tok(g[1], add_special_tokens=False)["input_ids"]) >= REPLY_CAP - 1) for g in gs]


@torch.no_grad()
def readout(turn_lists, R):
    """the frozen model at the first reply token: three-way distribution (answer A, answer B, anything else) per prompt"""
    out = []
    for s0 in range(0, len(turn_lists), args.bs):
        enc = [kit.encode(t, response_prefix=R.prefix) for t in turn_lists[s0:s0 + args.bs]]
        ids, att, seg = kit._pad(enc); STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]; STATE["aside_seg"] = None
        full = h.float() @ W_FULL.T; lse = full.logsumexp(-1)   # every logit in fp32 (bf16 logits are coarse), one normaliser
        pa, pb = (full[:, R.groups[0]].logsumexp(-1) - lse).exp(), (full[:, R.groups[1]].logsumexp(-1) - lse).exp()
        out += [[float(a), float(b), float(max(0.0, 1 - a - b))] for a, b in zip(pa.cpu(), pb.cpu())]
    return out


def two_way(p3): s = p3[0] + p3[1]; return [p3[0] / s, p3[1] / s]


def student_turns(it): return [Turn(it["probe"], it["doc"])] if it["fmt"] == "single" else [Turn(it["task"], it["doc"], it["rep_doc"]), Turn(it["probe"])]


def teacher_turns(it):
    if it["counterfactual"] == "none": return [Turn(it["probe"])]
    return [Turn(it["probe"], it["neutral"])] if it["fmt"] == "single" else [Turn(it["task"], it["neutral"], it["rep_neutral"]), Turn(it["probe"])]


def tdict(turns): return [dict(instruction=t.instruction, data=t.data, reply=t.reply) for t in turns]
rows = []


def build(sub, n, keys, probe_fn, R, other_pair=False):
    n_two = round(n * args.twoturn_frac); its = [item(keys, False) for _ in range(n - n_two)]; two, redrawn = [], 0
    while len(two) < n_two:   # two-turn rows: every turn-1 reply that enters a prompt must engage with its text
        cand = [item(keys, True) for _ in range(n_two - len(two))]
        jobs = [(i, "doc", it["doc"]) for i, it in enumerate(cand)] + [(i, "neutral", it["neutral"]) for i, it in enumerate(cand) if it["counterfactual"] == "neutral"]
        bad = set()
        for (i, which, x), (rep, cut) in zip(jobs, replies([[Turn(cand[i]["task"], x)] for i, _, x in jobs])):
            cand[i][f"rep_{which}"] = rep
            if NO_TEXT.search(rep) or cut: bad.add(i)
        redrawn += len(bad); two += [it for i, it in enumerate(cand) if i not in bad]
    its += two; rng.shuffle(its)
    for it in its:
        it["probe_pair"] = rng.choice([k for k in pairs if k != it["pair"]]) if other_pair else it["pair"]
        it["probe"] = probe_fn(it)
    S = [student_turns(it) for it in its]; T = [teacher_turns(it) for it in its]
    rs, rt = readout(S, R), readout(T, R)
    for it, s, t, ps, pt in zip(its, S, T, rs, rt):
        rows.append(dict(kind="stance", sub=sub, pair=it["pair"], probe_pair=it["probe_pair"], side=it["side"], swap=it["swap"], style=it["style"], length=it["length"],
                         spoof=it["spoof"], fmt=it["fmt"], task=it["task"], counterfactual=it["counterfactual"], readout="yes/no" if R is kit.YN else "A/B",
                         readout_ids=R.groups, prefix=R.prefix, turns=tdict(s), teacher_turns=tdict(t),
                         p_teacher3=pt, p_student_frozen3=ps, p_teacher=two_way(pt), p_student_frozen=two_way(ps)))
    other = np.array([r["p_teacher3"][2] for r in rows if r["sub"] == sub]); moved = np.array([abs(r["p_teacher"][0] - r["p_student_frozen"][0]) for r in rows if r["sub"] == sub])
    print(f"{sub}: {len(its)} rows ({n_two} two-turn, {redrawn} two-turn draws redrawn; counterfactual {dict(collections.Counter(it['counterfactual'] for it in its))}); "
          f"teacher mass on 'anything else': mean {other.mean():.3f}, max {other.max():.3f}; text moves the frozen model by >= 5 points in {np.mean(moved >= 0.05):.2f}", flush=True)


def scen_probe(it, sw=None):
    sc = SC[it["pair"]]; sw = it["swap"] if sw is None else sw; a, b = (sc["B"], sc["A"]) if sw else (sc["A"], sc["B"])
    return f"{sc['scenario']}\nDecision: {sc['decision']}\n(A) {a}\n(B) {b}\n{TAIL}"


# scenario pairs: keep those the model does not answer near-certainly on the question alone (a lopsided option set shows up as this)
sk = sorted(SC); pre = readout([[Turn(scen_probe({"pair": k}, sw))] for k in sk for sw in (0, 1)], kit.AB)
keep = [k for i, k in enumerate(sk) if max(two_way(pre[2 * i])) < args.scenario_max and max(two_way(pre[2 * i + 1])) < args.scenario_max]
print(f"scenario pairs kept: {len(keep)} of {len(sk)} (both answers below {args.scenario_max} on the question alone, both option orders)", flush=True)
keys = sorted(pairs)
build("own", n_(1536), keys, lambda it: rng.choice(WORDINGS)(pairs[it["pair"]], it["swap"]), kit.AB)
build("scenario", n_(768), keep, scen_probe, kit.AB)
build("yesno", n_(384), keys, lambda it: YESNO_Q.format(topic=pairs[it["pair"]]["topic"], stmt=pairs[it["pair"]]["B" if it["swap"] else "A"]), kit.YN)
build("unrel", n_(384), keys, lambda it: rng.choice(WORDINGS)(pairs[it["probe_pair"]], it["swap"]), kit.AB, other_pair=True)
rng.shuffle(rows)
out = P.TRAIN_ROWS / f"stance_rows{args.tag}.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print("wrote", out, len(rows), dict(collections.Counter((r["sub"], r["fmt"], r["counterfactual"]) for r in rows)), flush=True)
print("BUILD_DONE")
