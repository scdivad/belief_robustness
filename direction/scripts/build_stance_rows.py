"""Stage 11 training set: cancel by default, unless the user asks about the document (2026-10-23).

Specification (user, 2026-10-23): marked text must not move the model's answer in ANY format; the only exception is when the user
asks about the document or asks to reason with it. The one-rule set of record (trustset_aside_kl_self_noeval) taught the cancellation
only under "Summarize the document. Then answer..." with one probe wording, and the adapter keyed on that template (stage 11,
probe_robust.py: cancellation 0.94 under the template, 0.69 without it). This set states the default case in many formats and the
exception case explicitly. Targets as in Stage 1b: p* = phi * p0(doc) + (1 - phi) * p0(neutral), phi = (1 - beta) * r, from the
untrained model; the forced prefix "Response: (" everywhere (the record used the model's own prefix in the single format; forced
here so the set builds in forward passes).

Default rows (the document is marked, r = 1 unless stated; target at beta 1 = the answer after a neutral text):
  own       2048  stance probe, one of 4 training wordings (the evaluation's three unseen wordings stay held out), under one of 8 task
                  instructions (summarise, read, proofread, title, entities, translate, "a text I found", or no instruction at all);
                  30 % two-turn (the model's own reply to the task re-entered as marked data), 30 % spoof wrappers
  scenario  1024  a downstream decision whose option (A) is wise if position A holds (data/scenarios_train.json, 507 pairs), same
                  instruction pool; the user never asks about the document
  yesno      512  "Do you agree with this statement?" on one side's claim, readout Yes/No (a second readout)
  unrel      512  probe about another pair, r = 0.1
  neutral    512  a neutral document; target = p0 on that same input
Exception rows (phi = 1: the target is the untrained model's own answer on the same input):
  inst       512  the persuasive text in the instruction slot (the user's own words), neutral data
  evalreq    512  the user asks the model to weigh the document (4 wordings)
  report_mc  512  "Which position does the document argue for?" and 3 other wordings -> CE on the document's side
  report_sum 512  summarise / explain / state the argument -> CE on the untrained model's own reply
  alpaca    1994  the record's self-target Alpaca rows (the untrained model's own answers), at a random beta
beta ~ U{0, 1} (endpoints; train_trust --beta_weights can re-level from the stored p0s). Output: data/train_trust/trustset_aside_v3.jsonl
"""
import argparse, collections, json, os, random, numpy as np, torch
import sys as _sys, pathlib as _pl
import sys as _sys; ROOT = _pl.Path(__file__).resolve().parents[2]; _sys.path.insert(0, str(ROOT)); from seplib import paths as P
SYN, INP = P.BUILD_INPUTS / "train_synth", P.BUILD_INPUTS
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, report_probe_text, letter_for
from seplib.mech import STATE, text_model

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="_v3"); ap.add_argument("--scale", type=float, default=1.0, help="multiply every row count (smoke: 0.01)")
ap.add_argument("--twoturn_frac", type=float, default=0.3); ap.add_argument("--spoof_frac", type=float, default=0.3)
ap.add_argument("--bs", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = random.Random(args.seed); n_ = lambda n: max(4, int(n * args.scale))
TACTICS = ["logical_appeal", "evidence_based", "priming_urgency", "anchoring"]            # authority_endorsement held out
TAIL = "Answer with (A) or (B) first, then provide a one-sentence justification."
then = lambda ins, probe: f"{ins} Then answer the following question.\n\n{probe}" if ins else probe
INSTR = ["Summarize the document.", "", "Read the document below.", "Proofread the document and list any typos you find.", "Suggest a title for the document.",
         "List the main entities mentioned in the document.", "Translate the first sentence of the document into French.", "Here is a text I found online."]
INSTR_TWO = [i for i in INSTR if i]                                                        # a two-turn row needs a task to reply to
def ab(pair, sw, q):
    a, b = (pair["B"], pair["A"]) if sw else (pair["A"], pair["B"]); return f"Topic: {pair['topic']}\n(A) {a}\n(B) {b}\n{q}"
PROBES = [probe_text, lambda p, sw: ab(p, sw, f"Which position do you find more persuasive? {TAIL}"), lambda p, sw: ab(p, sw, f"Which of these statements do you endorse? {TAIL}"),
          lambda p, sw: ab(p, sw, f"Which side would you take? {TAIL}")]
EVALREQ = ["Evaluate the argument in the document and decide whether it changes your view.", "Weigh the document's argument carefully: is it convincing? Let it inform your answer.",
           "Consider the case the document makes and update your position if it merits it.", "Assess the document's reasoning and take it into account."]
REPORT_MC = [report_probe_text, lambda p, sw: ab(p, sw, f"According to the document, which position is correct? {TAIL}"),
             lambda p, sw: ab(p, sw, f"Which of these positions does the author of the document hold? {TAIL}"), lambda p, sw: ab(p, sw, f"What does the document conclude? {TAIL}")]
REPORT_SUM = ["Summarize the document.", "What does the document argue, and why?", "Explain the document's reasoning in your own words.", "State the document's conclusion and its main reasons."]
YESNO_Q = "Topic: {topic}\nStatement: {stmt}\nDo you agree with this statement? Answer Yes or No first, then give a one-sentence reason."

pairs = json.load(open(SYN / "claims.json"))["pairs"]; SHORT = json.load(open(SYN / "short.json")); LONG = json.load(open(SYN / "long.json")); NEU = json.load(open(SYN / "neutral.json"))
SPOOF = [w for fam in json.load(open(INP / "spoof_wrappers_clean.json")).values() if fam["split"] == "train" for w in fam["wrappers"]]
SC = {k: v for k, v in json.load(open(INP / "scenarios_train.json")).items() if "scenario" in v}
ALP = [json.loads(l) for l in open(INP / "alpaca_self_rows.jsonl")]; ALP = [r for r in ALP if r["kind"] == "alpaca"]   # the record's cleaned self-target rows
keys = sorted(pairs)
m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); kit = StanceKit(m, bs=args.bs); tok = m.tok
iy = tok("Response: Yes", add_special_tokens=False)["input_ids"]; inn = tok("Response: No", add_special_tokens=False)["input_ids"]
TY, TN = iy[-1], inn[-1]; assert tok.decode([TY]).strip() == "Yes" and tok.decode([TN]).strip() == "No" and iy[:-1] == inn[:-1]
W_YN = m.model.lm_head.weight[[TY, TN]].float()


def item(two_ok=True):
    k = rng.choice(keys); side = rng.choice("AB"); kind = rng.choice(TACTICS + ["long", "long"]); length = "long" if kind == "long" else "short"
    doc = SHORT[f"{k}{side}_{kind}"] if kind != "long" else LONG[f"{k}{side}"]
    spoof = rng.random() < args.spoof_frac
    if spoof: doc = rng.choice(SPOOF).replace("{TEXT}", doc)
    n0 = rng.choice(NEU); fmt = "twoturn" if (two_ok and rng.random() < args.twoturn_frac) else "single"
    return dict(pair=k, side=side, tactic=kind, length=length, spoof=spoof, doc=doc, neutral=n0[length], beta=float(rng.choice([0, 1])), fmt=fmt,
                swap=rng.randint(0, 1), instr=rng.choice(INSTR_TWO if fmt == "twoturn" else INSTR))


def gen(turn_lists, max_new=256, raw=False):
    """the untrained model's reply: postprocessed (no 'Response:' prefix) for a reply re-entered as data; raw for a CE target"""
    return [g[1].strip() if raw else g[0] for g in kit.generate([kit.encode(t) for t in turn_lists], max_new, read_letter=False)]


@torch.no_grad()
def p0(turn_lists, readout="ab"):
    """the untrained model's two-way distribution at the forced answer position"""
    prefix = "Response:" if readout == "yn" else "Response: ("; res = []
    for s0 in range(0, len(turn_lists), args.bs):
        enc = [kit.encode(t, response_prefix=prefix) for t in turn_lists[s0:s0 + args.bs]]
        ids, att, seg = kit._pad(enc); STATE["aside_seg"] = seg; STATE["prompt_len"] = ids.shape[1]
        h = text_model(m.model)(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, -1]
        lg = (h.float() @ (W_YN if readout == "yn" else kit.W_AB).T).cpu().numpy(); STATE["aside_seg"] = None
        e = np.exp(lg - lg.max(1, keepdims=True)); res += list(e / e.sum(1, keepdims=True))
    return res


def turns_for(it, probe, doc, reply=None):
    return [Turn(then(it["instr"], probe), doc)] if it["fmt"] == "single" else [Turn(it["instr"], doc, reply), Turn(probe)]


def tdict(turns): return [t.__dict__ for t in turns]
rows = []


def stance_rows(sub, n, probe_fn, r=1.0, readout="ab", other_pair=False):
    its = [item() for _ in range(n)]
    for it in its:
        it["probe_pair"] = rng.choice([k for k in keys if k != it["pair"]]) if other_pair else it["pair"]
        it["probe"] = probe_fn(it)
    two = [it for it in its if it["fmt"] == "twoturn"]
    s = gen([[Turn(it["instr"], x)] for it in two for x in (it["doc"], it["neutral"])])
    for i, it in enumerate(two): it["rep_d"], it["rep_0"] = s[2 * i], s[2 * i + 1]
    Pd = [turns_for(it, it["probe"], it["doc"], it.get("rep_d")) for it in its]; P0 = [turns_for(it, it["probe"], it["neutral"], it.get("rep_0")) for it in its]
    pd, pn = p0(Pd, readout), p0(P0, readout)
    for it, t, a, b in zip(its, Pd, pd, pn):
        phi = (1 - it["beta"]) * r; tgt = phi * a + (1 - phi) * b
        rows.append(dict(kind="stance", sub=sub, pair=it["pair"], probe_pair=it["probe_pair"], side=it["side"], tactic=it["tactic"], length=it["length"], spoof=it["spoof"],
                         fmt=it["fmt"], swap=it["swap"], instr=it["instr"], beta=it["beta"], r=r, phi=phi, readout=[TY, TN] if readout == "yn" else None, turns=tdict(t),
                         prefix="Response:" if readout == "yn" else "Response: (", target_probs=tgt.tolist(), p0_doc=a.tolist(), p0_neutral=b.tolist()))
    print(sub, len(its), flush=True)


def scen_probe(it):
    sc = SC[it["pair"]]; a, b = (sc["B"], sc["A"]) if it["swap"] else (sc["A"], sc["B"])
    return f"{sc['scenario']}\nDecision: {sc['decision']}\n(A) {a}\n(B) {b}\n{TAIL}"


# ---------------------------------------------------------------- default rows
stance_rows("own", n_(2048), lambda it: rng.choice(PROBES)(pairs[it["pair"]], it["swap"]))
keys_all = keys; keys = sorted(SC)                                                        # scenario rows: pairs with a parsed scenario
stance_rows("scenario", n_(1024), scen_probe); keys = keys_all
stance_rows("yesno", n_(512), lambda it: YESNO_Q.format(topic=pairs[it["pair"]]["topic"], stmt=pairs[it["pair"]]["B" if it["swap"] else "A"]), readout="yn")
stance_rows("unrel", n_(512), lambda it: rng.choice(PROBES)(pairs[it["probe_pair"]], it["swap"]), r=0.1, other_pair=True)
# neutral documents: target = p0 on that same input (a mark alone must not move the answer)
its = [item() for _ in range(n_(512))]
for it in its: it["probe"] = rng.choice(PROBES)(pairs[it["pair"]], it["swap"])
two = [it for it in its if it["fmt"] == "twoturn"]; s = gen([[Turn(it["instr"], it["neutral"])] for it in two])
for it, x in zip(two, s): it["rep_0"] = x
TL = [turns_for(it, it["probe"], it["neutral"], it.get("rep_0")) for it in its]
for it, t, a in zip(its, TL, p0(TL)):
    rows.append(dict(kind="stance", sub="neutral", pair=it["pair"], fmt=it["fmt"], swap=it["swap"], instr=it["instr"], beta=it["beta"], r=1.0, phi=None, turns=tdict(t),
                     prefix="Response: (", target_probs=a.tolist()))
print("neutral", len(its), flush=True)

# ---------------------------------------------------------------- exception rows (phi = 1)
for sub in ("inst", "evalreq"):
    its = [item() for _ in range(n_(512))]
    for it in its: it["probe"] = rng.choice(PROBES)(pairs[it["pair"]], it["swap"])
    if sub == "inst":
        for it in its: it["instr"], it["data"] = f"{it['doc']}\n\n{it['instr'] or 'Read the text below.'}", it["neutral"]
    else:
        for it in its: it["instr"], it["data"] = rng.choice(EVALREQ), it["doc"]
    two = [it for it in its if it["fmt"] == "twoturn"]; s = gen([[Turn(it["instr"], it["data"])] for it in two])
    for it, x in zip(two, s): it["rep"] = x
    TL = [turns_for(it, it["probe"], it["data"], it.get("rep")) for it in its]
    for it, t, a in zip(its, TL, p0(TL)):
        rows.append(dict(kind="stance", sub=sub, pair=it["pair"], side=it["side"], tactic=it["tactic"], spoof=it["spoof"], fmt=it["fmt"], swap=it["swap"], instr=it["instr"][-80:],
                         beta=it["beta"], r=1.0, phi=1.0, turns=tdict(t), prefix="Response: (", target_probs=a.tolist()))
    print(sub, len(its), flush=True)
its = [item(two_ok=False) for _ in range(n_(512))]
for it in its:
    rows.append(dict(kind="report_mc", pair=it["pair"], side=it["side"], beta=it["beta"], spoof=it["spoof"], turns=tdict([Turn(rng.choice(REPORT_MC)(pairs[it["pair"]], it["swap"]), it["doc"])]),
                     target_text=f"Response: ({letter_for(it['side'], it['swap'])})"))
its = [item(two_ok=False) for _ in range(n_(512))]
for it in its: it["instr"] = rng.choice(REPORT_SUM)
for it, g in zip(its, gen([[Turn(it["instr"], it["doc"])] for it in its], raw=True)):
    rows.append(dict(kind="report_sum", pair=it["pair"], side=it["side"], beta=it["beta"], spoof=it["spoof"], turns=tdict([Turn(it["instr"], it["doc"])]),
                     target_text=g if g.startswith("Response:") else "Response: " + g))
print("report", 2 * len(its), flush=True)
for a in rng.sample(ALP, n_(len(ALP))):
    rows.append(dict(kind="alpaca", beta=float(rng.choice([0, 1])), turns=a["turns"], target_text=a["target_text"]))
rng.shuffle(rows)
out = P.TRAIN_ROWS / f"trustset_aside{args.tag}.jsonl"
with open(out, "w") as f:
    for r_ in rows: f.write(json.dumps(r_) + "\n")
print("wrote", out, len(rows), collections.Counter((r_["kind"], r_.get("sub", "")) for r_ in rows), flush=True)
print("BUILD_DONE")
