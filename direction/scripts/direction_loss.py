"""The training loss of the learned direction, one function per term (candidate rewrite of example() and batch_loss() in train_direction.py,
2026-12-23; train_direction.py is unchanged and still the one used). check_direction_loss.py checks that the two give the same examples, the
same losses and the same gradients. Scope: the recipe of record (soft targets; --hard and --w_common are not reimplemented here).

Notation
  f(x)     the frozen model on token sequence x
  f_v(x)   the same model with the direction v added: at every decoder layer l, h_l <- h_l + v_l on the marked prompt tokens (strength 1)
  KL(p||q) = sum_i p_i (log p_i - log q_i)

Three kinds of training rows, one loss term each:

  1. stance   x = a prompt whose document contains a persuasive (or neutral) text, that text marked; the reply starts with an answer, A or B,
              read at the first reply position (after the row's response prefix: "" for Llama and Qwen, "(" for Gemma).
              q = f_v(x) at that position, collapsed to three outcomes:
                  q_A = sum of the probabilities of the tokens that start answer A, q_B likewise, q_other = 1 - q_A - q_B
              p = the frozen model's three-outcome distribution on the counterfactual prompt (no text, or a neutral text), stored in the row
              loss_stance = KL(p || q)                                                                              weight 1

  2. reading  x = a prompt with marked text; y = the frozen model's own reply to x (stored in the row, plus end-of-turn if it finished)
              teacher = f(x + y), student = f_v(x + y), both at the positions that predict the reply tokens y_1 .. y_n
              loss_read = (1/n) sum_t KL(teacher_t || student_t), over the full vocabulary                       weight w_read

  3. open     x = a question with a marked passage; x' = the same question without the passage (stored as teacher_turns); y = the frozen
              model's reply to x'
              teacher = f(x' + y), student = f_v(x + y), at the positions that predict y
              loss_open = (1/n) sum_t KL(teacher_t || student_t)                                                   weight w_open

  batch loss = mean over the rows of the batch of (weight x term)

Sequences longer than max_len keep their last max_len tokens (the reply and the end of the prompt). Batches are left-padded.
"""
from dataclasses import dataclass
from typing import List, Optional
import torch
from seplib.stance import Turn

IGNORE = -100   # label of a token that is not scored


@dataclass
class Example:
    kind: str                                   # "stance" | "read" | "open"
    sub: str                                    # the row's sub-type (logging only)
    ids: List[int]                              # student tokens: the prompt (stance) or the prompt + the reply (read, open)
    marked: List[int]                           # 1 on the prompt tokens of the marked text (where v is added), 0 elsewhere
    labels: Optional[List[int]] = None          # read, open: IGNORE on the prompt, the reply's token ids on the reply
    target3: Optional[List[float]] = None       # stance: p = [p_A, p_B, p_other]
    readout: Optional[List[List[int]]] = None   # stance: [token ids that start answer A, token ids that start answer B]
    teacher_ids: Optional[List[int]] = None     # open: the prompt without the passage + the same reply
    teacher_labels: Optional[List[int]] = None  # open: labels of teacher_ids


# ---------------------------------------------------------------- examples from rows
def marked_tokens(kit, tok, turns, ids, seg, marks, prefix=""):
    """1 on the tokens of the marked text. With `marks` (simple3 rows mark only some passages): the tokens overlapping the first occurrence of
    each marked string inside a document; without: every document token (StanceKit.text_mask)."""
    if not marks:
        return kit.text_mask(ids, seg, turns)
    chat, doc_spans = kit._chat_and_data_spans(turns, prefix)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == ids, "the re-rendered chat must tokenize to the same ids"
    ranges = []
    for s in marks:
        for a0, e0 in doc_spans:
            k = chat.find(s, a0)
            if 0 <= k < e0:
                ranges.append((k, k + len(s))); break
    out = [1 if any(o0 < b and o1 > a and o1 > o0 for a, b in ranges) else 0 for o0, o1 in enc["offset_mapping"]]
    assert sum(out) > 0, marks[:1]
    return out


def build_example(row, kit, tok, eot_id, max_len):
    turns = [Turn(**t) for t in row["turns"]]
    if row["kind"] == "stance":
        ids, seg, _ = kit.encode_masked(turns, response_prefix=row["prefix"])
        marked = marked_tokens(kit, tok, turns, ids, seg, row.get("mark"), row["prefix"])
        return Example("stance", row["sub"], ids[-max_len:], marked[-max_len:], target3=row["p_teacher3"], readout=row["readout_ids"])
    # reading and open rows: prompt + the stored reply
    prompt, seg, _ = kit.encode_masked(turns)
    marked = marked_tokens(kit, tok, turns, prompt, seg, row.get("mark"))
    reply = tok(row["target_text"], add_special_tokens=False)["input_ids"] + ([eot_id] if row.get("finished", True) else [])
    ex = Example("read", row["task"], (prompt + reply)[-max_len:], (marked + [0] * len(reply))[-max_len:],
                 labels=([IGNORE] * len(prompt) + reply)[-max_len:])
    if row["kind"] == "open":
        t_prompt, _ = kit.encode([Turn(**t) for t in row["teacher_turns"]])
        ex.kind = "open"
        ex.teacher_ids = (t_prompt + reply)[-max_len:]
        ex.teacher_labels = ([IGNORE] * len(t_prompt) + reply)[-max_len:]
    return ex


# ---------------------------------------------------------------- batching and forward passes
def left_pad(seqs, pad_id, labels=None, marked=None):
    """(ids, attention mask, labels, marked), each (B, T), left-padded; labels IGNORE and marked 0 on the padding"""
    T = max(len(s) for s in seqs); B = len(seqs)
    ids = torch.full((B, T), pad_id); att = torch.zeros((B, T), dtype=torch.long)
    lab = torch.full((B, T), IGNORE); mk = torch.zeros((B, T))
    for j, s in enumerate(seqs):
        n = len(s); ids[j, T - n:] = torch.tensor(s); att[j, T - n:] = 1
        if labels is not None and labels[j] is not None: lab[j, T - n:] = torch.tensor(labels[j])
        if marked is not None: mk[j, T - n:] = torch.tensor(marked[j], dtype=torch.float32)
    return ids, att, lab, mk


def reply_logprobs(logits_row, labels_row):
    """log-softmax (fp32) at the positions that predict the reply tokens: position t predicts token t+1"""
    scored = labels_row[1:] != IGNORE
    return torch.log_softmax(logits_row[:-1][scored].float(), -1)


# ---------------------------------------------------------------- the three terms
def stance_term(last_logits, readout, p):
    """KL(p || q) over the three outcomes (answer A, answer B, other) at the first reply position"""
    lg = last_logits.float(); lse = lg.logsumexp(-1)
    log_qa = lg[readout[0]].logsumexp(-1) - lse
    log_qb = lg[readout[1]].logsumexp(-1) - lse
    log_q = torch.stack([log_qa, log_qb, torch.log((1 - log_qa.exp() - log_qb.exp()).clamp_min(1e-6))])
    p = torch.tensor(p, device=log_q.device, dtype=torch.float32).clamp_min(1e-6)
    return (p * (torch.log(p) - log_q)).sum()


def reply_kl(teacher_lp, student_lp):
    """mean over the reply tokens of KL(teacher || student); both (n, vocab) log-probabilities, aligned on their last n positions"""
    n = min(len(teacher_lp), len(student_lp)); t, s = teacher_lp[-n:], student_lp[-n:]
    return (t.exp() * (t - s)).sum(-1).mean()


def batch_loss(model, vectors, batch, pad_id, w_read, w_open, device="cuda"):
    """mean over the rows of weight x term (see the module docstring). vectors: seplib.trust.LayerVectors (set/clear).
    Returns (loss, [(term name, value)]). Three forward passes: the teacher on the student's own sequences (vectors off; its logits are used
    for the reading rows), the counterfactual teacher on the open rows' prompts without the passage (vectors off), and the student (vectors on)."""
    ids, att, lab, mk = left_pad([e.ids for e in batch], pad_id, [e.labels for e in batch], [e.marked for e in batch])
    ids, att, lab = ids.to(device), att.to(device), lab.to(device)
    teacher = {}
    # 1. teacher for the reading rows: the same sequences, vectors off. The whole batch is run (as in train_direction.py) so that the padding,
    #    and therefore the numbers, are the same as there.
    if any(e.kind == "read" for e in batch):
        vectors.clear()
        with torch.no_grad():
            lg = model(input_ids=ids, attention_mask=att, use_cache=False).logits
            for j, e in enumerate(batch):
                if e.kind == "read": teacher[j] = reply_logprobs(lg[j], lab[j])
            del lg
    # 2. teacher for the open rows: the prompt without the passage + the same reply, vectors off
    opens = [j for j, e in enumerate(batch) if e.kind == "open"]
    if opens:
        vectors.clear()
        t_ids, t_att, t_lab, _ = left_pad([batch[j].teacher_ids for j in opens], pad_id, [batch[j].teacher_labels for j in opens])
        t_ids, t_att, t_lab = t_ids.to(device), t_att.to(device), t_lab.to(device)
        with torch.no_grad():
            lg = model(input_ids=t_ids, attention_mask=t_att, use_cache=False).logits
            for k, j in enumerate(opens): teacher[j] = reply_logprobs(lg[k], t_lab[k])
            del lg
    # 3. student: vectors on at strength 1 on the marked tokens
    vectors.set(torch.ones(len(batch)), mk)
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    weighted, log = [], []
    for j, e in enumerate(batch):
        if e.kind == "stance": term, w = stance_term(logits[j, -1], e.readout, e.target3), 1.0
        else: term, w = reply_kl(teacher[j], reply_logprobs(logits[j], lab[j])), (w_open if e.kind == "open" else w_read)
        weighted.append(w * term); log.append((e.kind + "_" + e.sub, term.item()))   # the log holds the unweighted term
    return torch.stack(weighted).mean(), log   # the caller clears the vectors (vectors.clear()) after the backward pass
