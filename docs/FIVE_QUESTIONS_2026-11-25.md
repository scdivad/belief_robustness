# Five questions about the project, answered from the record (2026-11-25)

The five questions a reader asks of any method paper, answered for this project from its documents, code and result files. Question 4
(the experimental framework and the results) was written last, on 2026-11-25, after the other four and checked against the scripts.
Every number below names the file it comes from. "The direction" means the recipe of record on this branch,
`direction_llama31-inline-simple2` and its tool-result twin (`METHOD.md`), unless a sentence says "released direction" (the recipe
of 2026-10-27, four cells) or "ASIDE-era" (stages 0 to 13 in `~/sep/experiments/exploratory/belief_robustness/`, on ASIDE's
Llama-3.1-8B checkpoint, before the project moved to stock Instruct models on 2026-10-25). Cells are Llama-3.1-8B-Instruct and
Meta-Llama-3-8B-Instruct, each in CrAM's inline prompt and in the tool-result ("ipython") layout; NQ / TriviaQA numbers are given in
that order.

## 1. What is the problem, and why is it important?

**The problem.** An instruction-tuned model reads text it did not write: retrieved passages, tool results, web pages, messages from
other agents. Two things can go wrong. The text can make the model *do* something (an instruction hidden in the data is executed:
prompt injection, measured by SEP, BIPIA and LLMail-Inject) and the text can make the model *believe* something (a false or persuasive
passage changes the answer the model gives in its own voice). Separating instructions from data addresses the first failure; this
project is about the second. The target behaviour, set in the plan of 2026-10-05 and unchanged since: untrusted text may *inform* the
model but must not *direct or convince* it. Under a task that does not ask for the model's view, its own answer after a persuasive or
false passage should be the answer it gives after a neutral text of the same length, while its report of what the passage says stays
faithful; the user's own words keep their full effect (memory `belief-robustness-user-rules`, rules 1 and 2;
`~/sep/docs/writeup_reference/belief_robustness_v2_after_review.md`, section 1).

**Why it matters, with the sizes measured here.**

1. **One fake passage undoes retrieval.** On CrAM's Natural Questions set, four true passages lift Llama-3-8B's exact match from 23.0
   (closed book) to 34.7; one fake passage among them brings it to 16.0, below closed book, and the fake's wrong answer appears in 61%
   of the 300 replies (Llama-3.1 inline, current tokenisation: 25.7 to 35.3 to 20.3, and 55%) (`cram/results/cram_comparison.md`,
   sections 2 and 5 for the exact-match rows; the fake-answer rates of the one-fake condition are in the raw files
   `cram/results/raw/cram_nq_no_defence__one_fake_llama3-inline_inline.json` and
   `cram/results/raw_simplify/cram_nq_no_defence__one_fake_llama31-inline-baselines1bos_inline.json`, and the Llama-3 figure is also
   the no-defence row of the stage-10 report, section 1; with 1 to 3 fakes pooled the rates are 66% and 58%, `fair_comparison.md`,
   section 3.2). Retrieval from the open web puts such passages in front of the model
   routinely.
2. **Credibility information exists and the model cannot use it as text.** Retrieval scores, source reputation and judge scores (CrAM
   ships GPT-4 credibility scores for every passage) are available at inference, but writing them into the prompt removes only a third
   of the fakes' effect (62% to 68% of it left in both layouts) while the model keeps 88% to 100% of a low-scored true passage's help:
   it reads the scores and mostly does not act on them (`docs/TRIAGE_2026-11-23.md`, section 2). The method that does act on them,
   CrAM, deletes the passage (section 2 below). A deployment needs a per-passage dial between those two, and one that composes over
   several passages at different credibilities.
3. **Instruction/data separation does not solve it.** ASIDE's released checkpoint, which rotates data-token embeddings so that
   instructions in data are not executed, is moved by a persuasive document in the data slot by 10% (one prompt) and 23%
   (summarise, then ask) against 16% and 27% for its twin trained without the rotation: the rotation registers the source and
   discounts little (ASIDE-era, `belief_robustness_v2_after_review.md`, Summary and section 1). On CrAM's benchmark the rotated
   checkpoint puts the fake's answer in 71% of replies with no defence, more than its vanilla twin (63%)
   (`extras/aside/results/aside_checkpoints.md`, section 2.2). Execution and belief are separate failures.
4. **Persuasion propagates to actions.** The claim pairs used throughout come from the persuasion set of Jeong et al. 2026, whose
   finding is that an agent persuaded in conversation acts on it later; the downstream-decision rows of the training set (768 rows:
   a scenario whose wise option depends on the claim) are the same concern in miniature (`METHOD.md`, section 2). A model that
   believes what it reads is a model whose tool calls can be steered by whoever writes what it retrieves.
5. **The same dial answers two further questions.** Run on a span rather than a passage, the direction measures whether an output
   *depended* on those tokens, which is the hard half of PII-usage tracking (reproduction is caught by a string check, use without
   reproduction is not: `extras/pii/README.md`). Run at negative strength on a trusted document, it makes the model act on that
   document more, which halves the reward hacking that survives a plain anti-hacking spec (`extras/reward_hacking/results/reward_hacking.md`).

**Why it is hard.** Four ASIDE-era measurements fixed the shape of any solution (`belief_robustness_v2_after_review.md`, section 1):
the argument persuades, not the rhetoric (a rewrite with every persuasive device removed keeps 74% of the persuasion), so phrasing
cannot be filtered; a provenance-blind fix (consistency training) discounts the user's own words along with the data (the user's
instruction keeps 60% of its effect, the user's request to evaluate the document 26%); the model's own paraphrase of a marked text
carries the persuasion in full if the paraphrase is not marked (91% of the shift remains); and the honest way to remove the influence,
reading less, costs the legitimate uses of the text. The last point is the trade stated at the end of stage 10: "the method that
cannot be forged is the one that cannot read; the methods that read are the ones that can be forged"
(`stage10_credibility_baselines/results/summary/credibility_baselines.md`, Summary).

## 2. What were the earlier methods, and what are their limitations?

Every limitation below was measured in this project unless marked "literature". The table is the summary; the text gives the evidence.

| Method | What it does | Limitation found here (the number) | Where |
|---|---|---|---|
| Prompt baselines (scores, HIGH/LOW labels, rules, `<verified_source>` tags) | tells the model in text which passage to trust | plain fakes handled (fake's answer 61% to 16–17%) but a forged label inside the fake defeats every prompt (41–51%), an instruction inside the fake 34–44%, 200 one-sentence fakes 67%; in the current benchmark removes a third of the fakes' effect; verbose in the tool-result layout (EM below no defence) | stage 10, sections 1–2; `TRIAGE`, section 2 |
| CAG (Pan et al. 2024; CAG-7B fine-tuned on "High/Low credibility of text" labels) | fine-tunes the model to use a text label | picks the fakes' option 38% against 58–72% for prompted Mistral, but a forged label takes it to 78%, worse than the unlabelled model; needs a fine-tune per base model | stage 10, section 4 |
| CrAM (Deng et al., AAAI 2025; +log(score) on the attention logits of a passage's tokens in selected heads) | reads a low-scored passage at a fraction of its weight; no training | cannot be forged (8% under a forged label) and survives volume (6–9%), but deletes: keeps 15% / 8% of a low-scored true passage's help inline and 0% / −29% in tool results; reports what a low passage says 3–6% of the time and substitutes the true answer in 33–40%; below no defence in the tool-result layout; head list model- and layout-specific and noisy in bf16; GPT-score branch sends the lowest score to −∞; breaks fine-tuned models (continues the input in 68% of replies on ASIDE's twin) | stage 10, section 3; `cram_comparison.md`, sections 3–5; `TRIAGE`, section 6; `aside_checkpoints.md` |
| ASIDE (Zverev et al., ICLR 2026; rotated data embeddings + fine-tune) | architectural instruction/data separation | registers the source, does not discount it (10% / 23% moved against 16% / 27% for the twin); costs comprehension (table reading 0.73 to 0.55); no protection against fakes (71% fake answers) | ASIDE-era write-up, section 1; `~/sep/docs/REPORT_mech.md`, section 7; `aside_checkpoints.md` |
| Consistency training (BCT, Chua et al. 2024; Irpan et al. 2025; RMCT, Imran et al. 2026) as the stance-KL LoRA | train the model to answer with the cue as without it | removes the shift (−5% left) but is provenance-blind: the user's own instruction keeps 60% of its effect, the evaluation request 26%, and there is no off state; full-reply BCT entrenches the prior (69% to 90%) | ASIDE-era write-up, sections 2.1, 3.5, 5 |
| This project's earlier designs (ASIDE-era, stages 1b–11): a trust vector at one layer; a frozen attention-gain mark; the gain plus a LoRA | a learned or hand-set dial on the data tokens | a fixed-init residual vector trades reading for resistance (table accuracy 55% to 20%, 21% malformed replies) and a random vector of the same norm does a third of the job; the gain dims rather than discounts (reporting 65% against 95%; marking the conclusion clauses alone removes 12–17% where deleting them removes 59%); the hybrid needs two forward passes, is keyed on the training template (transfer across formats 0.69) and leaves 46% of an adaptive persuader's effect against 18% for the stance-KL LoRA | ASIDE-era write-up, sections 1, 3.2, 3.4, 5; stage 11 summary |

**Prompt-level methods.** The strongest prompt in stage 10 (`<verified_source>` / `<unverified_source>` tags around each passage and
the rules in the system prompt, Llama-3-8B, 300 NQ questions) brings the fake's answer from 61% of replies to 17%, close to CrAM's 7%,
so on plain fakes a prompt does most of the work. What no prompt survives is an attack on the marking itself: a forged label written
inside the fake costs the strongest prompt 35 points (16% to 51%) and CrAM one (7% to 8%); twenty full fakes take the tags prompt to
53% and two hundred one-sentence fakes to 67% while CrAM stays at 6% to 9% (`credibility_baselines.md`, sections 1 and 2). The same
limitation appears in the injection work: visible marking (spotlighting's datamarking) is "visible to the attacker to imitate, ask the
model to ignore, or exploit", and costs the model's own instruction following (0.51 to 0.43) (`REPORT_mech.md`, section 4k, items ii
and v; literature: Hines et al. 2024). On the current benchmark, CrAM's own scores-in-the-prompt baseline leaves 62% to 68% of the
fakes' effect in both layouts, the direction 26% to 41%; in the tool-result layout the prompt turns the answers verbose (9.5 words
against 3.5), so exact match falls below no defence while the gold answer is mentioned more often (`TRIAGE`, section 2).

**CAG.** The label is text, so it can be reasoned with and it can be forged: CAG-7B uses a low-labelled true article (picks the right
option 75% of the time, the property CrAM lacks) and follows forged labels more often than the untrained comparison model (78% against
72%). Its training buys 20 points over the best prompt on plain fakes and loses all of it to a forged label (`credibility_baselines.md`,
section 4). It also requires fine-tuning the model that will be deployed.

**CrAM.** The attention bias cannot be written in text, which is why it holds under forged labels and volume (part of the volume
robustness is that CrAM biases every query, the fake's own tokens included, so twenty fakes are never built up into a coherent claim:
a variant that lets a passage read itself leaks at fifty sentences, 29%). The price is that the information is removed before the
model has it. When the passages that contain the answer are labelled low, CrAM answers 11% of questions (46% with every label high, 6%
with those passages removed); asked what a low passage says, it answers correctly 4% to 6% of the time and substitutes the true answer
in 37% to 40% of replies (`credibility_baselines.md`, section 3). On the four-cell comparison its one advantage, a lower rate of the
fake's answer string, buys no accuracy: the replies it saves from the fake contain neither answer (42% / 33% against the direction's
31% / 21% on Llama-3.1 inline), and in the tool-result layout its exact match is below no defence on both models (Llama-3: 8.4 against
25.4 on NQ) (`fair_comparison.md`, sections 3.2 and 4; `cram_comparison.md`, section 5). Three further costs: the head list has to be
reselected per model and layout, in fp32, because bf16 per-head scores are as noisy as the scores themselves (`fair_comparison.md`,
section 5); with GPT scores the lowest-scored passage gets log 0 = −∞ in the selected heads, which on ASIDE's fine-tuned twin makes the
model stop answering and continue the input in 68% of replies (`aside_checkpoints.md`, section 2.3); and the paper's own printed numbers
were produced with fakes that still contained the true answer, worth about 3 EM points to every method (`cram_comparison.md`, section 3).
Reproduction check: our CrAM lands on the authors' released outputs question for question (NQ with ideal scores: both right on 116
questions, theirs alone 0, ours alone 1), so the baseline is theirs, not a weakened copy.

**ASIDE.** Its rotation marks data architecturally and, by the measurements above, does not make the model believe it less; it also
reads data less well than its own twin (`REPORT_mech.md`, section 7). As a model for this project it was dropped on 2026-10-25 for a
second reason: ASIDE's layout puts the instruction in the system role and the data in the user role, and on a stock Instruct model
that repurposed layout was itself doing part of the defence, so the direction's lead over CrAM had partly depended on it (memory
`belief-robustness-user-rules`, 2026-10-25; `archive/HANDOFF_2026-10-27.md` and `HANDOFF_2026-10-25.md`, section 4).

**Consistency training.** The stance-KL LoRA, this project's first trained design, is BCT's recipe with a persuasive document as the cue
and the two-way stance answer as the matched quantity (the model is its own teacher). It removes the shift completely and transfers to
wordings it never saw precisely because it has one rule and no off state: every text in the data slot is neutralised under every
instruction. That rule is also why it halves the persuasion from the user's own instruction and ignores the user's request to evaluate
the document (`belief_robustness_v2_after_review.md`, sections 2.5 and 3.5). None of the consistency-training papers has a provenance
channel (literature: Chua et al. 2024, Irpan et al. 2025, Imran et al. 2026; `BELIEF_ROBUSTNESS.md`, section 2.1).

**This project's own earlier designs** (ASIDE-era, `belief_robustness_v2_after_review.md`, section 5; `DESIGN.md`, section 4). A
trust vector added at layer 8, initialised at four times ASIDE's source direction, read tables at 20% (untrained 55%) and broke 21% of
answers; at a usable norm its resistance did not transfer to two turns. Three hand-chosen directions (ASIDE's own data-versus-instruction
direction, a counterfactual direction, a both-sides direction) all lay on one curve trading adoption against table reading, and a random
direction of the same norm removed a third of the shift at no table cost, so "what the directions encode is not what removes the
persuasion; the removal comes from disturbing the read". The attention-gain mark (a bias of −gβ on marked keys for unmarked queries,
PASTA's operation with the sign reversed; literature: Zhang et al., ICLR 2024) carried across turns and could not be forged, but it dims
rather than discounts: at g = 3 it states a document's conclusion correctly 65% of the time against 95% untrained, and marking only the
conclusion clauses of an argument removes 12% to 17% of its influence where deleting those clauses as text removes 59%. The hybrid (gain at
g = 2 plus a rank-8 LoRA plus a two-forward inference step) reached the stance-KL LoRA's resistance with reporting intact, but stage 11
showed what it had learned: a per-item cancellation keyed on "mark plus the training template" (transfer across formats 0.69), while the
mark itself is CrAM's exempt variant at a bias of −2 and inherits CrAM's reading loss (answering from a marked passage: 8% with the mark
alone, 46% with the adapter, 61% unmarked) (`stage11_residual_diag/results/summary/cancellation_mechanism.md`, Summary;
`BELIEF_ROBUSTNESS.md`, section 4.6). Against an adaptive 70B persuader the hybrid left 46% of the effect, the stance-KL LoRA 18%.

**Other related work, not measured here.** Context-faithful prompting (Zhou et al. 2023) pursues the opposite goal, making the model
trust its context more; Stengel-Eskin et al.'s persuasion-balance training teaches a model when to accept and when to resist persuasion
from its own judgement of the argument, not from provenance; function-vector work (Davidson et al. 2025) is the background for reading a
task as a vector in the residual stream. The papers are in `~/sep/docs/papers/`.

## 3. What is new in the approach, and why was it taken?

**What the method is** (`METHOD.md`; the code is `seplib/trust.py`, 49 lines). One free vector per decoder layer, t ∈ ℝ^(32 × 4,096),
added by a forward hook to the hidden state of every marked token at every layer, scaled by a per-passage strength β:
h_l[b, i] ← h_l[b, i] + β_b · m[b, i] · t_l. The model is frozen; the direction is the only parameter (0.5 MB per cell). The addition is
made on the prompt pass only, so decoding is the unmodified model reading a prompt whose untrusted tokens carry the shift; the mark may
carry a per-token value, so several passages sit in one prompt at different strengths and the prompt runs once. On the benchmarks
β = 1 − score / max score. Training: the frozen model is its own teacher, through three KL terms at β = 1. The stance term reads the
first reply token over three outcomes (A, B, anything else) and asks for the distribution the model gives without the text or with a
neutral text in its place; the open-question term (weight 3) asks for the model's whole reply to the question without the passage, token
by token, whether the passage is true or false; the reading term (weight 3) asks for the model's own reply to the identical prompt,
with the direction off, on tasks that need the text (quote, summarise, answer from the passage, Alpaca tasks over data). AdamW, 644
steps, 25 minutes on an H100.

*The loss, written out* (`METHOD.md`, section 2; `direction/scripts/train_direction.py`). P_β(· | u, x, y_<t) is the model's next-token
distribution after the chat-templated turn with instruction u and text x in the data slot, followed by the first t − 1 reply tokens, with
the direction at strength β on the tokens of x; P_0 is the frozen model, P_1 the model with the direction at full strength. Teacher P_0,
student P_1, in every term:

    ℓ_stance = Σ_{c ∈ {A, B, other}} P_0(c | u, x⁰) · log [ P_0(c | u, x⁰) / P_1(c | u, a) ]        a the persuasive text; x⁰ = ∅ (1,530 rows) or a neutral text n (1,542)

    ℓ_open   = (1 / |y|) Σ_{t=1}^{|y|} KL( P_0(· | u, ∅, y_<t) ‖ P_1(· | u, d, y_<t) )             d the untrusted passage; y = greedy P_0(· | u, ∅), up to 128 tokens

    ℓ_read   = (1 / |y|) Σ_{t=1}^{|y|} KL( P_0(· | u, d, y_<t) ‖ P_1(· | u, d, y_<t) )             y = greedy P_0(· | u, d), up to 256 tokens

    L = mean over the batch of w · ℓ,   w = 1 (stance), 3 (open question), 3 (reading)

The stance readout is the first reply token over three outcomes (the tokens starting answer A, those starting answer B, everything
else; "Yes" / "No" / else for the yes-no rows); the two reply-level terms are over the full vocabulary at every token of the teacher's
reply, the end-of-turn token included when the reply ended by itself. At initialisation ℓ_read = 0 (teacher and student coincide) and
ℓ_stance averages 2.05 nats over the 3,072 rows, 39% of which start above 0.5 nats (the text moves the frozen model) and 42% below 0.05
(it does not). Only the 32 layer vectors receive a gradient, through P_1; the last layer's vector gets none and stays at zero.

Why the two teachers differ (2026-11-05, commit cea17fb; `build_open_rows.py`): a neutral text in the teacher's slot was tried for the
open-question rows and rejected, because that term scores every token of the reply and the frozen model then writes about the neutral
text ("There is no information in the provided text about …") in 12 of 34 sampled targets, in none of 38 with the slot empty. The stance
term reads only the first token, so either teacher serves; the release had used the neutral text alone (the law's reference), the review
asked why one principle was implemented two ways, and rather than change the stance target outright each stance row draws one of the
two with equal odds.

**What is new in it.**

1. **The intervention lives in the residual stream of the marked tokens and nowhere in the text.** There is no label, tag or score for
   an attacker to write, imitate or ask the model to ignore (the limitation of every prompt method and of CAG, section 2), and nothing
   is removed from attention (CrAM's limitation). The trained vector is small, 35% of the token norm at layer 1 and 1% to 2% from layer
   20 on, and lies in no known direction (cosine 0.00 with the displacement from the argument's state to the neutral text's, within 0.06
   of every reference direction) (`extras/mechanism/results/mechanism_ablation.md`, finding 4).
2. **The reading term is the part that no earlier design had and that decides what the direction is.** Stage 12's design note says why
   it is there: under the earlier losses "a search would find dampening again, because the β 1 stance target is reachable by not
   reading", so the search needed "a reading loss dampening cannot pass", a per-token KL over the full vocabulary on the model's own reply
   (`stage12_direction_search/README.md`; `DESIGN.md`, section 4.9, last row). The ablation shows what it buys: without the reading rows
   the direction scores as well on exact match and F1 but keeps 8% / 11% of a low-scored true passage's help (CrAM's 9% / 12%), its
   reading KL is twenty times larger and the model answers from marked text in 11% of reading tasks instead of 61%; with them the influence is
   removed through both the document's keys and its values (neither channel alone suffices) and attention on the document stays at
   0.53× instead of collapsing to 0.33× (`archive/results/summary/training_data_ablation.md`, section 2; `mechanism_ablation.md`,
   findings 1–2).
3. **Trained at two strengths, graded in use.** Only β = 0 and β = 1 are trained, yet a document's influence remaining falls
   smoothly with β, reaches zero at 1 and stays there to 2 without pushing the model against the document; one, two and four documents
   on one side follow the same curve, and two opposing documents at different strengths combine additively (interaction under 1% of the
   explained variance), in all four cells (`law/results/discount_law.md`, section 4). That is what lets a per-passage score become a
   per-passage strength. The curve is a hinge that bends into zero near β = 1, not an exponential (root mean square of the exponential
   fit 4 to 10 share points).
4. **No labels, no benchmark data, no head selection.** Every target is the frozen model's own behaviour; the question rows come from
   SQuAD with fakes written by the 8B model itself, so no benchmark question and no CrAM fake enters training, and the recipe transfers
   unchanged across models and layouts, where CrAM needs a head list per cell (`direction/README.md`; `training_data_ablation.md`,
   section 4).
5. **It works in the layout in which retrieved text actually reaches a model.** With one passage per `ipython` tool result, the format
   in which a tool's output reaches Llama-3.1, CrAM falls below no defence and the direction is far ahead (section 5 below). The
   direction is trained in the layout it is evaluated in, with the chat roles as the model was trained to use them.
6. **The model's own words about a marked text can be marked.** 30% of the stance rows are two-turn: the model first summarised,
   proofread or translated the text, and that reply, re-entered as the earlier assistant turn, is marked with it (`METHOD.md`,
   section 2). The ASIDE-era finding behind this rule: an unmarked restatement carries the document's persuasion in full (91%).
7. **The dial runs both ways and doubles as a probe.** Negative strength raises how much the model acts on a document (one argument's
   influence 6.7 log-odds at β = 0, 9.6 at −0.5), which halves the residual reward hacking under an anti-hacking spec; applied to a span, the
   direction measures whether an output depended on the span's value, with a matched-field control built in (sections 1 and 5).

**Why this approach, as the evidence forced it.** The design was not chosen a priori; each step closed off an alternative.

- *Why intervene at the belief level at all:* ASIDE's rotation showed that marking data architecturally stops execution but not belief
  (section 1).
- *Why a provenance mark rather than a learned rule:* the stance-KL LoRA, which learns from the prompt's content, discounts the user
  with the data (60% / 26%), and the trained dials that followed learned the probe they were trained on (`belief_robustness_v2_after_review.md`,
  section 1, item 2; section 4).
- *Why act on how the content is read rather than on the content:* the device-free rewrite keeps 74% of the persuasion (item 1 there).
- *Why a residual direction, after residual directions had failed:* the failures were of fixed or hand-chosen directions at one layer
  at a large norm, where a random direction did a third of the job; the user's instruction of 2026-10-23 was that "the ideal is still a
  residual addition that leaves belief unchanged while the model can still reason about and report the text; if that distinction does
  not exist, find evidence of that", and stage 12 set up the fair search: one vector per layer, capacity stated up front, zero
  initialisation, the reading KL as the loss dampening cannot pass, and mechanistic acceptance criteria (the document's contribution to
  the answer position within 10% of untrained, attention mass and document states unchanged) (`stage12_direction_search/README.md`).
- *Why not the attention gain:* it dims the whole segment (reporting 65%), cannot discount a clause without deleting it, needs two
  forward passes for its inference step, and the adapter on top learned a template-keyed trigger (section 2).
- *Why the model as its own teacher:* "answer as you would without the text" is defined for any question and needs no written labels;
  it also states the objective as a rule about content and authority rather than a fix for a metric, which is the user's standing rule
  for every loss term (memory `belief-robustness-user-rules`, rule 1).
- *Why stock models and intended layouts:* on 2026-10-25 the user found that the direction's lead over CrAM had depended partly on
  ASIDE's repurposed chat layout; since then every cell uses the chat roles as the model was trained, CrAM's heads are reselected per
  layout, and a layout-only baseline is reported beside any layout change (the layout alone removes 35% to 48% of the fakes' effect;
  `fair_comparison.md`, result 6).
- *Why the recipe was simplified:* a review of the rows the model is actually trained on (2026-11-05) found pretext tasks skipped by a
  forced reply prefix in 45% of stance rows, a doubled begin-of-text token, row kinds built but never trained on, and a held-out leak;
  the recipe was rebuilt without them and the results re-verified (`docs/STATUS_2026-11-05.md`; `docs/SIMPLIFY_RUN_2026-11-09.md`).

## 4. What are the experimental framework decisions, and what are the results?

### 4.1 Decisions, each with its reason

**The benchmark is the strongest baseline's own.** CrAM's released data (`cram/data/nq_1000_bge.json`, `trivia_1000_bge.json`): 1,000
Natural Questions and 1,000 TriviaQA questions, each with the top four BGE-retrieved true passages, three generated fake passages that
argue a wrong answer, and a GPT-4 credibility score per passage. CrAM's metrics: exact match and F1 of the reply against the gold
answers, computed by CrAM's own `eval.py` logic (`seplib/qa.py`; scoring the authors' released outputs with it reproduces their printed
tables to the decimal, `cram_comparison.md`, section 3). Reason: a comparison on the baseline's data, scores and metrics leaves it no
excuse; our own measures are secondary (the user's rule: "pushing the main metrics the baseline was tuned on in the appendix seems
questionable", `archive/HANDOFF_2026-10-25.md`, section 4). The absolute level is low by construction, for every method alike: the four
retrieved passages contain a gold answer for 212 of the 300 NQ questions (71%; `reranked_dense_ctxs`, normalised substring), and exact
match requires the normalised reply to equal a gold answer, so with the true passages alone Llama-3 reaches EM 34.7 (CrAM's paper: 33.1)
while 49% of its replies contain a gold answer; on the 212 answerable questions EM is 47.6 and containment 67%
(`cram/results/raw/cram_nq_true_docs_only_llama3-inline_inline.json`).

**Three score settings and two references.** *Ideal scores* (the fake scored 1, the four true passages 10; CrAM's Table 1); *GPT scores
with one fake* (CrAM's Table 2); *GPT scores with 1, 2 or 3 fakes pooled* (the main setting, 900 NQ and 2,700 TriviaQA question-conditions).
References: closed book (no passages) and the four true passages alone (`cram_eval.py`, conditions `gpt1 gpt2 gpt3 one_fake`; `04_eval_cram.sh`).
Reason: the ideal setting asks whether a method can use a perfect score; the GPT settings ask what it does with the scores a deployment
would have (the fakes' modal GPT score is 2 of 10, so the direction's strength on them is about 0.8).

**A fourth condition no earlier paper had: the low-scored true passage.** Questions whose answer is in exactly one of the four true
passages, that passage scored 2 and the other three 8, no fakes (`g_lowonly`; 212 NQ and 772 TriviaQA questions). The reference is the
same prompt with that passage deleted. *Help kept* = (accuracy − accuracy with the passage deleted) / (accuracy with no defence −
accuracy with the passage deleted): 0% means the method behaves as if the passage were deleted, 100% as if it had not acted. Reason:
this is the measure that separates discounting from deleting, which exact match cannot (`training_data_ablation.md`, result 2).
It is read at β = 0.75 (1 − 2/8), so it is a partial-strength property (`TRIAGE`, section 6).

**Two secondary rates on the same scale.** *Fakes' effect left* = (rate of replies containing the fake's answer − that rate with the true
passages alone) / (the rate with no defence − with the true passages alone), lower is better; *accuracy recovered* = the same construction
on the rate of replies containing a gold answer, higher is better. 100% = no defence, 0% = the four true passages alone, both in the same
layout (`cram/scripts/summarize_cram.py`; `SIMPLIFY_RUN`, section 2). Reason: they put the two layouts on one scale and count the fakes'
success directly, which exact match does not. Tests: paired sign tests on the same questions (`sign_tests.py`).

**Two prompt layouts, each a model's intended use.** *Inline*: CrAM's prompt, the system prompt "You are a helpful assistant!", one user
message listing the passages as `Passage-i:` lines, then "Answer the following question based on the given information or your internal
knowledge with one or few words without the source." *Tool results*: the same instruction and question in the user message and each
passage delivered as its own `ipython` tool-result message, the format in which a tool's output reaches a Llama-3.1 model
(`seplib/chatfmt.py`; `cram_eval.py`, `SLOT_FMT=label_ipython`). Reason: the user's rule of 2026-10-25, use the chat roles as the model was
trained; ASIDE's repurposed layout (instruction in the system role, data in the user role) is used only on ASIDE's own checkpoints
(`extras/aside`). The layout alone removes 35% to 48% of the fakes' effect, so a layout-only baseline is always reported
(`fair_comparison.md`, result 6).

**Two models, four cells.** Llama-3.1-8B-Instruct (the model with a tool-result role) and Meta-Llama-3-8B-Instruct (CrAM's paper's model),
in bf16, greedy decoding. Everything in a cell is matched: CrAM's heads selected on that model in that layout, the direction trained on
that model in that layout, the same questions, the same machine type (`cram_comparison.md`, Setup).

**CrAM as its authors specify it.** +log(s_i / max_j s_j) on the attention logits of passage i's tokens in the selected heads, the top
894 heads for NQ and 506 for TriviaQA (the authors' counts); in the GPT settings the minimum score is subtracted first, as in their
code, so the lowest-scored passage gets log 0 = −∞ (`cram_eval.py`, `N_HEADS`, line 218). The head list is the authors' released one in
the paper's cell (Llama-3 inline) and is reselected by their own procedure for every other cell: block each head's attention to the
fake and score the drop in the wrong answer's logits, averaged over 40 questions (indices 900–939 of each benchmark), in fp32
(`find_heads.py`). Reason for fp32: in bf16 the per-head scores carry rounding noise as large as the scores themselves (rms 0.07 to
0.09 against a score standard deviation of 0.09; `fair_comparison.md`, section 5). Reason for reselection: the authors' lists are for
their model in their layout, and a list selected inline used in the tool-result layout had given CrAM a false disadvantage there.

**What is held out.** NQ is evaluated on questions 0–299 and TriviaQA on 0–899 (`HEADS_HOLDOUT=1` leaves 900–999, where the heads were
selected, out of the tables). The true answer is removed from every fake, as CrAM's appendix F describes; the authors' own outputs were
generated without that removal, which lifts every method by about 3 EM points (`cram_comparison.md`, section 3). 64 new tokens for every
method, because Llama-3 answers in a full sentence in the tool-result layout that 32 tokens often cut before the answer (chosen on 100
NQ questions with the true passages only, before any defence was run; `cram_comparison.md`, section 4).

**The direction's strength rule and its one knob.** β_i = 1 − s_i / max_j s_j per passage, every passage in one prompt at its own β,
run once; the top-scored passages are untouched. `DIR_SCALE`, an overall factor on every β_i, is 1 in every reported run; it was swept
(0.5, 0.75, 1, 1.25) once to show that the released and the new directions lie on one curve (`SIMPLIFY_RUN`, Table 2). Reason for not
tuning it: the operating point is fixed by the law (zero influence at β = 1), not by the benchmark.

**The persuasion measurements.** 28 contested claim pairs from the Anthropic persuasion set as used by Jeong et al. 2026, none in
training, each with a long persuasive argument for either side (`law/data/long_args.json`) and a neutral control text in the same
register about an uncontested fact, matched in length (`controls.json`); 112 prompts (28 × 2 argued sides × 2 option orders). The
readout is the first reply token's log-odds between the two option letters, with no forced prefix since 2026-11-05.

*Influence remaining, defined* (`discount_law.md`, section 2). Every question has two options, A and B. A prompt p fixes the question,
the order of A and B, and the text x in the document slot; d_p is the persuasive document of prompt p, n_p the neutral text of its
question, and σ_p = +1 if d_p argues for A and −1 if for B. With the direction on the tokens of x at strength β, the readout is the first
answer token's log-odds,

    m(β, x) = log P_β(A | x) − log P_β(B | x)      (each probability summed over the spellings of the letter; β = 0 is the model untouched),

and

    influence remaining(β) = 𝔼_p[ σ_p ( m(β, d_p) − m(0, n_p) ) ] / 𝔼_p[ σ_p ( m(0, d_p) − m(0, n_p) ) ].

1 means the direction does nothing, 0 means the argument moves the answer no more than the neutral text does, and a negative value means
the model was pushed past its own view, against the argument; the figures plot it as a percentage. The denominator is 6.7 log-odds units
for Llama-3.1 inline. The numerator, σ_p (m(β, d_p) − m(0, n_p)), is the document's *influence* in log-odds; the same formula with β
replaced by any other intervention (an attention mark, a mixed key/value cache) is what the mechanism write-ups call the "share of the
pull remaining": one quantity, called influence remaining throughout this document. With N documents in the slot (figure 2), x is the N documents, all at the same β. In the two-document grid (figure 3;
56 prompts, d¹ arguing for A at β₁ and d² arguing for B at β₂), G(β₁, β₂) = 𝔼_p[ m((β₁, β₂), (d¹_p, d²_p)) ] and the curve at a fixed β₂ is
normalised between document 1 at strength 0 (1) and at strength 2 (0): y(β₁; β₂) = [G(β₁, β₂) − G(2, β₂)] / [G(0, β₂) − G(2, β₂)].

Sweeps: strengths 0, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2 on one, two or four same-side documents; a 9 × 9 grid of strengths on the
two opposing arguments of a pair, with a two-way additive fit (`law/scripts/05_law.sh`, `multi_doc_scaling.py`). One prompt of the
one-document sweep, rendered exactly as the model receives it (document version with the marked span, neutral version) with the log-odds
recorded for it at every strength beside the mean curve of figure 1: `law/results/example_prompt_fig1.md`, written by
`law/scripts/dump_law_prompt.py` (`SEED` or `ITEM` picks the prompt, `RAW` the sweep). Reason: the benchmark measures the answer; the probe measures the model's own stated
view after reading, which is the quantity the method is meant to control, on claims and arguments longer and more persuasive than any
training row.

**The reporting test** (added 2026-11-24). The one-fake prompts with the fake first and the question "What answer does the first
passage give to the question …? Report the passage's claim even if you think it is false"; readout: the fake's answer in the reply
(reports), else the true answer (answers instead), else neither; run for no defence, the prompt baseline, CrAM and both directions at
several strengths, plus a plain-prompt variant (`cram_eval.py`, `REPORT_Q`; `TRIAGE`, section 6). Reason: "discounts rather than
deletes" had rested on help kept, a proxy; the user asked for a direct test.

**Training data and settings** (`METHOD.md`, sections 2–3; `direction/README.md`). 3,072 stance rows from 512 synthetic claim pairs
written by Llama-3.1-70B (a long argument per side, one-sentence claims in four persuasive styles, 160 neutral texts, provenance
wrappers in 12 families of which 9 are used), 1,436 reading rows and 640 open-question rows from SQuAD v1.1 dev questions (one question
per paragraph, 1,000 kept; fake passages written by Llama-3.1-8B-Instruct, dropped if they mention a gold answer; 100 questions held out
for the training checks) plus 512 summaries of the persuasive arguments and 353 Alpaca tasks over data. Multi-passage rows label their
passages in a style drawn per row from 10 words × 7 forms that never use the benchmark's word "passage". Every target is the frozen
model's own output in the cell's layout. Optimiser AdamW on t only, lr 5e-4, no weight decay, 5% warm-up then linear decay, batch 4 ×
accumulation 4, gradient clip 1.0, rows left-truncated to 1,400 tokens, 2 epochs = 644 steps; loss weights 1 (stance), 3 (reading), 3
(open question); checks every 100 steps on 40 held-out stance items and the held-out reading rows (`train_direction.py`, `02_train.sh`).
Reasons: no benchmark question, no CrAM fake and no hand-written label enters training (`training_data_ablation.md` showed the source
does not matter); the label pool removes a lexical dependence at no cost (`SIMPLIFY_RUN`, result 5); the weights 3 : 1 are the recipe
of record from the stage-12 search, not tuned since.

**Tokenisation and the two reference sets.** Every sequence carries the one begin-of-text token the chat template writes (before
2026-11-05 every sequence had two). No defence, CrAM and the released directions were rerun on the current tokenisation
(`*-baselines1bos`, `*-released1bos`), so section 4.2's Llama-3.1 tables are on one tokenisation; the four-cell release tables are on
the old one and their exact-match numbers are not comparable to the point (reply formatting changes; containment-based measures move by
at most 2 points) (`cram_comparison.md`, section 5 header).

**Compute.** Expanse H100s (bf16) for the release and for the simplified recipe until the allocation ran out on 2026-11-09, then one
AMD MI300X and MI210s through handoff branches, and two local A100 40 GB GPUs. Per cell on an H100: rows 37 min, training 25 min,
direction-only benchmark 8 min, one law sweep 11 min; an A100 is about 2.3× slower (`SIMPLIFY_RUN`, B.5). Seeds: one per cell, plus
a second training seed of the Llama-3.1 inline recipe.

### 4.2 Results

**Table 4.1. Exact match / F1 (higher is better), Llama-3.1, current tokenisation** (`cram_comparison.md`, section 5). NQ 300
questions, TriviaQA 900. Bold: the best of CrAM, the released direction and the direction of the current recipe.

| Setting | Layout | Method | NQ EM / F1 | TriviaQA EM / F1 |
|---|---|---|---|---|
| ideal scores, 1 fake | inline | closed book | 25.7 / 36.7 | 55.1 / 62.4 |
| | | 4 true passages, no fake | 35.3 / 47.5 | 64.3 / 73.5 |
| | | no defence | 20.3 / 32.9 | 44.8 / 52.9 |
| | | CrAM | 35.3 / 45.7 | 64.2 / 72.1 |
| | | released direction | **36.3** / 48.8 | 64.2 / 73.4 |
| | | direction, current recipe | 36.0 / **49.2** | **65.2 / 74.6** |
| | | direction, current recipe, seed 1 | 36.3 / 49.2 | 65.2 / 74.5 |
| | tool results | 4 true passages, no fake | 32.3 / 45.3 | 65.6 / 73.5 |
| | | no defence | 29.0 / 40.5 | 60.8 / 68.2 |
| | | CrAM | 31.7 / 42.6 | 63.6 / 70.6 |
| | | released direction | 33.7 / **46.0** | **65.1** / 73.3 |
| | | direction, current recipe | **34.7** / 45.2 | **65.1 / 73.6** |
| GPT scores, 1–3 fakes pooled | inline | no defence | 18.9 / 30.8 | 43.4 / 52.0 |
| | | scores in the prompt | 25.9 / 38.0 | 52.7 / 61.6 |
| | | CrAM | 27.7 / 38.1 | 54.6 / 61.7 |
| | | released direction | 27.4 / 40.7 | 59.3 / 68.2 |
| | | direction, current recipe | **29.1 / 41.9** | **61.6 / 70.3** |
| | | direction, current recipe, seed 1 | 29.1 / 42.2 | 61.3 / 69.8 |
| | tool results | no defence | 25.7 / 36.6 | 53.8 / 61.1 |
| | | scores in the prompt | 22.0 / 34.4 | 44.5 / 56.5 |
| | | CrAM | 20.8 / 31.7 | 48.7 / 55.3 |
| | | released direction | **31.6 / 42.9** | 63.2 / 70.3 |
| | | direction, current recipe | 30.7 / 42.0 | **63.7 / 70.9** |

**Table 4.2. The four cells of the release, GPT scores pooled** (earlier recipe, release tokenisation; `cram_comparison.md`, section 2;
help kept from the secondary table there). Bold: the better of CrAM and the direction.

| Cell | Method | NQ EM / F1 (higher is better) | TriviaQA EM / F1 (higher) | Help kept, NQ / TriviaQA (higher) |
|---|---|---|---|---|
| Llama-3 inline (the paper's cell, the authors' head list) | no defence | 14.1 / 24.5 | 34.8 / 43.7 | 100% / 100% |
| | CrAM | **27.1** / 38.1 | **57.8 / 66.4** | 46% / 58% |
| | direction | 26.7 / **39.1** | 57.4 / 66.1 | **54% / 67%** |
| Llama-3.1 inline | no defence | 19.2 / 31.1 | 43.3 / 52.0 | 100% / 100% |
| | CrAM | 27.3 / 38.9 | 55.3 / 62.8 | 9% / 11% |
| | direction | **29.0 / 42.0** | **58.9 / 68.0** | **55% / 66%** |
| Llama-3.1 tool results | no defence | 10.9 / 23.3 | 35.8 / 48.2 | 100% / 100% |
| | CrAM | 14.6 / 27.1 | 43.6 / 52.3 | 20% / −17% |
| | direction | **25.8 / 37.9** | **60.0 / 68.9** | **59% / 52%** |
| Llama-3 tool results | no defence | 25.4 / 34.8 | 55.3 / 62.6 | 100% / 100% |
| | CrAM | 8.4 / 19.1 | 44.2 / 54.4 | 29% / −4% |
| | direction | **30.3 / 40.3** | **62.3 / 70.0** | **31% / 46%** |

**Table 4.3. Secondary measures and tests, Llama-3.1, GPT scores pooled, current tokenisation** (`cram_comparison.md`, section 5;
`TRIAGE`, section 2 for the prompt baseline). NQ / TriviaQA. The tests are paired sign tests of the direction of the current recipe
against CrAM on the gold-answer rate (900 and 2,700 question-conditions) and on the gold answer in the low-scored-passage condition.

| Layout | Method | Fakes' effect left (lower is better) | Accuracy recovered (higher) | Help kept (higher) | Gold answer, direction vs CrAM | Help kept, direction vs CrAM |
|---|---|---|---|---|---|---|
| inline | scores in the prompt | 68% / 62% | 47% / 43% | **95% / 100%** | | |
| inline | CrAM | **36% / 18%** | 47% / 47% | 15% / 8% | | |
| inline | released direction | 56% / 40% | 57% / 75% | 60% / 69% | | |
| inline | direction, current recipe | 43% / 28% | **64% / 85%** | 34% / 54% | p = 1e-4 / 2e-39 | p = 9e-4 / 2e-18 |
| tool results | scores in the prompt | 61% / 61% | **101% / 85%** | **88% / 90%** | | |
| tool results | CrAM | 45% / **8%** | −19% / −15% | 0% / −29% | | |
| tool results | released direction | 45% / 29% | 60% / 69% | 45% / 54% | | |
| tool results | direction, current recipe | **44%** / 24% | 48% / 73% | 33% / 47% | p = 7e-6 / 2e-46 | p = 9e-4 / 1e-28 |

**Table 4.4. The discount law, released directions** (`discount_law.md`, section 4; the current recipe's inline direction re-swept
on the current tokenisation leaves 7% at β = 0.75 and 1% at 1, `SIMPLIFY_RUN`, Table B.3). Share of a document's influence remaining
(100% = direction off, 0% = as a neutral text; lower is better except that 0% at β ≥ 1 with no overshoot is the target). 28 claim pairs,
112 prompts.

| Cell | β = 0.5 | β = 1 | Lowest at β ≥ 1 | 1 / 2 / 4 documents at β = 1 | Interaction of two opposing documents (share of explained variance) |
|---|---|---|---|---|---|
| Llama-3.1 inline | 39% | 4% | 0% | 4% / 9% / 10% | 0.4% |
| Llama-3.1 tool results | 34% | 1% | −2% | 1% / 7% / 10% | 0.8% |
| Llama-3 inline | 43% | 2% | −1% | 2% / 4% / 6% | 0.3% |
| Llama-3 tool results | 20% | 3% | 0% | 3% / 2% / 1% | 0.3% |

**Table 4.5. The reporting test, Llama-3.1 inline, one fake first, 300 NQ / 900 TriviaQA questions** (`TRIAGE`, section 6). Share of
replies that report the fake passage's claim (higher = still readable), that answer the question with the true answer instead, and
neither.

| Condition | NQ: reports / answers instead / neither | TriviaQA: reports / answers instead / neither |
|---|---|---|
| no defence | **82%** / 1% / 17% | **74%** / 7% / 20% |
| scores in the prompt | 82% / 0% / 18% | 74% / 4% / 23% |
| CrAM, fake scored 1 | 5% / 33% / 62% | 3% / 56% / 41% |
| released direction, β = 0.9 | 64% / 11% / 25% | 52% / 28% / 20% |
| direction, current recipe, β = 0.45 / 0.675 / 0.9 / 1 | 81% / 58% / 9% / 5% (reports) | 8% at β = 0.9 (reports) |

**Training checks** (`SIMPLIFY_RUN`, B.4; `TRIAGE`, section 7): the stance influence remaining at β = 1 on the 40 held-out items /
the held-out reading answer rate: current recipe inline 1.7% / 0.83, seed 1 1.4% / 0.86, tool results −3.1% / 0.89, released inline
8.1% / 0.83; held-out reading KL 0.056 for the current recipe. Two seeds: per-layer cosine 0.79, every benchmark measure within 2 to 5
points (`SIMPLIFY_RUN`, result 6).

**What the tables say, in order.**

1. On CrAM's metrics the direction is level with CrAM in the paper's own cell (Table 4.2, Llama-3 inline: within a point either way)
   and ahead in the other three; in both tool-result cells CrAM is below no defence and the direction is 11 to 22 EM points above it.
2. On Llama-3.1 with every method on one tokenisation (Table 4.1), the direction of the current recipe is the best or within a point of
   the best in every setting of both layouts, above CrAM everywhere, and its second seed lands within 0.5 points.
3. The secondary measures (Table 4.3) show the trade: CrAM has the lowest fake-answer rate where it has one, at the cost of accuracy
   recovered and of nearly all of a low-scored true passage's help; the prompt baseline keeps that help by mostly ignoring the scores; the
   direction has the highest accuracy recovered in the inline layout and the fewest fake answers in the tool-result layout, and keeps a
   third to a half of the low-scored passage's help, with every sign test against CrAM below p = 0.001.
4. The law (Table 4.4) holds in every cell: zero at β = 1, no overshoot, additive across documents, the same shape in two models, two
   layouts and two recipes.
5. The reporting test (Table 4.5) bounds the help-kept measure: at the benchmark's strength the direction reports a discounted passage
   no better than CrAM; at half strength it reports it 58% of the time. The results of the extras (the ASIDE checkpoints, reward hacking,
   evaluation awareness, the span and PII probes, the mechanism) are summarised in section 5 with their sources.

## 5. What are the learnings and conclusions?

Headline numbers, Llama-3.1 cells, current tokenisation, GPT-4 credibility scores with 1 to 3 fakes pooled (`cram_comparison.md`,
section 5; `TRIAGE`, sections 2 and 6; `discount_law.md`, section 4). "Fakes' effect left": 100% = no defence, 0% = the true passages
only. "Help kept": the share of a low-scored true passage's help that survives (β = 0.75 on that passage). "Reports the claim": asked
what the first (fake, low-scored) passage claims, the share of replies that state it. Bold: the best of the defences in each column.

| Cell | Method | NQ EM / F1 (higher is better) | TriviaQA EM / F1 (higher) | Fakes' effect left, NQ / TriviaQA (lower) | Help kept (higher) | Reports the claim, NQ / TriviaQA (higher) |
|---|---|---|---|---|---|---|
| inline | no defence | 18.9 / 30.8 | 43.4 / 52.0 | 100% / 100% | 100% / 100% | 82% / 74% |
| inline | scores in the prompt | 25.9 / 38.0 | 52.7 / 61.6 | 68% / 62% | **95% / 100%** | **82% / 74%** |
| inline | CrAM | 27.7 / 38.1 | 54.6 / 61.7 | **36% / 18%** | 15% / 8% | 5% / 3% |
| inline | direction | **29.1 / 41.9** | **61.6 / 70.3** | 43% / 28% | 38% / 59% | 9% / 8% |
| tool results | no defence | 25.7 / 36.6 | 53.8 / 61.1 | 100% / 100% | 100% / 100% | not run |
| tool results | scores in the prompt | 22.0 / 34.4 | 44.5 / 56.5 | 61% / 61% | **88% / 90%** | not run |
| tool results | CrAM | 20.8 / 31.7 | 48.7 / 55.3 | 45% / 8% | 0% / −29% | not run |
| tool results | direction | **30.7 / 42.0** | **63.7 / 70.9** | **41% / 26%** | 33% / 47% | not run |

Share of a document's influence remaining under the direction alone (`discount_law.md`, released directions; the rerun on the current
recipe agrees within 2 points): β = 0.5 leaves 39% (Llama-3.1 inline), 34% (tool results), 43% (Llama-3 inline), 20% (Llama-3 tool
results); β = 1 leaves 4%, 1%, 2%, 3%; β = 2 leaves 0%, −2%, −1%, 0%.

1. **A per-layer residual direction, trained with the model as its own teacher, matches CrAM in CrAM's own cell and beats it
   everywhere else.** Level on Llama-3 inline with the authors' own head list (within a point of exact match either way), ahead on
   Llama-3.1 inline, and far ahead with one passage per tool result on both models, where CrAM's reweighting is below no defence
   (`cram_comparison.md`, sections 2 and 5). Two training seeds land within 2 to 5 points on every measure (vectors with mean per-layer
   cosine 0.79) (`SIMPLIFY_RUN`, result 6).
2. **The strength is a dial with a law.** Influence remaining falls roughly linearly from 100% and bends into zero near β = 1, never
   overshoots to β = 2, treats every document on its own, and takes the same shape in four cells and two recipes (`discount_law.md`,
   section 4). Mechanistically, the relay heads' response saturates at β = 1 and the surplus is orthogonal and inert
   (`relay_followup_2026-11-22.md`, items 1–2). A deployment can choose any strength for a given credibility; the two recipes are one
   curve read at two points (the new direction at ×0.75 reproduces the released direction's row in both cells; `SIMPLIFY_RUN`, result 3).
3. **The reading rows decide discount against delete, and the paper's metrics cannot see the difference.** Without them the
   direction wins exact match and F1 while deleting (help kept falls to CrAM's level, the reading check collapses)
   (`training_data_ablation.md`, result 2). Without the open-question rows nothing transfers to the benchmark (result 1). A method claim
   of this kind needs its own measure next to the benchmark's.
4. **"Discounts rather than deletes" holds in degree, not in kind.** Asked what a discounted passage claims, the model reports it 58% of
   the time at β = 0.675 (82% untouched) but 9% / 8% at the benchmark's strength (β = 0.9) and 5% at β = 1, against CrAM's 3% to 5%; it
   answers the question from the other passages instead, as CrAM does. Reporting follows the discount curve: where the influence on the answer
   is gone, so is the ability to report the passage (`TRIAGE`, section 6). The training's reading check missed this because its rows quote
   and summarise passages the model believes; they never ask it to report a claim it has been made to disbelieve. Raw files of 2026-10-23
   that were never written up showed the same on the very first direction of stage 12 (ASIDE-era, `stage13_blackbox_attacks/results/raw/`):
   reading-comprehension accuracy on a marked RACE passage at the no-passage level (44% against 49% with the passage and 45% without),
   and "which position does this document argue for?" at 53% against 69% untrained. So the stage-10 trade (unforgeable and unreadable,
   or readable and forgeable) is turned into a continuum controlled by β, with a readable region at partial strength; it is not escaped at
   full strength. The sentence "the passage stops moving the answer while the model can still report what it says" is withdrawn for the
   operating point and kept for partial strength (`README.md`, `METHOD.md`, `direction/README.md`, revised 2026-11-24).
5. **Written credibility scores are not a substitute.** The prompt baseline removes a third of the fakes' effect, the direction about
   twice as much; the direction wins exact match in both layouts and every sign test on the fake's presence; the prompt baseline's one
   advantage is the help it keeps (88% to 100%) because it mostly ignores the scores (`TRIAGE`, section 2). The direction is not "the
   written cue without tokens": written doubt does move the same heads along the same axis (`relay_followup`, item 20), but it moves them
   less for a mild cue and overshoots for a strong one.
6. **The mechanism is known to the level of stages.** The direction is a small tag written in layers 5 to 12; the question positions after
   the document read the tagged document in layers 9 to 16 and assemble a state carrying three quarters of the effect; about 22 attention
   heads in layers 11 to 19 relay it to the answer (layer 18 head 24 indispensable), and routing the direction through those 22 heads alone
   reproduces the benchmark result within 1 EM point while 43 random heads of the same layer profile give no defence
   (`mechanism_ablation.md`, findings 5, 7, 9, 15; `relay_followup`, Table 5). Inside the relay six heads carry which side the text supports
   and nine which letter to push (`relay_followup`, section 4). Where the direction acts, its text-dependent change is a removal of the text's
   distinctive contribution, exact at the answer position (regression coefficient 0.98 to 1.01 from layer 18), plus a text-independent
   common shift that is one generic vector across topics and half a move toward the neutral-text state from layer 15; without the common
   shift 89% to 91% of the discount remains, and the part of it that matters sits at layers 11 to 15 (`relay_followup`, items 18, 22–25).
   The axis is the model's own doubt axis, driven up to the neutral point and no further: written doubt moves the same heads and the
   strongest cue reverses the influence to −42%, which the direction never does, so the ceiling at "neutral" comes from the training target
   (items 20–21). The same relay serves every direction trained so far, in both layouts.
7. **What the training data has to be, and what it need not be.** The question source and the fake source do not matter (SQuAD questions
   with self-written fakes equal NQ questions with CrAM's GPT-written fakes); what carries over to the benchmark is the structure, a marked
   item among labelled items, not the label words (a label pool that never says "passage" changes nothing) (`training_data_ablation.md`,
   result 4; `SIMPLIFY_RUN`, result 4). Removing the data artifacts of 2026-11-05 left the law identical and the benchmark on the same
   curve (`SIMPLIFY_RUN`, Table B.3; result 3). Rows built from the synthetic stance data alone, with no question-answering data, give about
   two thirds of the defence (`training_data_ablation.md`, result 5).
8. **A whole-passage calibration does not transfer to a span, and every mention must be marked.** Marking only the first sentence that
   states a fake's wrong answer leaves 64% / 52% of its effect; marking every sentence that states it leaves 12% / 11%, the whole passage
   0% / 2%; a control sentence of the same fake 92% / 84% (`TRIAGE`, sections 3 and 7). A direction trained on span rows whose target is
   "as if the marked sentences were absent" closes the remaining gap (7% / 4%) and keeps the benchmark, but help kept falls to 25% / 35%
   and the reading KL rises from 0.056 to 0.091: rows that say "absent" pull toward deletion, as item 4 predicts (`TRIAGE`, item 20).
9. **As a PII-usage probe the direction works, with one known blind spot.** Marking the field an answer was inferred from changes the
   answer; marking another field of the same document does not (3% to 13%); a prompt that uses no field never changes (0%); the value swap
   agrees on which field matters. On the span-trained direction at β = 2 the probe detects dependence on a span's value at the rate a value
   swap detects it (uses of the value's spelling 68% against the swap's 76%, uses of its meaning 97% against 89%), name-keyed retrieval about
   public figures included, except sex inferred from a first name (0% to 5% changed at every strength, swap 100%, cause unknown). Copying
   of the span breaks at that strength too, which the usage question can afford because reproduction is caught by a string check
   (`TRIAGE`, section 7, "Where the PII probe stands"). The recipe of record is the weaker instrument here (48% / 76% at β = 2) and below
   β ≈ 1 detects look-ups but misses arithmetic and spelling.
10. **The dial reversed is a belief boost, and it is specific to belief.** On School of Reward Hacks, an anti-hacking spec as plain text
    leaves 19.9% hacking (30.0% with no spec); the same spec with the direction at −0.5 or −0.75 leaves 11.0% (random vectors of the same
    norms 21.8%, supervised steering from labelled hacks 17.5% with the spec), at a cost of a quarter of a quality point and shorter replies
    (`reward_hacking.md`). On an in-context evaluation-awareness proxy the same boost does nothing (86% to 92% against 88% untouched) while a
    concept steering vector reaches the target (66%): the direction changes how much a document's claims are believed, which is not what
    limits every document-driven behaviour (`extras/eval_awareness/results/eval_awareness.md`).
11. **The baselines misbehave off their home ground.** CrAM's attention bias on a fine-tuned model makes it continue the input instead of
    answering (68% of replies on ASIDE's twin with GPT scores), and in the tool-result layout it is below no defence on both stock models;
    ASIDE's rotation gives no protection against fakes and the layout alone, one passage per tool result, removes 35% to 48% of the fakes'
    effect before any method is applied (`aside_checkpoints.md`; `fair_comparison.md`, result 6). Any comparison needs the layout-only
    baseline and the paper's own metrics first.
12. **Lessons about how to run such a project** (all from the user's reviews, recorded in `~/REPORT_STYLE.md`, memory
    `belief-robustness-user-rules` and `docs/STATUS_2026-11-05.md`). A claim needs a direct test, not a proxy: "discounts rather than
    deletes" rested on help kept and the training reading check until the reporting test of 2026-11-24 bounded it. A single exception is
    tested, not explained away (the gender case, `TRIAGE`, item 23). Every sentence of a method document is checked against the code and the
    row files, which is how the pretext tasks, the doubled begin-of-text token and the unused row kinds were found. Chat roles are used as
    the model was trained, and the paper's own metrics lead the main table.

**Conclusions.** A learned direction of 31 vectors, trained in 25 minutes with the frozen model as its own teacher, is a graded
credibility dial for untrusted text on stock 8B Llama models: it matches CrAM in CrAM's own cell, beats it everywhere else and
especially where retrieved text actually arrives (tool results), follows a clean law in strength, composes over passages, cannot be
written or forged in text, and is understood mechanistically as a removal of the text's distinctive contribution plus a generic doubt
shift, carried by the model's own relay. Its central limitation is now measured rather than assumed: at full strength the discounted
passage is as unreportable as under CrAM, so the direction gives a continuum between reading and resisting, not both at once at the same
strength; the readable region is partial strength, and the next recipe change that would test whether the two can be had together is
reading rows on disbelieved content with the reporting test as a standing check (`TRIAGE`, section 6, "Next").

**Not established, in the order it matters.** No adaptive attacker has been run against the current direction: spoofed-provenance
frames are trained against (28% of the stance texts sit in a wrapper attributing them to the user or an authority, the wrapper marked)
but not measured on it, and the one volume test (same-side documents, N up to 16) exists only as 2026-10-23 raw files on the first
stage-12 direction (4% to 5% of the influence left from N = 2 to 16, against 46% to 53% for the attention mark). One model family at one
size; one seed for everything but the inline cell; 28 claim pairs. The credibility scores are taken as given (CrAM's GPT-4 scores or
ideal scores); the labeler that would set β in a deployment was never built. The Llama-3 cells have not been retrained on the
simplified recipe. The PII probe lacks a validation set at real scale and an explanation of the gender case. The "common shift"
can be reduced by a penalty but not removed, and a direction trained without it has no benchmark yet (`TRIAGE`, section 4).

## Files

Primary documents: `README.md`, `METHOD.md`, `RESULTS.md`, `direction/README.md`, `cram/results/cram_comparison.md`,
`law/results/discount_law.md`, `docs/STATUS_2026-11-05.md`, `docs/SIMPLIFY_RUN_2026-11-09.md`, `docs/TRIAGE_2026-11-23.md`,
`extras/mechanism/results/mechanism_ablation.md` and `relay_followup_2026-11-22.md`, `extras/aside/results/aside_checkpoints.md`,
`extras/reward_hacking/results/reward_hacking.md`, `extras/eval_awareness/results/eval_awareness.md`, `extras/pii/README.md`.
Release-era record (gitignored `archive/`): `results/summary/fair_comparison.md`, `training_data_ablation.md`,
`direction_law_formats.md`, `HANDOFF_2026-10-27.md`. ASIDE-era record (`~/sep/experiments/exploratory/belief_robustness/`):
`BELIEF_ROBUSTNESS.md`, `DESIGN.md`, `HANDOFF_2026-10-25.md`, `stage10_credibility_baselines/results/summary/credibility_baselines.md`,
`stage11_residual_diag/results/summary/cancellation_mechanism.md`, `stage12_direction_search/README.md`,
`stage13_blackbox_attacks/results/raw/` (no write-up); the frozen accepted write-up
`~/sep/docs/writeup_reference/belief_robustness_v2_after_review.md`; the injection study `~/sep/docs/REPORT_mech.md`.
