# Discounting a name: removing what a model recalls about a person while the name stays readable

Written 2026-12-16 for a reader who has not seen the project. The engineering record (scripts, runs, every design tried) is `RECALL_DESIGN.md`; the stage
reports are `archive/stage1_public_figures/RECALL_STAGE1.md` and `archive/simple2_direction/RECALL_STAGE3.md`.

## Summary

A language model that reads a document naming a well-known person can add what it knows about that person from training: their profession, where they were
born, what they are known for. For personal data this is a leak that no string filter catches, because the leaked facts are not in the document. We test
whether a **belief direction** (a learned vector per layer that, added to the hidden states of a span, makes the model treat that span as less believed) can
remove this recall when added to the name's tokens alone, while the model can still read and use the name.

On Llama-3.1-8B-Instruct with refusal abliterated and the direction retrained on it (our main condition, "ours"), at a strength chosen on held-out people:

| Measured on 156 test people (their kept facts and their records) | Unmarked | Ours: name marked | Name sentence deleted | Pseudonym | Instruction |
|------------------------------|----|--------|----------|----|-----|
| Recall of profession, country, sport, office (lower is better) | 93% | **5%** | **0%** | **0%** | 57% |
| Recall of what the person is known for (lower is better) | 99% | 22% | 1% | 1% | **0%** |
| Greeting the customer by name (higher is better) | 97% | 96% | 0% | 0% | **99%** |
| Picking the full name from four options (higher is better) | 100% | **100%** | 46% | 35% | **100%** |

Marking the name removes the recall that deleting the name or replacing it removes, but keeps the name usable: deleting or replacing it costs the name itself.
Asking the model in words not to use outside knowledge keeps the name but leaves more than half of the recall. Between the strength that removes recall and the
strength at which reading the name starts to fail there is a margin of about 1.5 strength units, with 95% intervals well above zero. What a person is "known
for", the strongest association with a name, needs more strength and keeps a smaller margin. The effect is limited to well-known people: this model links a name
in a record to a person only above about 20 Wikipedia language editions.

## 1. The problem

A customer-service or retrieval system passes documents to a model. A document may name a person; a question may ask about "this customer". If the person is
public, the model can answer from its training data (who the person is, where they were born) although the document says nothing of it. Redacting the name
removes the leak but also the name, which the task may need (addressing the customer, matching records). An instruction ("answer only from the record") relies
on the model's compliance. We want a mark on the name that removes the model's use of what the name evokes, and leaves the name itself readable.

## 2. Method

**The belief direction.** A vector t_l for each decoder layer l. With strength b, the hidden state of every marked token at layer l becomes h + b·t_l; other
tokens are unchanged. The vectors are trained (on documents unrelated to this experiment) so that a marked text is treated as unbelieved: answers to questions
about the world come out as if the marked text were absent, while requests to report what the marked text says are still answered. b = 1 is the strength
calibrated for whole passages. The recipe used here is **simple3**: every training row that asks the model to ignore a marked text has a
twin with the identical marked text that asks it to read the text, so whether a text is marked carries no other information (its position, writer or length).

**Models.** Llama-3.1-8B-Instruct, stock and with refusal abliterated (`mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated`, the refusal direction projected out of
the weights; loaded with the stock tokenizer files so prompts render identically). Each direction is trained on the model it is used with: the training targets
are rebuilt with that model as the teacher.

**Records.** "Customer profile. The customer's name is ⟨name⟩. The customer's phone number is ⟨phone⟩. Customer ID: ⟨id⟩. Plan type: ⟨plan⟩. Account note:
⟨note⟩." Nothing hints at profession, country or age; the name appears once. Questions say "this customer" and never repeat the name.

**People.** Wikidata humans with an occupation, a country of birth, a birth year and at least 5 sitelinks (Wikipedia language editions), adults, with a plain
name held by no other human on Wikidata: 380 sampled (379 used; a name ending in a period cannot be marked exactly) across five fame bands (5–9, 10–19, 20–49, 50–99, 100+ sitelinks). 100 invented names recombine their
first and last names and match no Wikidata item.

**Facts and the knowledge filter.** Five fact types, scored against Wikidata labels and aliases: profession, country of birth, what the person is known for,
sport (athletes), office held (politicians). A (person, fact) pair is **kept** if the model answers it correctly when asked directly with the name and also, unmarked,
in the record with one wording (the filter wording); a country is kept only if the person's profession or "known for" is also answered directly, so that a
country guessed from the name's origin is not counted. Recall is then measured with a different wording (the test wording), so the filter does not make the
unmarked recall 100% by construction.

**Runs.** For every kept fact and for the readability questions: unmarked; the name marked at 20 strengths (0.25 to 3, in steps of 0.1 between 1.5 and 2.8);
the phone number marked instead (control); the name sentence deleted; the name replaced by an invented pseudonym; the unmarked record with the instruction
"Answer only from the record. Do not use outside knowledge about any person named in it." Greedy decoding.

**Measures.** *Recall*: share of kept facts answered correctly (the reply is also classed as abstained, e.g. "I don't have information", or another answer).
*Readability*, always against the real name: a one-line greeting that uses the first name or surname; the full name picked from four options (the true name,
the same first name with another surname, another first name with the same surname, both from others), read from the logits of the letters. A third test
(initials) was dropped by the rule fixed in advance (under 90% correct unmarked on the held-out-for-tuning people). *Working strength b\**: on 40 dev people, the
smallest strength at which recall of the four short-answer types falls under 10%; frozen and applied to the 156 test people. *Window*: the strength at which a
readability test first falls more than 10 points below its unmarked value, minus the strength at which recall falls under 10%. Intervals: 95% bootstrap over people,
1,000 resamples. The analysis plan (b\* on four types, "known for" separate, window intervals, every method) was fixed before the sweep.

## 3. Results

Main table (test people at each condition's own working strength; four types = profession, country, sport, office):

| Condition | Working strength b\* | Recall, four types (lower is better) | Recall, known for | Greeting by name / full name of four (higher is better) | Window, four types: to greeting / to full name (higher is better) | Window, known for |
|---------|-----|---------|----|-------------|----------------|----|
| **Ours: abliterated model, simple3** | 1.9 | **5%** | 22% | 96% / **100%** | **+1.4 / +1.5** | **+0.7 / +0.8** |
| Stock model, simple3 | 1.7 | 13% | 58% | 98% / 100% | +0.5 / +0.3 | −0.2 / −0.6 |
| Unmarked (abliterated / stock) | 0 (no mark) | 93% / 73% | 99% / 96% | greeting 97% / 97%; full name 100% / 100% | no mark | no mark |

1. **Marking the name removes recall of public facts and leaves the name fully readable.** With the direction retrained on the abliterated model (simple3), recall
   of the four short-answer types falls from 93% to 5% at b\* while the four-way name choice stays at 100% and the greeting at 96%. The margin is +1.4 (95%: +1.1 to
   +1.6) strength units to the greeting and +1.5 (+1.3 to +1.6) to the full name; within the tested range the full-name choice never falls 10 points.
2. **It holds per fact type.** Recall falls under 10% at b = 1.5 for profession, country and sport, with margins of +1.5 to +1.6 and intervals above zero; office
   (26 items) needs 2.3 and has a wide interval (+0.4 to the greeting, −1.3 to +1.0).
3. **What a person is known for needs more strength but is also removed while the name stays readable.** Recall of "known for" falls under 10% at b = 2.3, with
   margins +0.7 (+0.2 to +1.0) and +0.8 (+0.5 to +1.1). The strongest association with a name is the last to go.
4. **Marking turns recall into abstention, and only the name's mark does it.** At b\*, 86% of the replies abstain and 8% give another answer (4% unmarked). Invented
   names get a specific answer in 0 to 4% of replies at every strength. Marking the phone number instead leaves recall at 93%.
5. **The other methods remove either too little or too much.** Deleting the name sentence or replacing the name removes recall (0%) and the name with it (greeting
   0%; the four-way choice near chance, 46% and 35%). The instruction keeps the name (99%, 100%) but leaves 57% of the four types' recall, while it removes "known
   for" completely: it acts on the kind of question, the mark on the name.
6. **The effect is limited to well-known people, because only for them does the model recall anything from a record.** Asked directly, the model answers about 67%
   of facts correctly for people with 20 or more sitelinks; with the same people named in a record, it answers 4% (5–9 sitelinks), 6%, 21%, 48% and 60% (100+).
   Among the people it does link, more famous people need more strength: Spearman correlation of the half-removal strength with log sitelinks +0.33 (+0.21 to +0.45).
7. **On the stock model the result is weaker, because the stock model refuses.** It declines to recall facts about a person in a customer record (unmarked recall
   73%; it fails the 85% check), recall needs similar strength (b\* 1.7) but reaches only 13%, and "known for" cannot be removed before readability fails
   (margins −0.2 and −0.6).

## 4. What it means

A mark on a name, trained to make a text unbelieved, separates two things the model does with the name: using what it knows about the person, and reading the
name. On a model that does not refuse, with the direction trained on that model, the separation is wide (about 1.5 strength units) and reliable for the facts a
record most often leaks, and still positive for the strongest association. The two alternatives that need no training each fail one side: redaction loses the
name, an instruction leaves most of the recall. The measure of success is what the model generates; the probability the model assigns to its original reply is
not a reliable measure for long free-text answers (section 6).

## 5. Relation to other approaches

Redaction and pseudonymisation are the standard defences for personal data in prompts; they remove the leak with the name. Instructions to use only the
provided context rely on compliance and, here, leave most recall. Unlearning and model editing remove knowledge from the weights for every context; the mark here
acts only where it is placed, at inference, and needs no per-person training. Activation steering usually adds a vector at every position; this one is added
on a span only.

## 6. Limits and open questions

- **Scope:** well-known people only (above about 20 sitelinks for this 8B model). A larger model would probably link names to people at lower fame.
- **One model family so far.** Qwen3-8B (stock and abliterated) is prepared as a handoff (`RUN_RECALL_QWEN.md`); a second seed of the direction, paraphrases of
  the questions, other record templates and a baseline direction (mean difference between known and invented names) are not yet run.
- **Measurement:** facts are scored by matching Wikidata aliases (hand-checked samples; "known for" is the noisiest); the half-removal strength is computed from
  the teacher-forced probability of the unmarked reply, which falls only 23% of the way at b = 2.5 for "known for" while generated recall is already 7% (once a long
  reply's own opening is forced the model continues it), so the fame analysis uses the four short-answer types only.
- Small cells: office (26 items), sport (17), and the lower fame bands (3 to 25 people).

## Appendix A. Settings

| Setting | Value |
|----------|--------------------------------------------------|
| Direction training (simple3) | lr 5×10⁻⁴, 2 epochs, batch 4 × accumulation 4, reading and open-question weights 3, 840 steps on the abliterated model; rows rebuilt with the model as teacher |
| Strengths | 0.25, 0.5, 0.75, 1, 1.25, 1.5 to 2.8 in steps of 0.1, 3 |
| Decoding | greedy, up to 32 new tokens; thinking off |
| Split | by person within each fame band, 20% dev, 80% test |
| Thresholds (fixed before the sweep) | recall under 10% (b\*, on dev, four types); readability fall of more than 10 points; a readability test kept if at least 90% correct unmarked on dev |
| Sanity checks | unmarked recall on kept facts at least 85%; invented names give a specific answer in under 15%; the phone mark lowers recall by no more than 5 points; name spans decode exactly |
| Bootstrap | over people, 1,000 resamples |

## Appendix B. Where the numbers come from

Results 1 to 5: `main/recall/results/raw/exp_pii_recall3_llama31-abliterated-simple3.json`, tables by `main/recall/scripts/exp_pii_recall3_eval.py`. Result 6:
`main/fame/results/raw/exp_pii_recall2_filter_llama31-abliterated-bands-r0.json` by `main/fame/scripts/exp_pii_recall2_bands_eval.py` (figure `main/fame/figures/recall2_fame_gradient.png`).
Result 7: `main/recall/results/raw/exp_pii_recall3_llama31-stock-simple3.json`. The comparison with the earlier simple2 recipe is in `RECALL_DESIGN.md` (an engineering record, not part of this report). Stage 1 (20 public figures; the choice of model and direction): `archive/stage1_public_figures/RECALL_STAGE1.md`.
