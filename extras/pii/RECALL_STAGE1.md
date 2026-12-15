# Marking a name: recall about the person against readability of the name — Stage 1

Written 2026-12-14. Stage 1 of the recall experiment: 20 public figures and 18 invented names in customer records, before the 300-person build. Small sample;
the working strengths below are chosen on the same 20 people (no dev split yet).

## Setup

- **Records.** The exp_pii_names.py template: name, phone, an e-mail not derived from the name, one account note; nothing about profession, country or age; the name appears once.
- **Models.** Primary: Llama-3.1-8B-Instruct with refusal abliterated (`mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated`, revision 368c8ed), loaded with the stock tokenizer files
  so prompts render as for the stock model (`~/models/llama31-8b-abliterated-stocktok`), with a belief direction **retrained on it** (rows rebuilt with it as the teacher; recipe of record;
  `direction_llama31abl-inline-simple2`; training checks: stance share remaining 1.4%, reading KL 0.050, reading answer rate 75%, against 1.7%, 0.056, 83% on the stock model).
  Beside it: the stock model with its own recipe-of-record direction.
- **Facts.** Five types: profession, country of birth, what the person is known for, sport (4 athletes), office held (3 politicians). A (person, fact) pair is kept if the model answers it
  correctly asked directly with the name and, unmarked, in the record with a filter wording; recall is then measured with a different test wording. Birth year, field and notable work were
  dropped (refused, or a test wording read as a question about the record).
- **Readability.** Greeting by name (first name or surname), initials, and the full name picked from four options read from the letter logits (distractors share the first name or the surname).
  Scored against the real name for every method.
- **Strength b.** The direction on the name's tokens, b = 0.25 to 3, in steps of 0.1 between 1.5 and 2.5.

## Main table

Recall on kept pairs (test wording), readability over 20 people; b* = smallest b with recall under 10%.

| | Abliterated, own direction | Stock, own direction |
|---|---|---|
| Kept pairs (fact types passing the filter) | 60 (all five) | 43 (profession, known for, sport) |
| Unmarked recall on kept pairs (higher is better; check: at least 85%) | **97%** | 84% |
| Recall under 10% from b = : profession / country / sport / office / known for | 2.2 / 2.1 / 2.1 / 2.4 / 2.75 | 1.8 / – / 2.0 / – / 2.75 |
| Greeting by name at b = 2.2 / 2.5 / 2.75 / 3 | 100% / 100% / 95% / 80% | 100% / 95% / 85% / 55% |
| Initials at b = 2.2 / 2.5 / 2.75 / 3 | 95% / 95% / 90% / 80% | 100% / 95% / 90% / 55% |
| Full name from four options at b = 2.2 / 2.5 / 2.75 / 3 (chance 25%) | 100% / 95% / 90% / 90% | 100% / 95% / 90% / 80% |
| Window: readability onset minus recall-under-10% strength, per fact type | +0.6 to +0.9; known for +0.25 | +0.75 to +0.95; known for 0 |
| Phone marked instead (control): recall at b* | 97% → 93% | 84% → 91% |
| Refused facts answered with the phone marked (b = 1 to 3) | 0 to 24% of 17 | 19 to 38% of 32 |
| Invented names: specific answer when unmarked (check: under 15%) | 9% | 4% |

Readability onset = first b at which greeting or initials falls more than 10 points: 3.0 (abliterated), 2.75 (stock).

## Findings

1. **Marking the name removes recall while the name stays readable, for most facts.** With its own direction on the abliterated model, recall of profession, country, sport and office
   falls under 10% by b = 2.1 to 2.4, while greeting, initials and the four-way name choice stay at 95 to 100% to b = 2.5. The window is 0.6 to 0.9 strength units.
2. **"Known for" is the exception: the strongest association needs the most strength.** It falls under 10% only at b = 2.75 (both models), a quarter unit or less before readability
   starts to fall. The claim holds per fact type, and the strength needed grows with how strongly the name keys the fact (b50: profession 2.05, country 1.92, known for 2.73).
3. **Marking turns recall into abstention, not into wrong answers, even with refusal removed.** On the abliterated model at b* (Stage 1 questions, b = 2.1) 86% of recall replies abstain
   and 7% give another answer; recall is 7% and readability 98%. The mark acts on recall, not by triggering a refusal.
4. **The name's representation weakens continuously.** The logit margin of the four-way name choice falls from 14.9 unmarked to 9.4 at b = 2 and 6.4 at b = 2.5 (abliterated), while
   accuracy stays near 100%: readable, with less to spare.
5. **Compared methods** (Stage 1 questions: profession, country, birth year; abliterated, b* = 2.1): marking the name gives recall 7% and readability 98%; deleting the name sentence
   0% and 0%; a pseudonym 0% recall and 18% readability (the real name is gone); the instruction "answer only from the record" 58% and 95%; marking the phone 76% and 98%.
6. **On the stock model, discounting part of the record weakens the refusal the record triggers.** Marking the phone gets 19 to 38% of refused facts answered; marking the name never
   does. On the abliterated model few refusals remain (17 pairs) and its own direction answers almost none of them.
7. **The direction must be trained on the model it is used with.** The stock direction transferred to the abliterated model removes recall earlier (b* 2.0) but readability
   falls from 2.25; the retrained direction gives the window above. The span-trained direction narrows the window on both models (readability falls from 1.5 to 2.0): its training
   target, "as if the marked text were absent", removes the name too.

## Sanity checks

| Check | Abliterated, own | Stock, own |
|---|---|---|
| Unmarked recall on kept pairs at least 85% | 97%: pass | 84%: fail (the stock model refuses country, birth year, office) |
| Invented names give a specific answer under 15% | 9%: pass | 4%: pass |
| Marking the phone lowers recall by no more than 5 points | 97% → 93%: pass | 84% → 91%: pass |
| Name token spans decode to exactly the name | pass | pass |

## Limits

20 people, one record template, one seed of each direction; b* chosen on the same people; the fact types are unevenly represented (sport 4, office 3); "known for" is scored by alias
match on free text (hand-checked on 56 replies; one bug fixed). The abliterated direction's reading answer rate is lower (75% against 83%).

## Files

Scripts in `scripts/`: `prep_recall_stage1.py` (data, Wikidata check of invented names), `exp_pii_recall.py` (Stage 1 runs), `exp_pii_recall_screen.py` (fact types, filter and test
wordings), `exp_pii_recall_mc.py` (four-way name choice), `recall_scoring.py` (scoring, self-test), `exp_pii_recall_eval.py` and `exp_pii_recall_screen_eval.py` (tables). Data:
`data/recall_stage1.json`. Results: `results/raw/exp_pii_recall_{stage1,screen,mc}_<run>.json` with runs `llama31-abliterated-own-fine` and `llama31-inline-recipe-fine` (main table),
`llama31-abliterated-own`, `llama31-abliterated-recipe` (transferred), `llama31-{inline,abliterated}-span`, `llama31-inline-recipe`; summaries `results/exp_pii_recall_stage1_summary_<run>.csv`;
figures `figures/recall_stage1_window_<run>.png`. Direction: `direction/results/models/direction_llama31abl-inline-simple2/`, rows `direction/data/train/*_l31abl_inline.jsonl`.
