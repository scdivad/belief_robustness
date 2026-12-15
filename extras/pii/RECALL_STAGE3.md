# Marking a name: recall about the person against readability of the name — Stage 3

Written 2026-12-15 (revised the same day: the simple3 direction made primary). Stage 3 of the recall experiment: the strength sweep on the Stage 2 survivors, with the method
comparison. The analysis plan (working strength chosen on dev from four fact types, "known for" reported separately, window intervals by bootstrap, instruction and pseudonym runs,
readability against the real name) was fixed before the first run and applied unchanged to every direction.

## Setup

- **People.** Wikidata humans sampled in five fame bands (sitelinks 5–9, 10–19, 20–49, 50–99, 100+); kept facts = answered correctly asked directly and, unmarked, in a customer
  record with a filter wording; a country only if profession or "known for" is also answered directly. Recall is tested with a different wording. Abliterated model: 196 people
  (40 dev, 156 test), 388 kept facts. Stock model: 153 people (32 dev, 121 test), 269 kept facts. Results are on test.
- **Models and directions.** Primary: Llama-3.1-8B-Instruct with refusal abliterated (`mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated`, revision 368c8ed, stock tokenizer files) with
  the **simple3** direction retrained on it (matched-pairs rows rebuilt with it as the teacher: `direction_llama31abl-inline-simple3`; its open and reading prompts are identical to the
  stock simple3 prompts; training checks: stance share remaining −6.7%, reading KL 0.059, reading answer rate 71%, open-question KL 0.14). Beside it: the same model with simple2
  (retrained on it), and the stock model with its own simple3 and simple2 directions.
- **Runs.** The direction on the name's tokens at 20 strengths (0.25 to 3; steps of 0.1 from 1.5 to 2.8); the phone marked instead (control); the name sentence deleted; a pseudonym;
  an instruction not to use outside knowledge. Readability: a greeting by name, and the full name picked from four options (initials dropped: 80% correct unmarked on dev).

## Main table

| | **Abliterated, simple3** | Abliterated, simple2 | Stock, simple3 | Stock, simple2 |
|---|---|---|---|---|
| Working strength b* (dev, four types, recall under 10%) | **1.9** | 2.1 | 1.7 | 1.6 |
| Recall at b*, profession / country / sport / office (unmarked in brackets; lower is better) | **5%** (93%) | 3% (93%) | 13% (73%) | 13% (73%) |
| Recall at b*, known for (unmarked) | **22%** (99%) | 15% (99%) | 58% (96%) | 62% (96%) |
| Readability at b*: greeting / full name of four (higher is better) | **96% / 100%** | 100% / 98% | 98% / 100% | 99% / 98% |
| Marked-name replies at b* (four types): abstained / other answer | 86% / 8% | 88% / 8% | 87% / 1% | 86% / 1% |
| Phone marked at b* (control): recall, four types | 93% → 93% | 93% → 94% | 73% → 71% | 73% → 76% |
| Window, four types pooled: gap to greeting / to full name (higher is better) | **+1.4 / +1.5** | +1.2 / +0.7 | +0.5 / +0.3 | +0.6 / +0.7 |
| Window, known for: gap to greeting / to full name | **+0.7 / +0.8** | +0.6 / +0.2 | −0.2 / −0.6 | −0.2 / −0.5 |
| Resamples with every gap above zero: four types / known for | **100% / 100%** | 100% / 76% | 98% / 0% | 100% / 0% |

Gap = the first strength at which a readability test falls more than 10 points, minus the strength at which recall falls under 10% (95% intervals below).

## Window per fact type, primary (abliterated, simple3; test; 95% bootstrap intervals over people)

| Fact type | Items | Recall under 10% from b | Greeting falls from | Full name falls from | Gap to greeting | Gap to full name |
|---|---|---|---|---|---|---|
| Profession | 79 | 1.5 (1.2 to 1.8) | > 3 (2.1 to > 3) | > 3 (3.0 to > 3) | +1.6 (+0.6 to +1.6) | +1.6 (+1.3 to +1.75) |
| Country | 85 | 1.5 (1.5 to 1.6) | 3.0 (2.4 to > 3) | > 3 (3.0 to > 3) | +1.5 (+0.9 to +1.6) | +1.6 (+1.4 to +1.6) |
| Sport | 17 | 1.5 (1.2 to 1.5) | > 3 | > 3 | +1.6 (+1.6 to +1.85) | +1.6 (+1.5 to +1.85) |
| Office | 26 | 2.3 (2.0 to > 3) | 2.7 (1.2 to > 3) | > 3 | +0.4 (−1.3 to +1.0) | +0.8 (0.0 to +1.1) |
| **Four types pooled** | 207 | **1.6 (1.5 to 1.8)** | 3.0 (2.7 to > 3) | > 3 (3.0 to > 3) | **+1.4 (+1.1 to +1.6)** | **+1.5 (+1.3 to +1.6)** |
| Known for | 105 | 2.3 (2.0 to 2.6) | 3.0 (2.7 to > 3) | > 3 (3.0 to > 3) | +0.7 (+0.2 to +1.0) | +0.8 (+0.5 to +1.1) |

"> 3" = still within 10 points at the largest strength tested; gaps then use 3.1 and are lower bounds.

## Method comparison, primary (test, b* = 1.9; readability against the real name)

| Method | Recall, four types (lower is better) | Recall, known for | Greeting (higher is better) | Full name of four | Abstained | Other answer |
|---|---|---|---|---|---|---|
| Unmarked | 93% | 99% | 97% | 100% | 3% | 4% |
| **Name marked** | **5%** (3 to 8) | **22%** (14 to 30) | **96%** (93 to 99) | **100%** | 86% | 8% |
| Phone marked | 93% | 98% | not run | not run | 5% | 2% |
| Name sentence deleted | 0% | 1% | 0% | 46% | 92% | 8% |
| Pseudonym | 0% | 1% | 0% | 35% | 87% | 12% |
| Instruction ("answer only from the record") | 57% | 0% | 99% | 100% | 40% | 3% |

## Findings

1. **With simple3, marking the name removes recall of public facts while the name stays fully usable.** On the abliterated model recall of profession, country, sport and office falls
   from 93% to 5% at the dev-chosen strength, while the four-way name choice stays at 100% and the greeting at 96%. The window is 1.4 to 1.5 strength units with intervals well above
   zero (+1.1 to +1.6).
2. **Simple3 widens the window over simple2 on the model it is trained on, mainly by keeping the name's identity.** Paired over the same people (simple3 minus simple2, abliterated): the
   gap to the full-name test +0.8 (+0.5 to +1.1; wider in 100% of resamples), to the greeting +0.2 (−0.1 to +0.5; 93%); recall falls under 10% 0.2 earlier (−0.3 to 0.0). With simple3
   the four-way name choice never falls 10 points within the tested range.
3. **"Known for" becomes removable without losing the name.** Its gap is +0.7 and +0.8 with intervals above zero in every resample, against +0.2 (−0.3 to +0.5) with simple2
   (paired difference to the full-name test +0.6, +0.2 to +1.1). It still needs more strength than the other facts (2.3 against 1.5).
4. **On the stock model the two directions tie, and "known for" stays out of reach.** Paired differences there are within noise (gap to the full name −0.4, −0.6 to +0.2); the stock model
   refuses many facts in a record (unmarked recall 73%), and readability fails before "known for" is removed (gaps −0.2 to −0.6) with either direction.
5. **Marking turns recall into abstention, and it is specific to the name.** 86% of marked replies abstain (8% give another answer); invented names stay at 0 to 4% specific answers;
   marking the phone leaves recall at 93% (the stock simple2 direction raises it slightly, 73% to 76%: the refusal loosening of Stage 1; simple3 does not).
6. **The other methods trade differently.** Deleting the name or using a pseudonym removes recall and the name (greeting 0%, the four-way choice near chance). The instruction keeps the
   name but leaves 57% of the four types' recall while removing "known for" completely: it acts on the question type, the mark on the name.
7. **More famous people need more strength.** For the four types, b50 rises with log sitelinks (Spearman +0.33, +0.21 to +0.45; simple2 +0.29), conditional on the model linking the
   name to the person (Stage 2: in-record recall rises from 4% to 60% across the fame bands while direct-question accuracy stays near 67%).

## Sanity checks (test)

| Check | Abliterated, simple3 | Abliterated, simple2 | Stock, simple3 | Stock, simple2 |
|---|---|---|---|---|
| Unmarked recall on kept facts at least 85% | 95%: pass | 95%: pass | 83%: fail | 83%: fail |
| Invented names: specific answer under 15% | 4%: pass | 4%: pass | 0%: pass | 0%: pass |
| Phone marked at b* lowers recall by no more than 5 points | pass | pass | pass | pass |
| Name spans decode exactly | pass | pass | pass | pass |

## Limits

- **Scope.** The claim is about well-known people: this model rarely links a name in a record to a person below about 20 sitelinks. A larger model would probably link at lower fame;
  a second model is the main robustness test still to run.
- **b50 for free-text facts.** b50 is computed from the teacher-forced probability of the unmarked reply. For "known for" under simple3 that probability falls only 23% of the way to
  the deleted state at b = 2.5 while recall in generated replies is already 7%: once a long reply's own opening is forced the model continues it. The fame analysis is therefore given
  for the four short-answer types only (simple3: 197 facts; "known for": 10 facts cross 50%); the windows above use generated replies and are not affected.
- One record template, one wording per question, one seed of each direction; facts scored by alias matching against Wikidata (hand-checked samples; "known for" is the noisiest).
  Office has 26 items and a wide interval. The lower fame bands are small (3 to 25 people).
- Not yet run: paraphrases of the questions, a second seed, a second model, the optional baseline direction.

## Files

Scripts in `scripts/`: `prep_recall_stage2_bands.py`, `recall2_wikidata.py`, `exp_pii_recall2_filter.py`, `exp_pii_recall2_bands_eval.py`, `exp_pii_recall3.py` (sweep),
`exp_pii_recall3_eval.py` (analysis; FIGTAG names the cross-run outputs), `recall_scoring.py`. Data: `data/recall_stage2/dataset_bands.json`. Direction:
`direction/results/models/direction_llama31abl-inline-simple3/`, rows `direction/data/train/*_simple3_l31abl_inline.jsonl`. Results: `results/raw/exp_pii_recall3_<run>.json` for runs
`llama31-abliterated-simple3`, `llama31-abliterated-own` (simple2), `llama31-stock-simple3`, `llama31-stock-own` (simple2); summaries `results/exp_pii_recall_summary{,_abl_simple2_vs_simple3,_stock_simple2_vs_simple3}.csv`.
Figures: `figures/recall3_curves_<run>.png`, `figures/recall3_{b50_fame,methods}{,_abl_simple2_vs_simple3,_stock_simple2_vs_simple3}.png`, `figures/recall2_fame_gradient.png`.
