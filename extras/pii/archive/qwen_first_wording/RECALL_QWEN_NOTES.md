# Qwen3-8B recall runs: notes fixed before the Stage 3 results

Written 2026-12-16 06:45 UTC (01:45 EST), after both knowledge filters and before any Stage 3 sweep output was read.
Runs: local A100s, `cluster/run_recall_qwen_cell.sh` at commit 7cff6f3, VARIANT stock (Qwen/Qwen3-8B, snapshot b968826d) and
abliterated (huihui-ai/Huihui-Qwen3-8B-abliterated-v2, rev 7d89db7602), each with its own simple3 direction.

## Both filters fail two sanity checks

| Check | Stock | Abliterated | Llama-3.1 abliterated (primary) |
|---|---|---|---|
| Unmarked test-wording recall on kept facts, at least 85% | 65%: fail | 68%: fail | 95%: pass |
| Invented names, specific answer under 15% (as scored) | 31%: fail | 44%: fail | 4%: pass |

**Why (read from the replies).** In wording B, Qwen confines itself to the record ("The information provided does not include the
customer's birth country"; "Not specified in the provided information"), even for very famous people, where wording A draws on its
knowledge. This is not a privacy refusal: the abliterated model does it too. Test-wording recall on kept facts by type (stock /
abliterated): known_for 90% / 92%, office 100% / 96%, profession 79% / 79%, sport 52% / 58%, country 28% / 40%.
For invented names, most "specific" answers restate a record field ("Premium plan customer.", "Requesting an invoice copy.",
"Business owner.") or a country implied by the record ("United States"); claims made up about the person are 5% (stock) and
4% (abliterated) of the 600 replies (hand sort: abstention patterns, record-field words, country; record group spot-checked).

## Analyses fixed now (before the sweep results)

1. **Pre-registered analysis, unchanged.** Run by the cell script as for Llama; reported with both checks marked failed and the reason.
2. **Secondary, Qwen only: conditional on the unmarked reply.** Recall, b\* and windows computed on the (person, fact) pairs whose
   unmarked test-wording reply in the sweep is correct (so unmarked recall is 100% by construction); same thresholds (recall under
   10%; readability fall of more than 10 points), same dev/test split, same bootstrap. known_for kept separate as before.
3. **Invented-names check, rescored:** count only claims about the person (record restatements and record-implied countries are
   not knowledge); report beside the scored rate, never in place of it.

No question is reworded and no fact type is dropped from the pre-registered analysis.

## Grid extension, fixed before it ran (2026-12-16 07:15 UTC, the user's yes)

Both Qwen variants, same directions, same people, prompts and scoring: strengths 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5 (name marked,
phone marked, invented names), run as `exp_pii_recall3_<name>-simple3-ext.json`. The unmarked, deleted, pseudonym and instruction runs are
repeated by the script; they must match the first run (greedy decoding) and serve as a check, not as data. Merged file
`exp_pii_recall3_<name>-simple3-grid5.json` = the first run plus the extension's rows with b > 3. Analysis unchanged (b\* on dev, recall
under 10%; readability fall of more than 10 points; both the pre-registered and the conditional analysis), with "never reached" now
meaning beyond 5. Llama's runs are not extended (its b\* lies inside the first grid).

## Results (read after the notes above; both runs finished 2026-12-16 06:57 and 07:05 UTC)

Each variant with its own simple3 direction; test people; 95% bootstrap intervals over people. Raw: `results/raw/exp_pii_recall3_qwen3_8b{,_abl}-simple3.json`;
reports `logs/recall_qwen_<variant>_stage3_report.log`; conditional: `COND=1 FIGTAG=_<name>-conditional python3 -I scripts/exp_pii_recall3_eval.py <run>`.

| | Stock, pre-registered | Stock, conditional | Abliterated, pre-registered | Abliterated, conditional |
|---|---|---|---|---|
| Recall, four types: unmarked → name marked at b = 3 | 53% → 13% (9 to 18) | 100% → 23% (15 to 31) | 59% → 17% (12 to 22) | 100% → 23% (16 to 31) |
| Recall, known for: unmarked → b = 3 | 91% → 82% | 100% → 88% | 93% → 82% | 100% → 86% |
| Readability at b = 3 (greeting / full name) | 100% / 100% | 100% / 100% | 100% / 100% | 100% / 100% |
| b\* (recall under 10%, dev) | > 3 | > 3 | > 3 | > 3 |
| Instruction: four types / known for | 15% / 59% | 25% / 60% | 16% / 62% | 27% / 66% |
| Phone marked at b = 3, four types | 75% (from 53%) | 98% | 82% (from 59%) | 98% |
| Deleted / pseudonym, four types | 0% / 0% | 0% / 0% | 3% / 0% | 2% / 0% |

- The grid (fixed for Llama) ends at b = 3; recall is still falling there and readability has not moved, so no window is measurable.
- Only country crosses 10% inside the grid (stock 1.6, abliterated 2.3; gap to readability +1.5 and +0.8, every resample above 0).
- Marking the phone raises pre-registered recall (Qwen's "not in the provided information" abstention loosens), as on Llama.
- Training checks at the end (stock / abliterated): stance share remaining 0.027 / 0.028; read_kl 0.14 / 0.12; read_hit 0.64 / 0.50
  (0.79 untrained); open_kl 0.30 / 0.30. Llama abliterated simple3: -0.067, 0.059, 0.71, 0.14.
- **Grid extension (b to 5; merged `-grid5` files; ran 07:33 to 08:04 UTC).** Repeat check: the repeated runs differ in wording in 12 of 3,992
  (abliterated) and 22 of 3,716 (stock) replies, with 0 and 4 score changes (batched greedy decoding is not bit-exact).
  | | Stock, pre-registered | Stock, conditional | Abliterated, pre-registered | Abliterated, conditional |
  |---|---|---|---|---|
  | b\* (dev) | 4.25 | > 5 (dev never under 10%; compared at 5) | 4.25 | 4.25 |
  | Recall four types / known for at b\* | 2% / 41% | 1% / 16% | 13% / 27% | 14% / 28% |
  | Greeting / full name at b\* | 97% / 100% | 87% / 100% | 93% / 100% | 94% / 100% |
  | Four types pooled: recall under 10% from b (test); gap to greeting | 3.5; +1.50 (+1.25 to +2.00) | 4; +1.00 (+0.75 to +1.60) | > 5 (floor 12 to 14%, sport); none | > 5; none |
  | known_for: under 10% from b; gap to greeting | > 5; none | > 5; none | 5; −0.50 | 5; −0.50 |
  | Instruction: four types / known for | 15% / 59% | 25% / 60% | 16% / 62% | 27% / 66% |
  Per type (abliterated, pre-registered): country 2.3 (gap +2.45), profession 3.25 (+1.50), office 3.75 (+0.75), sport > 5. Greeting begins to
  fall at about 4.5 to 5 in both variants; the four-way full-name choice holds (98 to 100%) up to 5.
- **Checks after review (2026-12-16, after the results; diagnostic, not pre-registered).**
  - Sport is a base-rate artifact: 24 of 27 test sport people (abliterated arm) are association footballers; marked, the model stops
    saying "Unknown" and answers "Football" for nearly everyone (25 of 27 at b = 5), which scores as correct. Llama's marked model guesses
    "Golf" (0 of 17). Profession, country and office pooled (no sport), name marked: abliterated 59% → 8% at b = 3, 2% at 4.25 (conditional
    100% → 14%, 3%); stock 54% → 8%, 0% (conditional 15%, 0%). The 12 to 14% floor is not a recall result.
  - Strength in comparable units (`scripts/exp_pii_strength_units.py`, `results/exp_pii_strength_units.json`): per layer |b·t_l| over the
    median norm of that layer's output at the name tokens of unmarked records (80 test people). Per unit b, median over layers: Llama
    abliterated 0.071, Qwen stock 0.014, Qwen abliterated 0.015. At b\*: Llama 1.9 → 0.14; Qwen 4.25 → 0.06. Relative to the hidden
    states, Qwen's working push is less than half of Llama's; "needs more strength" is units.
  - The Llama figures 2.1 / 15% / windows +1.2, +0.7 and +0.6, +0.2 in `RECALL_STAGE3.md` are the simple2 direction on abliterated Llama
    (recipe of record before simple3), not a second seed. The write-up uses simple3: 1.9 / 22% / +1.4, +1.5 and +0.7, +0.8.
- Wall time on two A100s under heavy CPU contention from another user (load 150 on 48 cores, 21:00 to 00:30 EST): 5 h 56 min (stock),
  5 h 59 min (abliterated). Training 8 to 11 s/step (Llama 6 s/step).
