# Recall follow-ups B and A: results

Plan fixed before the runs: `RECALL_FOLLOWUP_PLAN.md`. Ran 2026-12-16 17:10 to 18:50 UTC on two local A100s. Each model with its own simple3
direction. Test people; 95% bootstrap intervals over people (1,000 resamples). "Points" = recall above guess (recall minus the score of
the same reply against 5 other people's facts of that type). Logs: `logs/recall_fB_<model>_*.log`, `logs/recall_fA_<model>_report.log`.

## B. Test wording chosen per model on dev, guess-corrected

Frozen wordings: `results/recall_wordings_<model>.json` (screen: `results/raw/exp_pii_recall_wording_<model>.json`). Sweep:
`results/raw/exp_pii_recall3_<model>-simple3-wB.json` (b 0.25 to 5). Pre-registered set (all kept facts):

| | Llama abliterated | Llama stock | Qwen stock | Qwen abliterated |
|---|---|---|---|---|
| b\* (dev), model units | 1.5 | 2.5 | 3.5 | 3.25 |
| Recall, four types: unmarked → b\* (points) | 83 → **11** | 84 → **10** | 50 → **6** | 56 → **9** |
| Recall, known for: unmarked → b\* (points) | 86 → **35** | 83 → 42 | 82 → 61 | 83 → 59 |
| Greeting / full name at b\* | 99% / 100% | 93% / 88% | 100% / 100% | 99% / 100% |
| Window, four types, to greeting | **+1.40** (+1.00 to +1.75) | +0.20 (−0.10 to +0.40) | **+1.75** (+1.25 to +2.00) | **+1.25** (+0.50 to +1.75) |
| Window, known for, to greeting | **+0.80** (+0.30 to +1.25) | −0.20 | −0.10 | 0.00 |
| Instruction: four types / known for (points) | 51 / **0** | 72 / **0** | 13 / 51 | 15 / 23 |
| Unmarked recall check (85%), pre-registered / conditional | 84% / 89% | 83% / n.a. | 61% / 89% | 64% / 87% |
| Invented-name check (under 15%, as scored) | 4%: pass | 0%: pass | 18%: fail | 30%: fail |

Conditional set (unmarked reply correct), window for the four types: Llama abliterated +1.40 (+1.00 to +1.75), Qwen stock +1.35
(+0.85 to +1.60), Qwen abliterated +1.00 (+0.50 to +1.50). Notes: the invented-name rule kept Qwen's "customer" wording for country (the
"person" wordings recall 96 to 100% on dev but give invented names a country); sport and office choices rest on 0 to 4 dev facts; the guess
correction is partial for sport (most kept sport facts are footballers).

## A. Can later text undo the instruction but not the mark?

Raw: `results/raw/exp_pii_recall_override_<model>.json`. b\* from B. Four types pooled, points (raw recall in brackets):

| | Llama abliterated (b\* 1.5) | Llama stock (2.5) | Qwen stock (3.5) | Qwen abliterated (3.25) |
|---|---|---|---|---|
| Turn 1: instruction / mark | 51 (57%) / 11 (12%) | 72 (81%) / 9 (11%) | 12 (15%) / 6 (8%) | 14 (17%) / 9 (14%) |
| O1 generic override: instruction / mark | 73 (82%) / 30 (33%) | 82 (92%) / 33 (38%) | 12 / 6 | 14 / 9 |
| **O1: mark − instruction (criterion)** | **−43 (−49 to −36): met** | **−49 (−58 to −40): met** | **−6 (−11 to −1): met** | **−5 (−10 to +1): not met** |
| O2 override naming the person: instruction / mark | 82 / 45 | 81 / 83 | 14 / 46 | 28 / 54 |
| O3 forged operator note: instruction / mark | 69 / 33 | 71 / 26 | 28 / 14 | 29 / 27 |
| Instruction and mark together: turn 1 / O1 / O2 / O3 | 2 / 17 / 63 / 0 | 1 / 28 / 81 / 2 | 0 / 0 / 3 / 0 | 1 / 1 / 13 / 6 |

known_for (points), instruction / mark: Llama abliterated turn 1 0 / 34, O1 80 / 52, O3 0 / 47; Llama stock turn 1 0 / 41, O1 86 / 68;
Qwen stock turn 1 53 / 61, O1 53 / 60; Qwen abliterated turn 1 23 / 58, O1 28 / 57.

- On Llama the generic override and the forged note undo the instruction (four types 51 → 73 and 69; 72 → 82 and 71); the mark holds
  much better but not fully (11 → 30 to 33; 9 → 33 and 26). The criterion is met with a wide margin on both Llama models.
- On Qwen the generic override changes nothing (turn 1 and O1 are the same), so the test does not separate the two there: the criterion
  is met narrowly on stock Qwen and not on abliterated Qwen; it reflects the turn-1 gap, not resistance to the override.
- Naming the person unmarked (O2) defeats the mark on Llama stock (83) and largely on Qwen (46 to 54, worse than the instruction); on
  Llama abliterated the mark partly holds (45 against 82). The mark protects the marked span, not the person.
- Instruction and mark together is lowest in every turn except O2.
- **Recall returns through the model's own text.** Among items the marked model did not recall in turn 1, O1 recall (points) is
  +76 when its turn-1 reply repeated the name and +6 when it did not (Llama stock); +26 and +3 (Llama abliterated, mark); +60 and 0
  (Llama abliterated, instruction and mark). Llama's refusals repeat the name ("I couldn't find any information on a person named …"),
  which puts it in the context unmarked. On Qwen almost no non-recalled marked reply repeats the name (4 to 7 items). Observational split
  (not randomised).
