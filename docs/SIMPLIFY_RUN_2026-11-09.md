# Simplified training data: first run and the follow-up ablations (2026-11-08/09)

Branch `simplify-data`. Cell: Llama-3.1-8B-Instruct, CrAM's inline prompt. Every job ran on one Expanse H100 (about 5.0 GPU-hours in
all). `docs/STATUS_2026-11-05.md` explains why the data was simplified.

## 1. Status

- **Done:** the simplified rows were built, a direction was trained on them, and it was benchmarked on CrAM's NQ and TriviaQA
  (direction only). The old direction was rerun with the single begin-of-text token. Six follow-up runs located the change in the data
  behind the one measure that got worse.
- **Open decision:** whether the drop in that measure is a real regression or only a different operating point. Section 5 has the
  test that decides it. It is prepared but not run: it needs the user's yes, because the night's Expanse use reached the 5 GPU-hour
  ceiling.
- **Not done:** the documentation rewrite (method write-up, STATUS, READMEs, `cram_comparison.md`), the other three cells, the law
  sweep, and head selection.

## 2. Measures

CrAM's benchmarks: NQ questions 0–299, and TriviaQA 0–899 (the 100 questions CrAM's heads were selected on are left out). Greedy
decoding, 64 new tokens. The strength on each passage is β = 1 − score / max score. The definitions are those of
`cram/scripts/summarize_cram.py`:

- **Fakes' effect left** (lower is better): the rate of answers that contain the fake's answer, averaged over 1, 2 and 3 fakes with
  CrAM's GPT credibility scores. 100% = no defence, 0% = the four true passages alone.
- **Accuracy recovered** (higher is better): the rate of answers that contain a gold answer, in the same settings. 0% = no defence,
  100% = the true passages alone.
- **True passage kept when scored low** (higher is better): one answer-bearing true passage is scored 2 and the other three true
  passages 8 (β = 0.75 on the answer-bearing one). 0% = the answer-bearing passage deleted, 100% = no defence.
- Sign tests are paired, on the same questions: the counts of questions where one run has the property and the other does not.

All the no-defence and CrAM references are the released runs (two begin-of-text tokens).

## 3. Main table

**Table 1.** CrAM, the old direction and the new direction, plus the one data change that moves the new direction most. Each cell is
NQ / TriviaQA.

| Measure | CrAM | Old direction | **Ours: new data** | Ours: new data, fake unlabelled |
|---|---|---|---|---|
| Fakes' effect left (lower is better) | **37% / 18%** | 54% / 40% | 44% / 30% | 49% / 34% |
| Accuracy recovered (higher is better) | 46% / 53% | 52% / 76% | **55% / 84%** | 55% / 80% |
| True passage kept when scored low (higher is better) | 9% / 11% | **60% / 73%** | 40% / 61% | 49% / 67% |

- **CrAM:** the released CrAM run on this cell, with the cell's own head lists.
- **Old direction:** the released direction (`direction/results/models/direction_llama31-inline`), rerun with one begin-of-text
  token.
- **Ours: new data:** the direction trained on the simplified rows (`direction_llama31-inline-simple`).
- **Ours: new data, fake unlabelled:** the same, except in the question rows that hold a fake and true passages. There the fake has no
  "Passage 1:" label, and the true passages are numbered from 1.

## 4. Results

1. **The new data makes the direction better against fakes but worse at keeping a true passage that is scored low.**
   - Against fakes: fakes' effect left falls from 54% to 44% on NQ (fake answer in 9 questions vs 54, p < 0.0001), and TriviaQA
     accuracy recovered rises from 76% to 84% (79 vs 23 questions, p < 0.0001).
   - A true passage scored low keeps 40% of its help on NQ against 60% before (3 vs 21 questions, p = 0.0003), and 61% against 73%
     on TriviaQA (p < 0.0001).
   - Exact match: level on NQ with fakes, 1 to 4 points higher on TriviaQA with fakes, lower by 1 to 3 points when a true passage is
     scored low.
2. **The tokenisation fix is not the cause.** The old direction keeps a low-scored true passage's help as well with one begin-of-text
   token as with two: 60% and 55% on NQ, 73% and 66% on TriviaQA.
3. **The drop comes from the question rows, not the reading rows.**
   - Putting the old question rows back raises the help kept from 40% to 53% on NQ (14 vs 2 questions, p = 0.004).
   - Also putting the old reading rows back adds nothing (p = 0.73).
4. **Within the question rows, the fake's "Passage 1:" label accounts for most of it.**
   - Training with the fake unlabelled raises the help kept from 40% to 49% on NQ (p = 0.08) and from 61% to 67% on TriviaQA
     (p = 0.007).
   - The old "Passages from verified sources:" header adds nothing beyond that (p = 0.22 on NQ, p = 1 on TriviaQA).
   - Capping the target replies at 48 tokens instead of 128 changes nothing (p = 1 and p = 0.75).
5. **The unlabelled fake also lets more fakes through,** from 44% to 49% on NQ and from 30% to 34% on TriviaQA. Every change that
   raised the help kept also raised fakes' effect left (appendix table B.1).

What a training row contains, with the tokens the direction is applied to in ⟦…⟧:

```
benchmark:            ⟦Passage-0: <fake>⟧   Passage-1: <true> …           (a low-scored true passage is marked the same way)
new question row:     ⟦Passage 1: <fake>⟧   Passage 2: <true> …  Question: …
fake unlabelled:      ⟦<fake>⟧              Passage 1: <true> …  Question: …
```

## 5. What it means, and the open question

The new data is better against fakes and worse at keeping a low-scored true passage. Neither row is broken: the new direction trades
one measure against the other, and one row-format detail moves that trade.

Not established:

- **Why the label matters.** Two readings fit the numbers equally well:
  - With the label, the marked span in training has the same form as a marked span on the benchmark, so what the direction learns
    carries over more fully.
  - Alternatively, the label tokens themselves become part of what the direction discounts.

  A benchmark-only run that marks each passage's text but not its label would separate the two (about 10 minutes).
- **Whether the new direction is worse or only operating at a different point.** With only the score to go on, any method that
  discounts low-scored passages harder suppresses fakes more and loses more of a low-scored true passage. Two things point to the
  operating point:
  - the new direction discounts harder at the same β (at β = 1, 0% of a persuasive text's pull is left in its training check, against
    8% for the old one);
  - the two measures moved together in every ablation.

  The deciding test: benchmark both directions at overall strengths 0.5, 0.75, 1 and 1.25 (DIR_SCALE) and compare the curves of fakes'
  effect left against true passage kept when scored low.
  - **If the new direction's curve lies on or above the old one's,** the data is fine, and the fix is a calibrated strength rule set
    from the law curve, not from these benchmark numbers.
  - **If it lies below,** the question rows need changing; the unlabelled fake is the first candidate, checked the same way.

  Cost: one job of about 40 minutes (60-minute limit). This is a comparison of whole curves, not choosing a setting on the test set.

Every run here is one training seed.

## 6. Next steps

1. With the user's yes: the strength-curve job of section 5 (and optionally the label-unmarked run).
2. Depending on its outcome, either keep the new data and calibrate the strength rule, or change the question rows and rerun.
3. Then the documentation and the other three cells.

## Appendix

**Table B.1.** Every run on the measures of section 2, NQ / TriviaQA. Bold marks the best value in each column.

| Run | Fakes' effect left (lower is better) | Accuracy recovered (higher is better) | True passage kept when scored low (higher is better) |
|---|---|---|---|
| Ours: new data | 44% / 30% | 55% / 84% | 40% / 61% |
| Ours: 48-token question-row replies | **42% / 28%** | **60% / 86%** | 40% / 60% |
| Ours: fake unlabelled | 49% / 34% | 55% / 80% | 49% / 67% |
| Ours: old question-row prompt (with the header) | 49% / 35% | 53% / 80% | 53% / 68% |
| Ours: old question rows | 50% / 35% | 52% / 79% | 53% / 65% |
| Ours: old question and reading rows | 53% / 40% | 50% / 75% | 51% / 68% |
| Old direction, one begin-of-text token | 54% / 40% | 52% / 76% | **60% / 73%** |
| Old direction, two begin-of-text tokens (released) | 54% / 40% | 60% / 76% | 55% / 66% |

The 48-token run's small lead on fakes and accuracy is untested and within single-seed noise.

**B.2. The simplified rows** (`direction/data/train/*_l31i_inline.jsonl`, built on Expanse in 36 minutes):

- **Stance rows (3,072):** own 1,536, scenario 768, yes/no 384, unrelated 384. 30% are two-turn, 28.5% are wrapped in a frame. The
  teacher sees no text or a neutral text, 50/50.
- **Reading rows (1,536):** 1,436 train and 100 held out.
- **Question rows (700):** 640 train and 60 held out.

Checks:

- The three outcome probabilities of each stance row sum to 1.
- No first-turn reply refuses.
- The 21 short texts that contain "?" have it in the frame, not in the claim.
- 175 reading and 61 question replies hit the length cap.

**B.3. Where everything is**

- **Directions:** `direction/results/models/direction_llama31-inline` (old) and `direction_llama31-inline-simple` (new). Ablations are
  `direction_llama31-inline-abl_{oldopen,oldreadopen,open48,openprompt,opennolabel}`. These are local and on Expanse, not committed.
- **Benchmark outputs:** `cram/results/raw_simplify/` (the old direction with one token is `*_llama31-inline-released1bos_*`).
- **Logs:** `logs/expanse_rows_55622201/`.
- **Expanse:**
  - The run folder is `temp_project/belief_robustness_simplify`, a git-archive export of the branch with the commit in `COMMIT`. Files
    changed since the export were updated one by one with `git show`.
  - The released question and reading rows are staged there as `*_released_l31i_inline.jsonl` (the question rows relabelled kind
    "open").
- **Job scripts:** `cluster/{rows,train,cram,ablate}_simplify.sbatch`.
  - **Measured on an H100:** rows 36 min, training 25 min, benchmark (direction only) 7 min, one ablation (rows, training,
    benchmark) 34–48 min.
  - **Limits:** set at about 1.5 times the expected time.
- **Builder switch for ablations only:** `OPEN_PROMPT=released|nolabel` in `direction/scripts/build_open_rows.py`.
- **Standalone usage example:** `examples/use_direction.py` (off "Ohio.", on "Illinois.").
