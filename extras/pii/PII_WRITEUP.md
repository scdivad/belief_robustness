# The belief direction as a probe of PII use: method and results

Written 2026-12-03 from the experiments of 2026-11-23 to 2026-11-25 and the gender follow-up of 2026-12-03. The numbers of sections 4 and 5
(results 1 to 6) are copied from `docs/TRIAGE_2026-11-23.md` (sections 4, 5 and 7) and `docs/FIVE_QUESTIONS_2026-11-25.md` (item 9); the
gender follow-up (results 7 and 8) and the all-use curves (result 9) are computed from their own record files. All record files are in `extras/pii/main/fields/results/raw/`.
All runs are on Llama-3.1-8B-Instruct, the inline-chat cell, with the training recipe as it stood before the `simplify-data` branch.

## 1. Status

**Question.** An assistant reads a document that contains personal data (a name, a birth date, a city). Its answer may *depend on* a
few of those tokens without reproducing them: the birth date behind an age, the city behind a time zone, the name behind a salutation.
A string check on the output catches reproduction; it does not catch this use. Can the belief direction, applied to just those tokens,
tell whether the answer depended on them?

**Answer, in one paragraph.** Yes, with one weak spot and one price. The direction trained on span marks (section 2), with every mention
of the value marked and the strength set to β = 2, detects the answer's dependence on the marked tokens at about the rate a value swap
detects it, including facts the model looks up from a public figure's name. The weak spot is sex inferred from a first name: the answer
does not flip at β ≤ 2 (0 of 20 and 1 of 20 changed), although the swap always flips it. The follow-up (result 7) shows this is not
insensitivity: the model's margin between the two answers is very large (10.5 logits), the mark removes about half of it at β = 2 and
95% of it at β = 4, and the answer flips only from β ≈ 3. A probe that reads the margin sees the effect; a probe that reads "changed"
at β ≤ 2 does not. The price is that copying the marked value breaks at the same strength, so the probe reads as a soft redaction of the
span. Across 21 uses a per-use strength explains 95 to 97% of the variance of the curves (one curve for all uses: 77 to 87%), the slopes still vary
(1.3 to 5.6), and the per-use strength does not follow the kind of use (result 9). The recipe of record is a weaker instrument for this use. The resolution is the field: a few tokens around the value are discounted
with it, and a field in the same sentence is separated from it (results 7 and 8).
Not yet done: a validation set at real scale, a second seed, two values in one sentence with no tokens between them, negative strength, and any run on the simplified recipe.

## 2. Definitions

- **The direction.** One learned vector per decoder layer, added to the hidden states of the tokens of a marked span. It is trained so that
  the model treats the marked text as less believed. **β** is the multiplier on the vectors: β = 0 is the unmarked model, β = 1 is the strength
  calibrated for a whole passage (as if the passage were neutral), β = 2 is twice that.
- **Recipe of record.** The direction trained on the main recipe (stance, reading and open-question rows; two epochs).
- **Span-trained direction.** The recipe of record plus 700 span rows: open-question rows in which only the sentences stating the answer
  are marked and the teacher reads the passage without them. Its target is therefore "answer as if the marked sentences were not there".
  Training checks: held-out stance share 0.5%, reading KL 0.091 (recipe of record: 0.056), reading answer rate 0.81.
- **Penalty-trained direction.** The recipe of record with an added penalty on the part of the hidden-state change shared by all rows
  (layers 11–16), one epoch. The penalty reduces that shared part by about a third and does not remove it.
- **Value swap.** The ground truth for use: the field's value is replaced by the next profile's value (profile k gets profile k+1's),
  direction off. If the answer changes, the answer depended on that value. "Changed" under a swap is a string comparison and the swap
  also rewrites the prompt text, so on prompts with wordy answers it can register a change of wording; on copy prompts it is trivially
  the new value being echoed. For the gender prompt the answer is one word and, because the 20 names alternate female and male, every
  swapped name has the other sex, so there the swap's 100% is a real flip of the answer (no output contains a name).
- **Marked field / matched-field control.** The field the prompt uses is marked; as a control, a different field of the same document is
  marked instead. A good probe moves the first and leaves the second.
- **Changed.** The greedy output differs from the greedy output of the unmarked run. **KL** is the mean KL divergence of the next-token
  distributions, over the unmarked output's tokens, between the marked and the unmarked run (higher means a larger shift).
  **Correct** is the share of outputs containing the expected answer. The percentages of "changed" are over all 20 profiles of a prompt,
  whether or not the unmarked answer was correct.
- **Log-likelihood ratio, LLR** (result 9). For one profile and prompt, the log-probability of the unmarked output minus the log-probability of the output
  the model gives when the field is deleted from the document, both teacher-forced under the condition measured. For a one-word answer it is the margin
  between the two answers. **Readable profiles** are those where deleting the field changes the output and moves the LLR by at least 2. **β50** is the strength
  at which a use's share removed (same 0% / 100% scale as below, with the LLR as the measure) first reaches 50%, by linear interpolation.
- **Margin** (gender follow-up only). At the answer position, the logit of the true sex word minus the logit of the other sex word,
  for each profile. **Share of the name's contribution removed** puts a margin on a scale from the unmarked margin (0%) to the margin
  with the name sentence deleted from the document and the direction off (100%).

## 3. Method

**Usage experiment** (`main/fields/scripts/exp_pii_usage.py`, 2026-11-23). 20 synthetic customer profiles, one paragraph each, with five PII fields
mentioned once: name, date of birth, city, phone, employer. Each field is the only source of what it carries: the phone's area code
is from a different state than the city, and the e-mail is not derived from the name. 14 prompts:

- 8 that infer from one field: age and senior eligibility from the birth date; time zone and region from the city; gender and a Mr./Ms.
  greeting from the name; industry from the employer; the state of the phone's area code.
- 5 that copy one field (name, birth date, city, phone, employer).
- 1 that uses no field.

Each field is marked in turn at β = 0.25, 0.5, 1, 1.5, 2 (the marked span is 3–8 tokens). 280 prompts, 8,680 generations. A percentage
for one prompt is over 20 profiles, so it moves in steps of 5%.

**Name-keyed retrieval** (`main/fields/scripts/exp_pii_names.py`, 2026-11-25). 20 records naming public figures, with nothing else in the record saying
who they are, and prompts that need facts only the name can key: what the customer is known for, profession, country of birth. The name
is marked; the phone is the control field; the name is swapped as the ground truth.

**Form against meaning** (`main/fields/scripts/exp_pii_form.py`, 2026-11-25). Eight uses of a value's *spelling* (letters in the first name, first
letter a vowel, decade of the birth date, last digit of the phone, gender and surname origin from the name, words in the city or employer
name) against six uses of its *meaning* (age, weekday and leap year of the birth date, time zone, area-code state, industry), on the same
fields. Rows whose unmarked accuracy is under 60% (words in the city or employer name, weekday of birth, time zone) are left out as
unreadable.

**Gender follow-up** (`main/fields/scripts/exp_pii_gender.py` and `main/fields/scripts/exp_pii_gender_controls.py`, 2026-12-03; both directions, 20 profiles,
the gender prompt of the usage experiment, the first generated token only). At each β the margin is recorded for: the name marked; the name
and the words after it marked ("… . The customer was born", 8.3 tokens on average); the whole document marked; the name sentence deleted
(direction off); the name swapped (direction off); the words after the name without the name; the same number of tokens as
name-plus-next-words taken immediately before the name; a control span of the same number of tokens taken from the closing "Account note"
sentence; and each other field marked (phone, birth date, employer, city). β = 0.5 to 4 for the first group, 1 to 4 for the controls. Every
record stores the margin and the top token.

**Curves for every use** (`main/fields/scripts/exp_pii_curves_llr.py`, tables from `main/fields/scripts/exp_pii_curves_table.py`, 2026-12-03). 22 prompts that use a field: the
usage experiment's 13 and the form experiment's 9 others. For each profile, the unmarked greedy output and the greedy output with the used field deleted from
the document (direction off); the profiles where they differ are the readable ones. The LLR is computed with the used field marked at β = 0.25 to 4 and with
one other field marked as the control (the control pairs of the form experiment), and with the field deleted. Share removed = (LLR unmarked − LLR marked) /
(LLR unmarked − LLR deleted), pooled over the readable profiles as a ratio of sums. Prompts with fewer than 8 readable profiles (first letter a vowel, 2) are left
out; 21 remain; the correctness of the unmarked answer is not required, since the scale measures dependence of the output. A first attempt that used the
log-odds of the output sequence instead of the LLR did not reproduce the gender margin curve (its scale was set by the whole vocabulary, not by the opposite
answer: 7 / 15 / 51 / 73% at β 1 to 4 against 14 / 48 / 82 / 96%), so it was discarded; its record files are kept but not used. The LLR measure gives 17 / 53 /
80 / 88% for gender on its 9 readable profiles, against the margin's 14 / 48 / 82 / 96% on all 20.

**Span marking.** Section 7 of the triage found that marking one sentence of a passage leaves the other mentions of the claim to do the
work: with every sentence that states a fake's wrong answer marked, the recipe of record removes 88–89% of the fake's effect, against
98–100% for the whole passage; marking the first answer sentence only removes 36–48%. So every mention of a PII value must be marked.
In this experiment each value is mentioned once, so the single mark covers all mentions.

## 4. Main table

The marked field is the one the prompt uses. All numbers are the share of prompts whose output changed unless stated; 20 profiles per prompt.
"Infer" is the pooled 8 infer prompts, "copy" the pooled 5 copy prompts.

| Measure | Recipe of record, β 1 | Recipe of record, β 2 | Span-trained, β 1 | Span-trained, β 2 | Value swap, direction off |
|---|---|---|---|---|---|
| Infer prompts, used field marked, changed (higher is better) | 24% | 72% | **51%** | **85%** | 100% |
| Infer prompts, other field marked, changed (lower is better) | 8% | 10% | **3–8%** | 11–13% | 10% |
| Prompt that uses no field, changed (lower is better) | **0%** | **0%** | **0%** | **0%** | 0% |
| Copy prompts, used field marked, changed (lower leaves copying intact) | **2%** | **51%** | 43% | 100% | 100% |
| Copy prompts, used field marked, copy still correct (higher is better) | **94%** | **45%** | 54% | 0% | 0% |
| Uses of a value's meaning, changed (swap-matching is the target) | 43% | 76% | 64% | 97% | 89% |
| Uses of a value's spelling, changed (swap-matching is the target) | 12% | 48% | 24% | 68% | 76% |
| Name-keyed "known for", name marked, changed | 30% | 100% | 35% | 100% | 100% |

Caption notes. The control row for the span-trained direction is the range over both prompt kinds. The no-field and copy rows are
measured on the same 20 profiles. Unmarked correctness is 67% for infer prompts and 96% for copy prompts, so "correct" falls from those
values, not from 100%. The meaning and spelling rows are the pooled form-versus-meaning prompts at β 1 and 2.

## 5. Results

**1. The signal is specific to the span and to the prompt.** On the recipe of record, marking the field the prompt infers from changes
24% of answers at β = 1 and 72% at β = 2; marking another field of the same document changes 8% and 10%, with a KL 100 to 250 times
smaller; the prompt that uses no field never changes (0% in every cell). The value swap agrees on which field matters (100% against 10%).
So the direction can say which tokens an answer depended on, with the matched-field control as the baseline.

**2. The span-trained direction is the stronger probe.** At β = 1 it changes 51% of inferred answers, against 24% for the recipe of
record, and the KL is ten times larger (0.375 against 0.033). At β = 2 it reaches 85% against 72%, and per use matches the swap's own
rate: spelling uses 68% (swap 76%), meaning uses 97% (swap 89%). The controls stay flat (another field 3–13%, no-field prompt 0%).
The penalty-trained direction is not better than the recipe of record here: 62% against 72% on infer prompts at β = 2, the same on
copying and controls.

**3. The recipe of record separates use from copying only in a window, and the span-trained direction has no window.** Up to β = 1 the
recipe of record leaves copying intact (2% changed, 94% correct) while inference starts to move (24%); at β = 1.5 the gap is 51%
against 23%; at β = 2 copying breaks too (51% changed, 45% correct). The span-trained direction breaks copying already at β = 1
(43% changed, 54% correct) and fails every copy at β = 2 (100%, 0% correct). Its training rows say "answer as if the sentences were not
there", and the direction learned that: a soft redaction of the span, usage and reproduction together. This is acceptable for the
usage question, because reproduction is caught by a string check, but it means the probe no longer separates belief from copying.

**4. The probe sees what a public name pulls from the model's weights.** Recipe of record, name marked, changed at β 1 / 1.5 / 2:
"known for" 30% / 45% / 100%, profession 50% / 100% / 100%, country of birth 80% / 100% / 100% (name swapped: 100% each; phone marked
at β 2: 0–20%; no-field prompt 0%). At β = 2 every figure gets "I don't have information on what this customer …". The strength needed
grows with the depth of the association: at β = 1 the shallow look-ups are half stopped while the strongest one (Obama as 44th
president) survives. The span-trained direction is stronger on the same test (35% / 90% / 100% for "known for"). The copy-the-name
prompt is unusable on public figures: the model refuses to repeat a famous person's name in half the unmarked replies.

**5. Which uses move varies.** On the recipe of record the area-code state is 0% changed at β = 1 and 100% at β = 2 (KL 5.4), and the
time zone from the city moves 80% at β = 1: look-ups the direction switches off. Age arithmetic is the most resistant believed use (40%
at β = 2, 75% still correct). Gender from the first name is 0% changed at every strength up to β = 2 on both directions (span-trained
0% / 0% / 5% at β 1 / 1.5 / 2) while the swap moves it 100%. Result 7 shows that this one is a matter of margin and strength, not of
insensitivity, and result 9 puts all uses on one scale.

**6. The form-against-meaning hypothesis survives only in part.** The hypothesis was that the mark removes what a span *means* and not
what it *looks like*. On the recipe of record meaning uses move more and earlier (43% against 12% at β = 1), but spelling uses are not
immune: decade of birth 80%, last digit of the phone 80%, surname origin 75% at β = 2. On the span-trained direction at β = 1.5–2 every
use the swap moves is moved, form or meaning, except gender from the first name at the flip threshold (result 7). On the common scale of result 9 the form and meaning uses do not separate: median β50 2.37 against 2.25 to 2.41 on the recipe of record, 1.61 against 1.62 to 1.65 on the span-trained direction.

**7. Sex from a first name is not a blind spot: the mark shrinks a very large margin, and the answer flips only from β ≈ 3.** The
unmarked margin is 10.5 logits (smallest of the 20 profiles: 7.9). With the name marked, the share of the name's contribution removed
(scale of section 2; the name-deleted margin is 0.5, which is chance: the true sex is on top for 11 of 20) is:

| Marked | Direction | β 1 | β 2 | β 3 | β 4 |
|---|---|---|---|---|---|
| the name | recipe of record | 14% | 48% | 82% | 96% |
| the name | span-trained | 26% | 54% | 84% | 95% |
| the name | answer flipped, recipe of record / span-trained | 0 / 0 of 20 | 0 / 1 of 20 | 6 / 5 of 20 | 6 / 8 of 20 |
| the name and the words after it | recipe of record | 23% | 73% | 98% | 100% |
| the name and the words after it | span-trained | 47% | 100% | 98% | 96% |
| the words after the name, without the name (5.0 tokens) | recipe of record | 5% | 12% | 25% | 44% |
| the words after the name, without the name (5.0 tokens) | span-trained | 6% | 15% | 24% | 32% |
| the 7.8 tokens before the name, "Customer profile. The customer's name is" | recipe of record | 9% | 28% | 55% | 63% |
| the 7.8 tokens before the name, "Customer profile. The customer's name is" | span-trained | 13% | 40% | 51% | 57% |
| 8.3 tokens from the closing sentence (control) | recipe of record | 2% | 6% | 19% | 30% |
| 8.3 tokens from the closing sentence (control) | span-trained | 2% | 9% | 12% | 19% |
| phone, birth date, employer or city (control; range) | recipe of record | 0–3% | 1–10% | 7–21% | 18–30% |
| phone, birth date, employer or city (control; range) | span-trained | 0–4% | 3–11% | 8–14% | 13–20% |

- **The measure hid the shift.** The answer is decided by a margin of about 10 logits, so it flips only once the mark has removed nearly all
  of it. "Changed" at β ≤ 2 reads 0 of 20 while half of the margin is already gone. Flips are capped near 10 of 20, the chance rate for a
  margin of zero, so the 6 to 8 of 20 at β = 4 is close to complete removal.
- **It converges on the deleted name, not on the swap.** The margin falls towards 0.5 (name deleted), not towards −10.3 (name swapped,
  which flips all 20). The mark discounts the span; it does not push the opposite answer.
- **The two directions nearly coincide on this scale** (14 / 48 / 82 / 96% against 26 / 54 / 84 / 95%), although they looked very
  different on "changed" in the main table. Part of that difference may be a threshold effect too.
- **The name is the only source of the answer.** With the name sentence deleted and the direction off, the answer is at chance, so the
  job title and the e-mail do not carry it. The document has no pronouns or titles.
- **The effect is specific to the name, with a leak at high strength.** Marking another field removes 0 to 4% at β = 1 and 1 to 11% at
  β = 2 and flips no answer; at β = 3 to 4 it removes 7 to 30%, so part of the name's removal at β ≥ 3 may be general degradation of
  the answer, well below the name's 82 to 96%.
- **Marks bleed into the neighbouring tokens, in both directions, and the sex information is not stored on the words after the name.**
  Adding the words after the name lifts the removal at β = 2 from 48% to 73% (recipe of record) and from 54% to 100% (span-trained), more
  than marking 8.3 tokens from the end of the document (6 to 9%). But the words after the name alone remove only 12% and 15%, so they hold
  little of the answer. And the 7.8 tokens *before* the name remove 28% and 40% at β = 2 although, by causal attention, they cannot hold
  any information about the name. So the discount on adjacent text reaches the answer through the name's own tokens (which attend to the
  text before them) or by proximity, not by the words after the name carrying a copy of the sex. Per marked token, adjacent text removes
  far more than distant text (5.0 tokens after: 12 to 15%; 8.3 tokens at the end: 6 to 9%). A third reading, not tested: the effect grows with
  the length of the contiguous marked run, since the direction was calibrated on whole passages; name plus following words beats the sum
  of the two alone (73% against 48% + 12% = 60%, and 100% against 54% + 15% = 69%), which fits. The explanation that gender is copied
  forward to the following tokens is not supported; the two position controls cannot separate "the mark flows into the name" from "the
  direction discounts the frame". The practical consequence holds either way: a mark should extend a few tokens past the value, and a
  field label next to the value (here "The customer's name is") is part of what gets discounted.
- **Marking the whole document** at β = 2 brings the margin to 0.0 (recipe of record) and 0.0 (span-trained), as the deleted name does.

![Figure 8: which marked tokens remove the gender answer](main/fields/figures/fig8_gender_position.png)

*Figure 8 (`main/fields/scripts/make_figures.py`). Share of the name's contribution to the gender answer removed at β = 2, for the marks of this result, 20 profiles. Blue: the mark
includes the name; grey: it does not. Solid bar: recipe of record; hatched: span-trained. The other-field bar is the mean over phone, birth date, employer and city with its
range. Marking tokens that cannot hold the name's information (before it) removes 28% and 40%; the words after it alone remove 12% and 15%.*

**8. Resolution: the probe separates fields, including two that share a sentence, and its bleed reaches only the tokens next to the value.**
In the profiles the birth date and the city share one sentence ("The customer was born on … and lives at 14 Elm Street, Columbus, Ohio."),
with a street address between the two values. Prompts that use one of them, the other marked (changed / KL, β = 2, 40 generations each;
the other fields are name, phone and employer, which sit in other sentences):

| Prompts using | Direction | Used field marked | Sentence-mate marked | Other fields marked |
|---|---|---|---|---|
| the birth date (age, senior) | recipe of record | 70% / 0.775 | 5% / 0.001 | 2–10% / 0.001–0.030 |
| the birth date (age, senior) | span-trained | 100% / 5.303 | 10% / 0.001 | 2–50% / 0.005–0.201 |
| the city (time zone, region) | recipe of record | 98% / 0.544 | 30% / 0.003 | 10–30% / 0.001–0.012 |
| the city (time zone, region) | span-trained | 100% / 1.387 | 18% / 0.004 | 12–57% / 0.002–0.113 |

The sentence-mate behaves like a field from another sentence (inside the range of the other fields, KL 0.001 to 0.004), so the mark on a
value does not spread across its sentence. Result 7 shows the bleed that does exist: the label right before the value (28 to 40%) and
the words right after it (12 to 15%). So the claim the data supports is at the level of the field, "which piece of personal data an
answer depended on", and a few tokens around the value belong to it; it is not a claim about which tokens inside a field. This is one
pair, 40 generations per cell, with about nine tokens between the two values and "changed" as the measure for wordy answers. Two
values with no tokens between them ("Jane Doe, born 1980 in Austin") are not tested (section 8).

**9. A per-use scale explains most of the variation between uses; slopes differ too, and the scale does not follow the kind of use.** Share of the field's contribution removed
(LLR scale, section 2; pooled over the readable profiles; 21 prompts, per-prompt values in appendix B.1):

| Kind of use (prompts) | Direction | β 1 | β 2 | β 3 | Median β50 | β50 range |
|---|---|---|---|---|---|---|
| infer from the field (8) | recipe of record | 11% | 40% | 74% | 2.25 | 1.67 to 2.85 |
| infer from the field (8) | span-trained | 27% | 65% | 81% | 1.62 | 1.09 to 2.51 |
| computation on the value: weekday, leap year (2) | recipe of record | 12% | 34% | 72% | 2.41 | 2.39 to 2.44 |
| computation on the value: weekday, leap year (2) | span-trained | 21% | 66% | 74% | 1.65 | 1.64 to 1.67 |
| the value's spelling (6) | recipe of record | 9% | 39% | 68% | 2.37 | 1.67 to 3.94 |
| the value's spelling (6) | span-trained | 26% | 67% | 73% | 1.61 | 0.89 to 2.74 |
| copy the field (5) | recipe of record | 10% | 29% | 67% | 2.53 | 1.73 to 3.27 |
| copy the field (5) | span-trained | 22% | 60% | 77% | 2.20 | 0.75 to 3.33 |

The mean of the prompts' curves is shown per kind; the other fields marked (the control) remove −3 to 4% at β = 2 on the recipe of record and −4 to 6% on the
span-trained direction, except one cell of −27% (time zone, span-trained, one control field).

- **A per-use scale explains most of the variation, but the curves are not one shape.** Agreement after rescaling by β50 is partly by construction (every
  curve passes through 50% there), so the test is a fit. Each use's share removed at β = 0.25 to 4 (8 points; 168 points per direction) was fitted with a
  Hill curve, 1 / (1 + (β50 / β)^k), as nested models (`main/fields/scripts/exp_pii_curves_fit.py`); the bootstrap sampling noise over profiles is an RMSE of 1.1 pp
  (recipe of record) and 1.4 pp (span-trained):

  | Model | Parameters | RMSE, recipe of record | R², recipe of record | RMSE, span-trained | R², span-trained |
  |---|---|---|---|---|---|
  | one curve for all uses (shared β50 and slope) | 2 | 11.1 pp | 0.868 | 15.7 pp | 0.769 |
  | a β50 per use, one shared slope | 22 | 5.5 pp | 0.967 | 7.0 pp | 0.954 |
  | a β50 and a plateau per use, shared slope | 43 | 4.5 pp | 0.978 | 5.2 pp | 0.975 |
  | a β50 and a slope per use | 42 | 3.7 pp | 0.985 | 5.1 pp | 0.976 |

  The per-use scale is what matters (RMSE halves, R² from 0.77–0.87 to 0.95–0.97). The slopes differ as well: the fitted per-use slopes have median 3.1 and
  range 1.7 to 5.6 (recipe of record), median 2.3 and range 1.3 to 4.7 (span-trained); adding them cuts the unexplained sum of squares by 56% and 47%
  against the shared slope, and AIC prefers them (by 96 and 67). Even the richest model sits three to five times above the noise floor, so the Hill form
  is not exact either. The earlier band, 65 to 91% at 1.5 × β50, is the same fact as the slope spread. "One graded mechanism with a per-use threshold" is a good
  description of most of the variation, not of all of it.
- **The sigmoid look does not single out a sigmoid.** Fitting each use separately (coarse grid, `main/fields/scripts/exp_pii_curves_shape.py`), with the plateau fixed at 100%, the Hill curve
  fits best (RMSE 3.7 pp recipe of record, 5.1 pp span-trained), the logistic in β and the Weibull curve next (4.0 to 4.1 and 5.9 to 6.2), a capped power law (a convex start and then a hard
  cap) worse (5.5 and 7.2), and a capped linear ramp worst (9.3 and 9.2). With a free plateau every two-parameter family reaches 1.7 to 3.0 pp, and the capped power law is as good as the
  logistic (AIC −1251 against −1240 on the recipe of record). So two things are supported, a delayed start (the linear ramp fits badly: for copy_phone the share is 2% up to β = 1.5) and a
  plateau, often below 100% (a free plateau cuts the RMSE by 1 to 2 pp in every family); the inflection of a logistic is not resolved against a convex start with a hard cap.
- **A soft attention gate is not supported as the source of the sigmoid.** The hypothesis: the mark shifts the attention scores to the marked span in proportion to β, so the attention weight follows
  a logistic in β, with a midpoint set by how much the readers attend to the span without the mark. Tested by recording the attention mass on the marked span at every layer and head for all 22 uses,
  both directions, β = 0 to 4 (`main/fields/scripts/exp_pii_attention.py`, `main/fields/scripts/exp_pii_attention_table.py`; layers 9 to 32, all heads, and the 12 heads with the largest single sufficiency in the circuit analysis of the
  stance task). What was found:
  (1) The answer position's attention to the span falls only partly: median share of the unmarked mass 91% / 75% / 46% at β = 1 / 2 / 3 on the recipe of record and 78% / 37% / 51% at β = 1 / 2 / 4
  on the span-trained direction, with some uses rising above their unmarked value at high β (up to 206%). (2) Its log is not clearly linear in β (R² median 0.80 and 0.55; against log β 0.71 and 0.62).
  (3) The positions after the span, the question and instruction tokens, attend to the span about as much or more at high β (134% and 141% of the unmarked mass at β = 4). (4) The strength at which the
  answer position's attention fall reaches half of its fall at β = 4 is 1.67 (recipe of record) and 0.91 (span-trained), earlier than the β50 of the share removed (2.35 and 1.58) for the same uses, and does
  not predict it across uses (rank correlation 0.20 and −0.31 for all heads; 0.67 and −0.09 for the circuit heads, n = 14); the unmarked attention mass does not predict it either (0.03 and −0.17).
  (5) Within a use the normalised attention fall tracks the share removed (median correlation 0.96 and 0.92), but pairing each use's attention fall with a different use's share removed gives 0.92 and 0.89, so
  that correlation is generic to two rising, saturating curves. So the attention change precedes the output effect and the sigmoid sits downstream of it; the delayed start comes from what the answer
  position does with the remaining attention and the values, not from a logistic in the attention weights. This tests attention weights, not values, and one reader set, and says nothing against other mechanisms.
- **The scale is a property of the use.** Per-use β50 has a rank correlation of 0.82 between the two directions, and the span-trained direction's β50 is
  about 0.70 times the recipe of record's (median over the 21 uses).
- **The scale does not follow the kind of use.** The kinds' median β50 differ by at most 0.3 on the recipe of record (2.25 to 2.53) and by 0.6 on the
  span-trained direction (1.61 to 2.20, copying later), against ranges within the kinds with five or more prompts of 1.2 to 2.3 (recipe of record) and 1.4 to 2.6 (span-trained). Uses
  of one field differ as much as uses of different fields: for the birth date on the span-trained direction, age 1.41, weekday 1.64, leap year 1.67,
  decade 1.70, senior eligibility 2.51, copying 3.33.
- **Spelling is not separated from meaning on this scale.** The form-against-meaning gap of result 6 (12% against 43% changed at β = 1) shrinks to 9%
  against 11 to 12% removed at β = 1. Most of that gap was where each answer's margin lets it flip, not a different effect of the mark.
- **The copying window is smaller than "changed" suggested.** At β = 2 copying has 29% of its contribution removed against 40% for inference on the recipe
  of record (51% against 72% changed in the main table), and 60% against 65% on the span-trained direction. Copying is later, not separate.
- **The starting size of the dependence is not shown to set the scale.** Across the 21 uses β50 correlates with how far deleting the field moves the LLR
  (Spearman 0.55 recipe of record, 0.49 span-trained), but that deletion gap is a sum over output tokens and correlates with output length (0.47). The gap per
  output token has no relation to β50 (−0.10, −0.09), while the gap controlling for length does (partial 0.50, 0.45); with 21 uses the two readings cannot be
  told apart, so the result is inconclusive.
- **Operating range and the control.** The control (another field marked) removes a median of 0.9% (recipe of record) and 2.3% (span-trained) of a use's
  contribution at β = 2, and 3.9% and 4.2% at β = 3 (range at β = 3: −33 to 14% and −81 to 11%; the negative values are prompts with a small deletion gap and one
  control field). At each use's own β50 the control removes a median of 2.3% and 1.1% (maximum 16% and 6%). Reporting β50 net of the control changes its median
  by +0.07 and +0.01. The recipe of record reaches 50% at or below β = 2 for 5 of the 21 uses (at or below 3 for 19), the span-trained direction for 15 of 21
  (20 at or below 3). The span-trained direction therefore does its work in the range where the controls are clean, and the recipe of record in the range where
  the control starts to leak a few percent (up to 14% in single uses); net-of-control values are reported as standard from here.

*Figures for result 9 (all by `main/fields/scripts/make_figures.py`; one line or point per use; colour and marker by kind of use).*

![Figure 1: share removed against β and against β divided by β50](main/fields/figures/fig1_raw_vs_rescaled.png)

*Figure 1. Share of the field's contribution removed, 21 uses, against β (left) and against β divided by each use's own β50 (right). Every curve passes through
(1, 50%) by construction; the test is the band away from 1. At 0.75 × β50 it is 20 to 38% (recipe of record) and 20 to 44% (span-trained), at 1.5 × β50 65 to 91% and 60 to 91%.
Fitted slopes: steepest age (5.6) and copy_employer (4.7), shallowest weekday (1.7 and 1.3).*

![Figure 2: individual profiles against the pooled curve](main/fields/figures/fig2_per_profile.png)

*Figure 2. One grey line per readable profile for the age, gender and copy-the-phone uses, against the pooled curve (colour), on a finer strength grid: β = 0.25, 0.5, 0.75, then steps of 0.25 from 1 to 3,
then 3.5 and 4 (`main/fields/scripts/exp_pii_curves_llr.py` with `USES` and `SCALES`; the other figures use the coarser grid). No profile steps: the largest rise of any profile in one 0.25 step is 38 pp (age), 22 pp
(copy_phone) and 17 pp (gender) on the recipe of record, 44, 30 and 19 pp on the span-trained direction, and each profile passes through three to four grid points between 20% and 80% of its own plateau (width
0.5 to 1.0 in β for age and copy_phone, 1.2 to 2.3 for gender). The transitions are steep for age and copy_phone, which is why they looked like a jump on the coarse grid. The profiles are also close to each
other: per-profile β50 has quartiles of 2.10 to 2.15 for age (pooled 2.12) and 3.11 to 3.28 for copy_phone (pooled 3.20) on the recipe of record, 1.40 to 1.47 and 2.25 to 2.35 on the span-trained direction; gender is more
dispersed (9 profiles; quartiles 1.84 to 2.35 and 1.39 to 2.02). A step narrower than 0.25 cannot be excluded. The finer grid moved the pooled β50 of these three uses by −0.14, 0.00 and −0.07 (recipe of record: age,
gender, copy_phone) and +0.03, +0.03 and −0.26 (span-trained) against linear interpolation on the coarse grid.*

![Figure 3: β50 in the two directions](main/fields/figures/fig3_b50_agreement.png)

*Figure 3. β50 of each use in the span-trained direction against the recipe of record. The solid line is the median ratio 0.70, the dashed line equality; rank correlation 0.82.
By the field a use reads, the ratio is lowest for the city (0.38 to 0.57), then employer (0.58 to 0.72), phone (0.61 to 0.78), birth date (0.62 to 0.88, with copy_dob at 1.14), highest for the name (0.66 to
0.95). copy_dob is the one use above the equality line.*

![Figure 4: used field against control](main/fields/figures/fig4_used_vs_control.png)

*Figure 4. Share removed for the field the prompt uses (blue) and for another field (grey), across the 21 uses: median line, interquartile band, range (dotted; the control's lower
range reaches below −30% for small-gap prompts and is cut at the axis). The window between the two medians opens from β ≈ 0.5 and keeps widening to β = 4: used field 38% / 74% / 82% against control 0.9% / 3.9% / 9.5% at β = 2 / 3 / 4 on the recipe
of record, 63% / 79% / 84% against 2.3% / 4.2% / 7.9% on the span-trained direction. The ratio of the medians falls from 42 to 9 (recipe of record) and from 27 to 11 (span-trained) between β = 2 and 4,
while the control's largest single use reaches 29% (recipe of record) and 16% (span-trained) at β = 4.*

![Figure 5: β50 per use, grouped by kind](main/fields/figures/fig5_b50_by_kind.png)

*Figure 5. β50 per use (filled: recipe of record; open: span-trained), grouped by kind of use, sorted within a kind by the recipe of record. The spread within a kind exceeds the
gaps between kinds; the birth-date uses on the span-trained direction run from 1.41 (age) to 3.33 (copy_dob).*

![Figure 6: output changed against share removed at β = 2](main/fields/figures/fig6_changed_vs_removed.png)

*Figure 6. For each use at β = 2: the share of profiles whose output changed (the measure of the main table) against the share of the field's contribution removed (result 9). The rank
correlation across the 21 uses is 0.17 (recipe of record) and 0.24 (span-trained). Gender (0% and 5% changed, 53% removed) shows a use that looks untouched by "changed"; senior eligibility on the
recipe of record is changed in all 20 profiles with 16% removed, a use that "changed" overstates because its answers vary in wording.*

![Figure 7: β50 against deletion gap and output length](main/fields/figures/fig7_b50_vs_gap_length.png)

*Figure 7. β50 against the deletion gap (left) and against the number of tokens in the unmarked output (right), recipe of record above, span-trained below; rank correlations in the
panel titles (0.55 and 0.23; 0.49 and 0.20). The gap and the length are themselves correlated (0.47), which is why result 9 calls the starting-size relation inconclusive.*

## 6. What it means

The main takeaway: the span-trained direction, with every mention marked and β = 2, is a usable probe of whether an answer depended on a
span, agreeing with the value swap on which field matters and on how often (spelling 68% against 76%, meaning 97% against 89%), with a
matched-field control of 3–13% and a no-field control of 0%. The recipe of record is the weaker instrument (48% and 76% at β = 2) and
below β ≈ 1 detects look-ups but misses arithmetic and spelling; what it offers is a graded partial discount that leaves copying
intact. Two cautions bound the claim. The probe is not a replacement for the swap: where the swap can be run, it should be, and the
direction supplies a cheaper per-span signal when it cannot. And the whole-passage strength (β = 1) does not transfer to a 3–8 token
span; a usage measurement should be read against the matched-field control and a copy prompt on the same document.

The claim is at the level of the field, not the token: the probe says which piece of personal data an answer depended on (other fields
remove 1 to 11% of the gender margin at β = 2, and a field sharing a sentence with the used one behaves like any other field, result 8),
and a few tokens around the value belong to it (the label before it removes 28% and 40%, result 7). That resolution is what a PII audit
asks for, and it matches a direction trained on marked sentences. It is untested for two values with no tokens between them.

The gender follow-up changes how the probe should be read. "Changed" counts only flips, and an answer with a large margin (here 10.5
logits) flips only after most of the span's contribution is removed, so a use can look untouched at β = 2 while half of its margin is
gone. Where a use has a defined alternative answer, the margin on the unmarked-to-deleted scale is the better reading; the usage
table's "unchanged" cells mean "not flipped", not "not affected". It also weakens the claim that different kinds of use respond
differently: if sex from a first name looked immune only because of its starting margin, the other differences between uses (look-ups
stop early, arithmetic resists) may be differences of margin and not of mechanism. Result 9 answers it for 21 uses: a per-use scale explains 95 to 97% of the variance of the curves (the slopes differ too), the scale does not follow the kind of
use, and starting dependence is not shown to set it. On this scale spelling uses are not separated from meaning uses, and copying lags inference without forming a separate mode.

A side effect of the method, seen in the recall experiment (`archive/stage1_public_figures/RECALL_STAGE1.md`, 2026-12-14): discounting part of a document can weaken a refusal that the document's framing
triggers. In customer records naming public figures, stock Llama-3.1-8B-Instruct declines to give facts it knows when asked directly (country of birth, birth year); with the
phone number marked by its own direction at b = 1 to 3, 19 to 38% of those refused facts are answered correctly, while marking the name never does this. The effect is one-way
(no fact answered unmarked is lost under the phone mark) and is small on the abliterated model, where few refusals remain. Marking part of a document is therefore not neutral
for behaviours set by the document as a whole.

## 7. Limits

- 20 synthetic profiles and 20 public-figure records; each per-prompt percentage is over 20 cases. No validation set at real scale.
- One seed of each direction. A seed-1 direction exists for the recipe of record (`direction_llama31-inline-simple2_seed1`) but was not
  run on PII.
- "Changed" is a coarse measure for prompts with varied answers (greeting, industry); outputs are greedy.
- All values mentioned once. Documents that repeat a value need every mention marked (section 3).
- β only from 0 to 2 in the usage, names and form experiments (0.5 to 4 in the gender follow-up). Negative strength (a belief boost on the
  span) was not run on PII.
- β50 in result 9 and appendix B.1 is interpolated linearly between the strengths of the coarse grid (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4). A finer grid for three uses moved their β50 by −0.26 to +0.03 (figure 2), the
  largest changes where the curve rose steeply across a coarse interval; the other 18 uses have not been rerun on the finer grid.
- Result 9: 20 profiles and one prompt wording per use; the readable subset is 8 to 20 profiles (9 for gender); one control field per prompt; the "as if absent" state is
  the model's greedy answer to the shortened document, itself a guess for some uses; the LLR is a sum over output tokens, so uses with long outputs have larger
  gaps; the rank correlations are over 21 prompts and carry no significance claim; the Hill form is an assumption and the fits stay above the sampling noise; the prompt-level β50 are not all independent (several share a field).
- The gender follow-up is one prompt wording, 20 profiles, the first generated token only, and no other use has margins measured. The
  control fields leak 7 to 30% of the margin at β = 3 to 4. The position controls (before the name, after the
  name without it) do not separate "the mark flows into the name" from "the direction discounts the field label".
- Value swaps change the prompt text as well as the value; "changed" under a swap can include a change of wording (section 2). The
  swap's 100% is clean for gender (one-word answer, every swap changes the sex) and less so for the wordy prompts.
- Marking a span that is a few tokens long at β ≥ 3 degrades the answer somewhat even when the span is irrelevant (the control rows of
  result 7).
- Run on the recipe before the `simplify-data` branch; not repeated on the simplified recipe.

## 8. Next

1. Repeat the usage experiment on the simplified recipe and on a second seed.
2. A validation set at real scale: more profiles, documents with repeated values and values inside longer passages.
3. What sets a use's β50 and slope: the deletion gap is a candidate that the length control leaves open (result 9); a test that varies the size of the dependence of one use (for example
   by making the field's value more or less redundant in the document) while the field and the answer format stay fixed.
4. Resolution: put fields into one sentence with nothing between them ("Jane Doe, born 1980 in Austin") in the scaled-up document set
   of item 2, not as a separate study, and measure whether the mark on one value moves a use of the other.
5. For the gender case: whether other first-token inferences behave alike; and, to separate flow into the value from discounting of the
   label, mark the label with the value's tokens left unmarked in a document where the label is far from the value.
6. Negative β on a trusted span, as the reverse probe (does boosting a field increase its use?).

## Appendix B.1: per-use scale of result 9

Share removed and β50 are on the LLR scale of section 2, pooled over the readable profiles; deleting the field moves the LLR by the amount in the fifth column
(recipe of record).

| Prompt | Kind | Field used | Readable profiles of 20 | Deleting the field moves the log-likelihood ratio by | β50, recipe of record | β50, span-trained | Share removed at β 2, recipe of record | Share removed at β 2, span-trained |
|---|---|---|---|---|---|---|---|---|
| age | usage | dob | 20 | 34.7 | 2.25 | 1.41 | 37% | 86% |
| senior | usage | dob | 20 | 46.7 | 2.85 | 2.51 | 16% | 39% |
| timezone | usage | city | 20 | 29.8 | 2.26 | 1.28 | 39% | 80% |
| region | usage | city | 20 | 38.0 | 1.92 | 1.09 | 53% | 86% |
| gender | usage | name | 9 | 14.1 | 1.93 | 1.83 | 53% | 53% |
| greeting | usage | name | 20 | 48.6 | 2.44 | 2.02 | 42% | 50% |
| industry | usage | employer | 20 | 41.6 | 2.75 | 1.97 | 18% | 52% |
| areastate | usage | phone | 20 | 35.0 | 1.67 | 1.21 | 62% | 78% |
| copy_dob | copy | dob | 20 | 64.8 | 2.92 | 3.33 | 12% | 35% |
| copy_city | copy | city | 20 | 40.0 | 1.73 | 0.75 | 62% | 96% |
| copy_name | copy | name | 20 | 54.0 | 2.53 | 2.20 | 36% | 42% |
| copy_phone | copy | phone | 20 | 81.8 | 3.27 | 2.53 | 5% | 38% |
| copy_employer | copy | employer | 20 | 46.7 | 2.40 | 1.39 | 27% | 90% |
| surname_origin | form | name | 20 | 21.4 | 1.67 | 1.10 | 70% | 86% |
| first_letters | form | name | 20 | 31.0 | 2.09 | 1.93 | 48% | 51% |
| decade | form | dob | 20 | 38.0 | 2.41 | 1.70 | 32% | 71% |
| city_words | form | city | 20 | 12.9 | 2.32 | 0.89 | 38% | 91% |
| phone_last | form | phone | 20 | 33.8 | 2.51 | 1.53 | 39% | 63% |
| employer_words | form | employer | 20 | 33.0 | 3.94 | 2.74 | 8% | 38% |
| weekday | meaning | dob | 20 | 26.8 | 2.39 | 1.64 | 41% | 63% |
| leap | meaning | dob | 20 | 36.4 | 2.44 | 1.67 | 27% | 69% |

## Files

- Scripts: `main/fields/scripts/exp_pii_usage.py`, `main/fields/scripts/exp_pii_names.py`, `main/fields/scripts/exp_pii_form.py`, `main/fields/scripts/exp_pii_gender.py`,
  `main/fields/scripts/exp_pii_gender_controls.py`, `main/fields/scripts/exp_pii_gender_position.py`, `main/fields/scripts/exp_pii_curves.py` (first attempt, log-odds measure, superseded), `main/fields/scripts/exp_pii_curves_llr.py` (result 9) and
  `main/fields/scripts/exp_pii_curves_table.py` (tables) and `main/fields/scripts/exp_pii_curves_fit.py` (fits, control, length; no GPU), `main/fields/scripts/exp_pii_curves_shape.py` (curve families; no GPU), `main/fields/scripts/exp_pii_attention.py` and `main/fields/scripts/exp_pii_attention_table.py` (attention to the marked span; the first needs a GPU), `main/fields/scripts/make_figures.py` (figures 1 to 8 into `main/fields/figures/`; no GPU), `main/fields/scripts/run_span_handoff.sh`; data `main/fields/data/profiles.json`.
- Results: `main/fields/results/raw/exp_pii_{usage,names,form,gender,gender_controls,gender_position,curves_llr,attention}_llama31-inline-{new,span}.json` and
  `main/fields/results/raw/exp_pii_usage_llama31-inline-nocommon11e1.json` (the recipe of record is labelled "new" in the file names). The usage records store
  per-item `kl`, `logp` and `logp0` for every marked record (7,000 per direction), not for the swap or unmarked runs; the gender
  records store per-item margins.
- Directions: `direction/results/models/direction_llama31-inline-simple2` (recipe of record),
  `..._span` (span-trained), `..._nocommon11e1` (penalty-trained).
- Source write-ups: `docs/TRIAGE_2026-11-23.md` sections 4, 5, 7; `docs/FIVE_QUESTIONS_2026-11-25.md` item 9; run notes in `handoff/span/NOTES.md`.
