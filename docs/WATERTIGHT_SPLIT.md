# Article-separated training and held-out data

Implemented on branch `watertight-split`, based on `origin/simplify-data` at
`7fe489d`. The cleaned stance recipe is the baseline. This change strengthens
the SQuAD reading/open split; it does not change stance prompts or measurements.

## Split definition

`seplib/data_split.py` joins source questions into connected components when they
share a source article, canonical question text, or canonical true/fake passage.
Canonicalization applies Unicode NFKC, case folding and whitespace normalization.
All members of a component stay on one side, including transitive duplicates.
This prevents the same article or canonical exact passage appearing across sides.
It does not establish semantic independence or detect arbitrary paraphrases.

The seeded assignment selects whole components closest to 100 held-out questions.
It never splits an article to satisfy a count. On the supplied source it obtains
exactly 100 held-out / 900 training questions, from 48 article components. The
held-out articles are Warsaw (18 questions), Martin Luther (22), Newcastle upon
Tyne (20), Immune system (19), and Prime number (21).

The assignment is stored in `direction/data/splits/`, with a source-content hash,
configuration, groups, all question assignments, and a manifest hash. The two
builders validate the same manifest. Changed sources/configuration or a tampered
manifest fail rather than silently selecting a new split. Seeded assignment is
independent of source file order. Keep the manifest fixed across model/layout
comparisons; use a new path for a deliberately changed dataset or split.

## Audit and training guard

SQuAD reading/open rows carry their source ID, article, passage fingerprints and
manifest hash. `direction/scripts/audit_split.py` validates these fields against
the manifest and scans actual student prompts, teacher prompts and replies for
full opposite-side question/passage text. It checks all supplied objectives,
including stance and Alpaca rows, before any training filtering or subsampling.
Train/held-out sharing within a file or across reading/open files is rejected.
Sharing a question between two training objectives is allowed and intentional.

The builder wrapper audits complete row files after generation. The trainer runs
the same audit before model loading and saves `split_audit.json` with its run.
Old row files lack the manifest provenance and are rejected; they must be rebuilt.
Use new row tags and run names to keep comparisons traceable.

## Validation on the supplied data

| Source split | Shared articles | Shared question texts | Shared passage texts |
|---|---:|---:|---:|
| Previous question-ID split | 44 | 0 | 306 |
| Article/duplicate-component split | 0 | 0 | 0 |

CPU-only previews ran through both real row builders, including formatted student
and teacher prompts. Their joint audit passed: reading 1,436 training + 100
held-out rows, open 640 training + 60 held-out rows. The preview includes the
persuasive-summary and Alpaca training prompts. It does not generate teacher
replies, so the final post-generation audit remains required. No training or GPU
generation has been launched for this split.

Eight focused tests pass: stable assignment under reordered input, article
group integrity, transitive duplicate/question/fake grouping, immutable manifest,
invalid source rejection, historical question-split compatibility, and detection
of mislabeled rows, missing provenance and leakage through another objective's
teacher reply. Tests: `python -m unittest discover -s tests -p test_data_split.py -v`.

## Commands

From this checkout, create/check the default source manifest:

```
python direction/scripts/audit_split.py
```

Preview the actual prompts without generating targets (use the existing model
environment for imports; no model is loaded):

```
SPLIT_PLAN_DIR=outputs/split_audit/plans python direction/scripts/build_reading_rows.py
SPLIT_PLAN_DIR=outputs/split_audit/plans python direction/scripts/build_open_rows.py
python direction/scripts/audit_split.py --rows outputs/split_audit/plans/reading_rows_l31i_inline.jsonl outputs/split_audit/plans/open_rows_l31i_inline.jsonl
```

For real row generation, unset `SPLIT_PLAN_DIR`, use fresh row tags, and run the
usual `01_build_rows.sh` then `02_train.sh`. The default is the article split.
`SQUAD_SPLIT_MODE=question` reconstructs the old source assignment for audits;
it intentionally exposes article/passage overlap and is not a safe split.
The generated-row guard will reject actual cross-side text leakage in that mode.

## Interpretation and remaining work

Keep the cleaned recipe, training budget, and evaluation prompts fixed when
comparing splits. Report that article separation changes evaluation difficulty,
not just a score: old question-split checkpoints may have seen the new held-out
articles. Such a comparison diagnoses leakage; it is not a blind test of models
trained on independently unseen data.

These held-out rows are used in periodic training checks, so they are validation
data. Reserve an additional article-separated final test set before selecting
hyperparameters or making a final generalization claim. Benchmark overlap with
NQ/TriviaQA is outside this SQuAD split audit and requires a separate provenance
check. The audit covers source/article identity and canonical exact text, not
paraphrase leakage or model pretraining contamination.
