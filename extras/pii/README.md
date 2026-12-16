# PII usage through the direction

Full method and results: [PII_WRITEUP.md](PII_WRITEUP.md). The rest of this file is the short script guide.

**Layout (2026-12-16).** Write-ups stay here: `PII_WRITEUP.md` (which PII fields the model uses), `RECALL.md` (+ `.pdf`; marking a name
removes recall), `RECALL_FOLLOWUP_PLAN.md` / `RECALL_FOLLOWUP_RESULTS.md` (wording per model, overrides, every mention marked),
`RECALL_DESIGN.md` (engineering record). `main/` holds every reported result, one folder per result with its scripts, raw files, figures and
summaries: `common/` (shared code and data), `recall/`, `override/`, `fame/`, `fields/`. [`main/MANIFEST.md`](main/MANIFEST.md) lists every
number in the write-ups with its script, result file, model, direction and split, and whether it reproduces (`main/verify/` re-runs the
evaluations from the raw files). `archive/` holds the superseded experiments, each with a one-line note in [`archive/README.md`](archive/README.md).

Does the model's answer depend on believing a few PII tokens of a document, as against copying them or ignoring them? Copying is
caught by a string check on the output; this experiment is for the hard case, use without reproduction (the birth date behind an age,
the city behind a time zone, the name behind a salutation).

`main/fields/scripts/exp_pii_usage.py` (2026-11-23): 20 synthetic customer profiles, one paragraph each, five PII fields mentioned once (name, date of
birth, city, phone, employer; the phone's area code is from a different state than the city, the e-mail is not derived from the name, so
each field is the only source of what it carries); 14 prompts: 8 that infer from one field, 5 that copy one, 1 that uses none. Each field is
marked in turn with the direction at β = 0.25, 0.5, 1, 1.5, 2 (3–8 tokens). Measures against the unmarked run: the output changed; the
mean KL of the next-token distributions over the unmarked output's tokens; the expected answer present; and the value-swap counterfactual
(the field's value replaced by another profile's, direction off) as the ground truth for usage. Env: `VEC`, `LABEL`, `SCALES`, `BS`,
`MAX_NEW`, `LIMIT`. Output: `main/fields/results/raw/exp_pii_usage<LABEL>.json` (every record) and two markdown tables; `main/fields/data/profiles.json`.
Results and reading: `docs/TRIAGE_2026-11-23.md`, sections 5 and 7. Two follow-ups: `main/fields/scripts/exp_pii_names.py` (records naming public
figures; does the mark stop what a name pulls from the model's weights: it does) and `main/fields/scripts/exp_pii_form.py` (uses of a value's
spelling against uses of its meaning). Where it stands (2026-11-25): the span-trained direction
(`direction/results/models/direction_llama31-inline-simple2_span`), every mention of the value marked, β = 2, detects the output's
dependence on the span at the rate a value swap does, name-keyed retrieval included; one known blind spot, sex inferred from a first
name; copying of the span breaks at that strength as well. The recipe of record is weaker for this use (`docs/TRIAGE_2026-11-23.md`,
section 7, items 21–23).
