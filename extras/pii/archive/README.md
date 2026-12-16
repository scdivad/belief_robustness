# Archived PII experiments

Superseded runs, kept as they were (moved 2026-12-16; nothing deleted). Scripts here keep the paths of the old layout (`extras/pii/scripts`,
`results/raw`, `data`) and are not maintained; the reported results and their scripts are in `../main/` (see `../main/MANIFEST.md`).

| Folder | What it was | Why it is superseded |
|---|---|---|
| `stage1_public_figures/` | Recall Stage 1 (2026-12-14): 20 hand-picked public figures, hand-made aliases, the fact screen, the four-way readability test (`exp_pii_recall_mc.py`), directions recipe / span / own simple2 | Replaced by the Wikidata dataset of Stages 2 and 3 (379 people, fame bands, dev/test split); its sweep script `exp_pii_recall.py` lives on in `main/common/scripts/` as the shared model and encoding code |
| `stage2_thirds/` | Stage 2 knowledge filter on a dataset split into fame thirds (`dataset.json`) | Too few people survived the filter (44); replaced by the five fame bands (`main/common/data/recall_stage2/dataset_bands.json`) |
| `simple2_direction/` | Stage 3 with the simple2 direction ("own" runs) and the simple2-against-simple3 comparison, including the Stage 3 report `RECALL_STAGE3.md` | simple3 became the primary direction (user decision, 2026-12-15); a report never mixes directions |
| `qwen_first_wording/` | First Qwen3-8B runs (stock and abliterated): Llama's test wording, grid to b = 3, the extension to 5 and its merge (`merge_recall3_ext.py`, untracked `-grid5` merges), notes `RECALL_QWEN_NOTES.md` | Replaced by follow-up B: the test wording chosen per model on dev, the guess baseline, grid to 5 in one run (`main/recall/`) |
| `fields_logodds_curves/` | Usage curves on the log-odds measure (`exp_pii_curves.py` output) | The log-odds measure failed the gender check; replaced by the LLR contrast (`exp_pii_curves_llr.py`, `main/fields/`). `exp_pii_curves.py` itself stays in `main/fields/scripts/` because the LLR and attention scripts load its model and prompt code |
| `audit/` | `exp_pii_audit.py` (untracked): the audit of which PII fields the direction identifies | Plan replaced by the recall experiment before it ran (2026-12-14) |
