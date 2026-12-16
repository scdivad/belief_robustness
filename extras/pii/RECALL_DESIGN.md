# Recall experiment: engineering record

Companion to `RECALL.md` (method and results). Written 2026-12-16. Paths are relative to `extras/pii/` unless they start with `direction/` or `cluster/`.
Branch `recall-qwen-handoff` (pushed 2026-12-15; two commits on `simplify-data`).

## 1. Pipeline

| Stage | Script | Input | Output |
|---|---|---|---|
| Stage 1 data: 20 public figures, aliases, 18 invented names (Wikidata-checked) | `archive/stage1_public_figures/scripts/prep_recall_stage1.py` | Wikidata API | `main/common/data/recall_stage1.json` |
| Stage 1 runs (profession, country, birth year; readability; all methods; b = 0.25 to 3) | `main/common/scripts/exp_pii_recall.py` | model, direction | `archive/stage1_public_figures/results/raw/exp_pii_recall_stage1_<run>.json` |
| Stage 1 fact-type screen (filter wording A, test wording B, direct question) | `archive/stage1_public_figures/scripts/exp_pii_recall_screen.py` | same | `archive/stage1_public_figures/results/raw/exp_pii_recall_screen_<run>.json` |
| Stage 1 full-name choice (logits) | `archive/stage1_public_figures/scripts/exp_pii_recall_mc.py` | same | `archive/stage1_public_figures/results/raw/exp_pii_recall_mc_<run>.json` |
| Stage 1 tables | `archive/stage1_public_figures/scripts/exp_pii_recall_eval.py`, `archive/stage1_public_figures/scripts/exp_pii_recall_screen_eval.py` | the above | tables, `archive/stage1_public_figures/figures/recall_stage1_window_<run>.png` |
| Stage 2 data: Wikidata fame bands, sampled in rounds to a survivor target | `main/fame/scripts/prep_recall_stage2_bands.py` (with `main/fame/scripts/recall2_wikidata.py`) | QLever Wikidata endpoint | `main/common/data/recall_stage2/dataset_bands.json`, raw TSVs in `main/common/data/recall_stage2/wikidata_raw/` |
| Stage 2 knowledge filter (direct, A, B; invented names) | `main/fame/scripts/exp_pii_recall2_filter.py` | dataset, model, direction | `main/fame/results/raw/exp_pii_recall2_filter_<model>-bands-r<round>.json` |
| Stage 2 report (fame gradient) | `main/fame/scripts/exp_pii_recall2_bands_eval.py <filter runs>` | filter outputs | tables, `main/fame/figures/recall2_fame_gradient*.png` |
| Stage 3 sweep (kept facts; readability; invented; all methods; 20 strengths) | `main/recall/scripts/exp_pii_recall3.py` | filter outputs (`MODEL`), direction | `main/recall/results/raw/exp_pii_recall3_<run>.json` |
| Stage 3 analysis (plan fixed before the run) | `main/recall/scripts/exp_pii_recall3_eval.py <runs>` (`FIGTAG` names cross-run outputs) | sweep outputs | `main/recall/results/exp_pii_recall_summary*.csv`, `main/recall/figures/recall3_*` |
| Scoring (shared) | `main/common/scripts/recall_scoring.py` (self-test: `python3 -I main/common/scripts/recall_scoring.py`) | | |
| Directions on the abliterated model | `direction/scripts/build_stance_rows.py`, `build_reading_rows.py`, `build_open_rows.py` (simple2); `build_simple3_prompts.py`, `build_simple3_targets.py` (simple3); `train_direction.py` via `02_train.sh` | | `direction/results/models/direction_llama31abl-inline-simple{2,3}/` |
| Second model (handoff) | `cluster/run_recall_qwen_cell.sh`, `RUN_RECALL_QWEN.md` | | Qwen3-8B, stock and abliterated |

Shared plumbing: every experiment script runs the head of `main/fields/scripts/exp_pii_usage.py` (model load through `seplib.aside.AsideModel`, `seplib.trust.LayerVectors`
for the direction, `encode`/`pad`/`generate`), and `main/common/scripts/exp_pii_recall.py`'s head (records, `encode_span` with exact-span checks, `tf_logp` with position ids from
the attention mask). The direction is set per row with `dvec.set(betas, mask)`; strength 0 rows are unmarked.

## 2. Runs of record

| Run label | Model | Direction | Used in |
|---|---|---|---|
| `llama31-abliterated-simple3` | abliterated Llama-3.1-8B (`~/models/llama31-8b-abliterated-stocktok`: mlabonne weights, revision 368c8ed, stock tokenizer files) | `direction_llama31abl-inline-simple3` (simple3 retrained on the model) | main condition |
| `llama31-abliterated-own` | same | `direction_llama31abl-inline-simple2` (simple2 retrained) | comparison |
| `llama31-stock-simple3` | meta-llama/Llama-3.1-8B-Instruct | `direction_llama31-inline-simple3` | comparison |
| `llama31-stock-own` | same | `direction_llama31-inline-simple2` | comparison |
| filter `llama31-abliterated-bands-r0`, `llama31-stock-bands-r0` | | (unmarked only) | kept facts, fame gradient |

Paired comparison of two runs (simple3 minus simple2, same test people): computed by the snippet logged in the session of 2026-12-15 (bootstrap over people of
the window difference); results in `archive/simple2_direction/RECALL_STAGE3.md` finding 2.

## 3. Designs tried, and what ended each

| Design | Tried in | What ended it | Replaced by |
|---|---|---|---|
| A full-audit plan (scores per document, question and field; deletion and swap labels; 500 new documents) | 2026-12-14, smoke only | the user changed the question to recall about a named person | this experiment (`archive/audit/scripts/exp_pii_audit.py` left uncommitted) |
| Stock model as the only model | Stage 1 | it refuses to recall facts about a person in a record (country 26%, birth year 5% unmarked) though it knows them | abliterated model as main, stock beside it |
| Direction trained on the stock model, used on the abliterated model | Stage 1 (`llama31-abliterated-recipe`) | narrower window (readability falls from 2.25); a primary result should not depend on transfer | directions retrained on the abliterated model |
| Span-trained direction (sentence-level marks, target "as if absent") | Stage 1 (`*-span`) | narrows the window on both models: it removes the name too | dropped |
| Knowledge filter on the same wording as the test | planned | makes unmarked recall 100% by construction | separate filter (A) and test (B) wordings |
| Birth year, field, notable work as fact types | screen | refused (year), test wording read as a question about the record (field), under 80% (work) | five types: profession, country, known for, sport, office |
| Fame tiers as thirds of sitelinks among people with at least 5 | Stage 2, first build (`archive/stage2_thirds/data/recall_stage2/dataset.json`) | 44 survivors: the model links a record to a person only at high fame; the top third starts at 10 sitelinks | five bands up to 100+, upper bands sampled to 50 survivors (reached in one round) |
| English labels only from Wikidata | Stage 2, first query | drops people whose name moved to the language-neutral "mul" label (e.g. Roger Federer) | English, else "mul" |
| Country kept whenever answered | Stage 2 | direct-question accuracy for country was 57 to 72% in every band, as for a guess from the name's origin | a country kept only if profession or known for is also answered directly |
| Alias matching: word start / whole word only | Stages 1 and 2 | "sing" missed "singer"; "us" matched "usually"; "philosopher" missed "philosophy"; "professor" matched "...'s profession"; "Franck" read as France | whole words with optional plural, a stem match for single words of 6+ letters except in abstentions, the person's own name removed first; Wikidata aliases under 3 characters (except us, uk) and generic words dropped |
| Greeting counted only with the surname; readability scored against the name in the record | Stage 1 | first-name greetings are correct use; a pseudonym was credited for reading the substitute | first name or surname; always the real name |
| Share removed anchored on deleting the used field | earlier PII work | an audit does not know the used field | not used here except for the half-removal strength |
| "Known for" pooled with the other facts | planned for Stage 3 | it needs the most strength and would set the working strength where readability fails | b\* on four types; "known for" reported separately |
| Simple2 as the primary direction | Stage 3 | simple3 (matched pairs) widens the window on the abliterated model (+0.8 to the full name) and fixes a position shortcut found in the benchmark | simple3 primary |
| Half-removal strength from the teacher-forced probability of the reply | Stage 3 | unreliable for long free-text replies ("known for" under simple3) | fame analysis on the four short-answer types; windows from generated replies |

Options not taken: an instruction-tuned judge for scoring free-text facts (alias matching with hand checks instead); new record templates and paraphrases (open,
Stage 5); a baseline direction from the mean difference between known and invented names (open, optional).

## 4. Reproduce

```bash
# environment (local box): HF_HOME=/share/huggingface/transformers HF_HUB_OFFLINE=1 BASE_KIND=vanilla_sft; abliterated model dir ~/models/llama31-8b-abliterated-stocktok
cd extras/pii
# Stage 2 data (QLever; waits out the per-client query budget)
python3 -I main/fame/scripts/prep_recall_stage2_bands.py
# filter, then the sweep and analysis, for one model and direction (example: the main condition)
V=../../direction/results/models/direction_llama31abl-inline-simple3/vectors.pt
BASE_PATH=~/models/llama31-8b-abliterated-stocktok VEC=$V DIRNAME=llama31-abliterated-bands-r0 DATASET=dataset_bands.json INVENTED=1 python3 main/fame/scripts/exp_pii_recall2_filter.py
BASE_PATH=~/models/llama31-8b-abliterated-stocktok VEC=$V MODEL=llama31-abliterated DIRNAME=llama31-abliterated-simple3 python3 main/recall/scripts/exp_pii_recall3.py
FIGTAG=_abl_simple2_vs_simple3 python3 -I main/recall/scripts/exp_pii_recall3_eval.py llama31-abliterated-own llama31-abliterated-simple3
# simple3 on the abliterated model: TAG=_simple3_l31abl_inline STANCE_SRC=stance_rows_l31abl_inline.jsonl build_simple3_prompts.py, then build_simple3_targets.py
# (ONLY=open|reading|stance can split it over GPUs), then 02_train.sh with RUN_NAME=llama31abl-inline-simple3 (about 30 + 85 min on A100s)
```

Every script refuses to overwrite an existing result file. The two large Wikidata TSVs (eligible people) and the attention `.npz` files are not committed;
the query that rebuilds the TSVs is in `main/fame/scripts/recall2_wikidata.py` / `archive/stage2_thirds/scripts/prep_recall_stage2.py`.
