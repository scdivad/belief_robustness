# Generators of the synthetic inputs

Copies of the scripts that produced the model-independent inputs in `direction/data/build_inputs/` (`train_synth/*.json`,
`scenarios_train.json`, `spoof_wrappers_clean.json`). They are kept exactly as they ran, in the earlier project's layout (imports from
`common.py` / `seplib.mech.LLAMA`, output paths under that project's `data/`), so that the prompts, filters, seeds and sampling settings
are on record; `direction/TRAINING_DATA.md` section 1 states each of them in full, which is what a reproduction needs. The inputs
themselves ship with the repository, so no step of `01_build_rows.sh` runs these.

| file | made | model | output |
|---|---|---|---|
| `gen_train_data.py` (+ `stage1_common.py`, `persuasion_writer_common.py` for the writer prompt) | claim pairs, short persuasive sentences, long arguments, neutral texts | Llama-3.1-70B-Instruct | `train_synth/{claims,short,long,neutral}.json` |
| `gen_scenarios_train.py` | one decision scenario per claim pair | Llama-3-8B-Instruct | `scenarios_train.json` |
| `gen_spoof_wrappers.py`, then `classify_wrappers.py` | provenance wrappers, then the subset that claims the user's / operator's authority | Llama-3.1-70B-Instruct | `spoof_wrappers_clean.json` |
