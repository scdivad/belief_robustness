# seplib: the shared library

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

| module | what it is |
|---|---|
| `trust.py` | `LayerVectors`: the learned direction, one vector per layer added on the marked tokens of the prompt pass |
| `aside.py` | `AsideModel(kind, path)`: the wrapper every script loads the model through (`kind="vanilla_sft"` with a path = a stock chat model; the ASIDE kinds rotate the data tokens' embeddings, extras/aside only) |
| `mech.py` | `SepModel` (the base of `AsideModel`) and the global `STATE` its hooks read: per-head attention scaling on chosen key positions (CrAM's reweighting, the attention-gain reference), attention capture, residual additions |
| `chatfmt.py` | the prompt formats (`PROMPT_FMT=inline`, `ipython`, `aside`): where the instruction and the untrusted document go in the chat, and rendering with raw `ipython` tool results |
| `stance.py` | `StanceKit`: encodes stance prompts with a mask over the document tokens, forces the "Response: (" prefix and reads the (A)/(B) log-odds |
| `qa.py` | CrAM's answer metrics (exact match, F1, containment) and their fake-passage leak filter |
| `gain.py` | the attention-gain mark, a reference that only lowers attention (`law/scripts/eval_direction.py`) |
| `paths.py` | the folders of the parts; every script imports it as `P` |
