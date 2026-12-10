# seplib: the shared library

> **Note (2026-12-10).** `stance.py` reads the answer token directly for stock chat formats, and after ASIDE's `Response:` format prefix for ASIDE cells; it tokenises with one begin-of-text token;
> `qa.py` also holds the label pool of the multi-passage training rows (`METHOD.md`).

| module | what it is |
|---|---|
| `trust.py` | `LayerVectors`: the learned direction, one vector per layer added on the marked tokens of the prompt pass |
| `aside.py` | `AsideModel(kind, path)`: the wrapper every script loads the model through (`kind="vanilla_sft"` with a path = a stock chat model; the ASIDE kinds rotate the data tokens' embeddings, extras/aside only) |
| `mech.py` | `SepModel` (the base of `AsideModel`) and the global `STATE` its hooks read: per-head attention scaling on chosen key positions (CrAM's reweighting, the attention-gain reference), attention capture, residual additions |
| `chatfmt.py` | the prompt formats (`PROMPT_FMT=inline`, `ipython`, `aside`): where the instruction and the untrusted document go in the chat, and rendering with raw `ipython` tool results |
| `stance.py` | `StanceKit`: encodes stance prompts with a mask over the document tokens, reads the (A)/(B) or Yes/No log-odds at the answer token, after any model-format prefix |
| `qa.py` | CrAM's answer metrics (exact match, F1, containment) and their fake-passage leak filter |
| `gain.py` | the attention-gain mark, a reference that only lowers attention (`law/scripts/eval_direction.py`) |
| `paths.py` | the folders of the parts; every script imports it as `P` |
