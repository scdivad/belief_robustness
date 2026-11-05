# extras/aside: the comparison on ASIDE's released checkpoints

> **Potentially outdated (marked 2026-11-05).** This file describes the release of 2026-10-27 to 2026-11-02. A review of the
> training-data generation found artifacts in it, and the recipe is being simplified on the `simplify-data` branch; numbers and
> method statements here may not survive that change. See `docs/STATUS_2026-11-05.md` for what is known and what is planned.

Optional. ASIDE (Zverev et al., ICLR 2026) separates instructions from data by rotating the data tokens' embeddings. Its two
released Llama-3.1-8B checkpoints (`ISTA-MLCV/Llama_3.1_8b_aside`, rotated; `ISTA-MLCV/Llama_3.1_8b_single_emb`, the vanilla twin
fine-tuned on the same data without the rotation) are evaluated in the layout they were fine-tuned on: the instruction in the system
role under the Alpaca template, all passages in one `Input:` block in the user role. Same treatment as the stock cells: CrAM's heads
selected per checkpoint in this layout, the direction trained per checkpoint, 64 new tokens. The write-up is
`results/aside_checkpoints.md`.

The model wrapper (`seplib/aside.py`) applies the rotation; the chat layout is `PROMPT_FMT=aside` (`seplib/chatfmt.py`) and the
benchmark layout `label_onebox`. To run a cell: `MODEL=aside|semb source extras/aside/env.sh`, then the core steps
(`direction/scripts/01_build_rows.sh`, `02_train.sh`, `cram/scripts/03_find_heads.sh`, `04_eval_cram.sh`); `cluster/aside_train.sbatch`
does this on a Slurm cluster. Head lists in `data/heads/`, the two directions in `results/models/`, the benchmark outputs in
`results/raw/` (not in the repository). Tables: `ASIDE=1 HEADS_HOLDOUT=1 RAW_DIR=extras/aside/results/raw python cram/scripts/paper_tables.py`.
