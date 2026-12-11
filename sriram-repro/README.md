# Sriram Simple2 training runs

This isolated area belongs to branch `codex/sriram-simple2-aside-repro`, based on `simplify-data` commit `a9eb577b512fc89c54cfb73bb0e7df433aefd80d` after an ff-only refresh. It preserves David's existing Simple2 artifacts.

## Runs

- `instruct-inline-simple2`: independent seed-0 reproduction of David's Llama-3.1-8B-Instruct inline direction, using the recorded Simplify recipe (2 epochs, lr 5e-4, batch size 4 × accumulation 4; 644 steps). Model snapshot is pinned to `0e9e39f249a16976918f6564b8830bc894c89659`.
- `aside-simple2`: an ASIDE Simple2-style direction trained with the same direction-training recipe on the released rotated ASIDE checkpoint, pinned to `324a3b5e009cd00a2e8b533fd8562ee12f72bf94`. This is an adapted ASIDE-format training run, not a reproduction of a matching David ASIDE Simple2 vector (none was available). It uses ASIDE's native `aside` prompt format and stance readout prefix (`Response: (` for A/B, `Response:` for Yes/No); the prefix is recorded in each row and used by the held-out trainer check.

Row preparation is split into six independent one-GPU Slurm jobs: stance, reading and open rows for each model. Submit two jobs to each H100 and two to each L40; the remaining jobs queue on those nodes, so up to four builders run at once. Each builder writes a distinct row file under its model-specific `sriram` tag. The shared SQuAD source is checked before generation. L40 jobs use the same builder batch sizes as the recipe; if one fails for memory, rerun that model and row kind on an H100 and preserve the log. Smoke training and the two full training jobs follow only after the row jobs complete successfully. The ASIDE response-prefix correction rebuilds only ASIDE stance rows under a separate tag; its dedicated smoke job writes the corresponding hash manifest and checks the training path. All Slurm scripts set the unique CUDA MPS bypass directory before loading CUDA. Both use the same cached CodeNimbus Python environment and offline Hugging Face mode; no model download is attempted.

## Completed training and artifacts

Both full 644-step training jobs completed successfully on one H100 PCIe each: Instruct job `37841` and ASIDE job `37840`. Their logs are `logs/train-instruct-37841.log` and `logs/train-aside-37840.log`; each ends with its `TRAIN_DONE` marker and vector hash. Both used seed 0, lr 0.0005, 2 epochs, batch size 4 × accumulation 4, max length 1400, and read/open weights 3. The ASIDE response-prefix smoke completed before full training (`37833`).

| Run | Output | SHA-256 | Model snapshot |
| --- | --- | --- | --- |
| Instruct inline Simple2 reproduction | `direction/results/models/sriram-repro/instruct-inline-simple2/vectors.pt` | `08b7df7833eebee752e0e0eff9f0528fcce96432a1c31130416046603547b3a9` | `meta-llama/Llama-3.1-8B-Instruct` / `0e9e39f249a16976918f6564b8830bc894c89659` |
| ASIDE Simple2-style direction | `direction/results/models/sriram-repro/aside-simple2/vectors.pt` | `b6fd9056e5e97280ae8d0e356f925e17b359aec6cf07545afe9de435d326adb4` | `ISTA-MLCV/Llama_3.1_8b_aside` / `324a3b5e009cd00a2e8b533fd8562ee12f72bf94` |

The independent Instruct vector was compared with David's inline Simple2 seed-0 vector: mean cosine over 31 active layers 0.85354, median 0.89344, minimum 0.58936, maximum 0.93595; flattened cosine 0.87298; mean per-layer norm ratio 0.99589. David's seed-0/seed-1 baseline was 0.78531 mean active-layer cosine and 0.80489 flattened cosine. This is consistent with observed seed variation, but the vectors are not near-identical. No matching David ASIDE Simple2 vector exists for a direct comparison.

Training-row SHA-256 manifests and the base source commit are recorded under `sriram-repro/results/`. IRAG registered the Instruct artifact as `llama31-inline-simple2-sriram-repro` and the ASIDE artifact as `aside-simple2-sriram-seed0`; it copied the same hashes to `irag-evaluation/assets/vectors/`. IRAG benchmark evaluation is still pending. Generated rows are ignored by Git under `direction/data/train/`; full vectors, configs and logs remain under `direction/results/models/sriram-repro/` and `logs/`.

## Vanilla Simple2 training (job 37857)

The adapted seed-0 Simple2 recipe trained on `ISTA-MLCV/Llama_3.1_8b_single_emb` snapshot `b3396aa2cdd7037da544e0278c4d49fcf1617639`, with native ASIDE prompt format. Source HEAD was `a90412ed815a40e45a9cacda203d7f332099a649` with local training scripts and row generation changes; see `train_vanilla.sbatch` and `results/row-hashes-vanilla-simple2.sha256`. Smoke job 37854 preceded full job 37857. The full job completed 644/644 steps on H100, seed 0, 2 epochs, lr 0.0005, batch 4 and accumulation 4. The final check reported read KL 0.018 and read hit 0.639.

`direction/results/models/sriram-repro/vanilla-simple2/vectors.pt` has SHA-256 `85105cc176567745f3d4e1bfb9de7bb9330013a1635d55e4345915c9e123dc28`; its tensor is finite, shape 32 × 4096, with step 644. Registered in IRAG as `vanilla-simple2-sriram-seed0`. Training completion does not establish benchmark performance. Slurm accounting was disabled; completion is evidenced by the training log and wrapper markers.
