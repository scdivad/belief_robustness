# Relay handoff: run notes (AMD cluster, 2026-11-22)

- Hardware: AMD MI210 (`devel` partition, 30 min per job), ROCm torch 2.13.0+rocm7.1, transformers 5.5.4 (`pip_freeze.txt`).
- The runner `run_relay_handoff.sh` was not run as one job. Its steps were run stage by stage with the same commands, env and
  output names (`jobs/`: the Slurm scripts, the chains that submitted them and every job's output). So there is no `relay_handoff.out`.
- Step 4: each of the four runs took two 30-min jobs (about 50 min). The first was cut off at the time limit and the second resumed
  from the finished condition files (`--skip_done`). **Correction to the commit message of 12e44ef:** the cut-off jobs' `.out` files hold
  no per-condition lines, so the cram logs in `logs/` show only the resumed part (`skip ... (done)` for the conditions the first job
  finished). Every condition's numbers are in its JSON file's `summary`, which is complete for all 40.
- Departures from the handoff's checks, nothing changed for them: step 1 tables have 8 rows (the default `SCALES`); the tool-result
  pruned core is 78 heads (local minimum of the prune); step 3 `direction on (strength 1)` leaves 11% (released) and 17% (new)
  on the held-out prompts, not near 0%.
