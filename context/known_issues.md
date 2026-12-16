# Known issues

What is broken or missing, one line each with a link to the write-up.
Remove an entry when it is fixed. Budget: 100 lines.

## MOMA and other papers

- The npj analysis declared two objectives as maximized, so its Borg runs
  (direction) and its convergence figure (hypervolume) may be affected. Any
  other `MSBorgMOEA` or `MMBorgMOEA` run with a maximized objective too.
  Not checked (MOMA notes, `known_issues_momadps.md`, items 5 and 7).
- The MOMA runs of `v1.1.0` probably started every Borg rank from the same
  generator state (the source never seeds `libborgmm.so`); not tested, the
  seeding check on the cluster shows it
  ([docs](../docs/moma_options.md#what-the-borg-c-source-says-mm-borg-distribution-read-2026-12-16)).
- The default hypervolume normalization (scaler fitted on the reference set)
  leaves most MOMA island solutions outside the box; pass
  `normalization_bounds` (fix 8, [docs](../docs/moma_options.md)).
- The stored NU hypervolume file differs by 0.01 to 0.02 from a recomputation
  with the `v1.1.0` code; deap 1.4.1 to 1.4.3 is not the cause. NU stays as it
  is (user, 2026-12-16; [legacy.md](legacy.md)).

- After `JUSTICE.reset()` (or `reset_model()`) the model does not start from
  the state of a freshly built one: the global temperature differs from 2017,
  and the MOMA welfare of a random policy by about 5e-7 relative (two climate
  members, 2026-12-16). So the first evaluation on a new model (every worker's
  first, and every `run_momadps_policy`) differs slightly from the later ones.
  Not investigated; the FaIR state after `CoupledFAIR.reset` is the suspect.
  NU is checked bit for bit as it is, so a fix needs care (B7,
  [docs](../docs/moma_options.md#the-members-of-the-payoff-table)).

## Code quality

- 196 ruff findings and 33 basedpyright errors in the core model, listed in
  `pyproject.toml` and `.basedpyright/baseline.json` ([roadmap.md](roadmap.md)).
- The utilities, the visualizer, the solvers, RL and the scripts are not yet
  linted or type-checked (core model first).
- The NU and old MOMA run scripts are edited by hand between runs
  (`run_optimization.py`, `analysis/hpc_run.py`); the rerun uses
  `analysis/moma_pipeline` instead.
- Data files are in git (`data/input`, 77 MB; some test arrays through LFS);
  there is no hook against new ones yet.
- `data/input/decile_shares_ssp2_ed57.csv` is RICE50x data (code GPL-3; the
  terms of its data release are not checked): whether it may be published in
  the JUSTICE repository is open (B5).

## Environment

- `tests/test_justice.py` and the re-evaluation case of the NU regression test
  each peak at about 6 GB; with 7 GB, run the suite one test file per process.
- Cowork's Linux VM on the Mac has no git-lfs, so git there fails in the LFS
  hooks; run it with `-c core.hooksPath=/dev/null`, and commit where the
  pre-commit hooks run.
- The gitleaks hook cannot build in the Claude cloud workspace (its Go
  download is blocked); run the other hooks there with `SKIP=gitleaks`. CI
  runs it.
- No NU digests recorded on the Mac (arm64), so the NU test uses the
  tolerance there; the Linux aarch64 VM has digests for the EMODPS cases only.
