# Known issues

What is broken or missing, one line each with a link to the write-up.
Remove an entry when it is fixed. Budget: 100 lines.

## MOMA and other papers

- The npj analysis declared two objectives as maximized, so its Borg runs
  (direction) and its convergence figure (hypervolume) may be affected. Any
  other `MSBorgMOEA` or `MMBorgMOEA` run with a maximized objective too.
  Not checked (MOMA notes, `known_issues_momadps.md`, items 5 and 7).
- The MOMA runs of `v1.1.0` started every Borg rank from the same generator
  state (the source never seeds `libborgmm.so`). Measured with MM-Borg in the
  cloud workspace (OpenMPI 4.1.6, two islands): without a seed both islands
  start from the same population and the run seed changes nothing; with fix 5
  they differ and a seed reproduces them. To confirm on DelftBlue with
  `mpi_test.sh` and `SEEDING=1`
  ([docs](../docs/moma_options.md#fix-5-borg-seeding)).
- The default hypervolume normalization (scaler fitted on the reference set)
  leaves most MOMA island solutions outside the box; pass
  `normalization_bounds` (fix 8, [docs](../docs/moma_options.md)).
- The stored NU hypervolume file differs by 0.01 to 0.02 from a recomputation
  with the `v1.1.0` code; deap 1.4.1 to 1.4.3 is not the cause. NU stays as it
  is (user, 2026-12-16; [legacy.md](legacy.md)).

- `JUSTICE.reset()` without `initial_state` still reloads the stored FaIR
  state, so in the NU runs a worker's first evaluation differs slightly from
  its later ones. Kept on purpose: NU stays as it is. MOMA uses fix 9
  ([docs](../docs/moma_options.md#fix-9-the-model-after-a-reset-starts-from-the-state-of-a-new-model)).
- `JUSTICE` is a class-level singleton: building it again in a process that
  already has one returns the old model, with its climate members and without a
  reset. The MOMA tests and the pipeline drop it first (`reset_models`).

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
- g0 rerun (DelftBlue job 2027919, 2026-12-17): `fraction_above_threshold`
  (share of members above 2 °C, minimized) is 0.50 to 0.94 on the whole
  joint front (27,714 policies), 0.48 to 0.92 over the 212 equilibria (one
  below 0.5); the abstract says most equilibria keep median 2100 warming
  below 2 °C. Cause unknown. Checks: the December payoff table on the same
  metric; the same policies with g0's MOMA options and with the legacy
  defaults (every fix is opt-in); threshold, year, members and SSP against
  v1.1.0. Also open: 212 equilibria, all undominated, against 99 and 80 in
  the December table. Cause found 2026-12-18: the RBF radius bound of 1
  (see decisions.md); g0 stands as the radius-1 result, g0r reruns it with
  `rbf_radius_max` 5. The undominated count follows mostly from the
  isoelastic welfare (87 of 224 undominated with linear welfare).
- The consumption floor (0.2733 thousand USD, from RICE50x's
  `subsistance_level`, comment "half of 1.9USDpc/day in 2005 US$/yr") has no
  consistent derivation: JUSTICE consumption is in 2005 USD PPP, where the
  extreme-poverty line is 1.25 USD/day (about 228 USD/yr for half). Settled
  2026-12-18: g2/g3 set 0.22828 explicitly (decisions.md); the code default
  stays 0.2733.
- The `reference` stage took 93 minutes on g0 (184,139 archive solutions,
  front 27,714, reference set 110,921): speed it up before the other games.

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
