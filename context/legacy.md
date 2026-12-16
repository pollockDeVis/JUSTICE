# Legacy

The legacy code v2 builds on: where it is, how its output is compared, every
deliberate difference from it, and legacy statements found wrong. Each entry
is dated and links to its docs page.

## Where the legacy is

- **JUSTICE v1.1.0**: tag `v1.1.0`, commit `553ef65` (2026-11-18), the code of
  the NU paper; its Zenodo zip is in the NU replication folder. Leave both
  untouched.
- **The MOMA paper results** come from `nu-region-mapping-fix` as it was on
  2026-12-11 (`7b7ba25`), before the fixes; the run archives
  (`MOMADPS_200000_66.tar.gz`, `MOMADPS_200000_555.tar.gz`) are not in this
  repository.
- **`fixes-v1.2`**: `v1.1.0` plus `nu-region-mapping-fix` plus the MOMA fixes,
  all opt-in; merged into `justice-v2` on 2026-12-16 (`669cbab`).

## How a stage is compared

- **NU**: `tests/regression` runs the four SSP2 minimum-regret policies
  through `model_wrapper_emodps` (50 members) and one re-evaluation (1001
  members), and compares SHA-256 digests recorded with `v1.1.0` in the same
  environment; elsewhere, objectives to rtol 1e-9 and diagnostics to atol
  1e-6 ([README](../tests/regression/README.md)). It stayed bit-exact
  through every commit of 2026-12-16, including the ruff format of the core
  model.
- **MOMA**: no golden outputs (the rerun changes them). The fixes that are not
  meant to change results are checked bit for bit against the code before
  them (fix 7: objectives at four sites).

## Deliberate differences

All in [docs/moma_options.md](../docs/moma_options.md); dated 2026-12-16.

- Opt-in through `MomaOptions` (default `v1.1.0`): start-year clip and growth
  cap (fix 1), RBF levers used as named (fix 2), isoelastic regional utility
  (fix 4), Borg seed plus MPI rank (fix 5), reset to the state of a new model
  (fix 9). Fix 3 changes only
  `analysis/momadps_config.json`.
- Not opt-in, unchanged for minimize-only problems such as NU: Borg gets
  maximized objectives negated (`ae639dd`); the hypervolume flips maximized
  objectives (fix 8; byte-identical on the NU archive at all 11 checkpoints).
- Not opt-in, same results: the MOMA sites skip the unused welfare
  computation (fix 7); `Configuration.seed(0)` seeds with 0 instead of the
  clock; the hypervolume runs with `pool=None`.
- `7b7ba25` (growth cap, 2026-11-19) changed the NU outputs (welfare
  objective +1.1e-6 relative); it is now the opt-in growth mode `capped`.

## Legacy statements found wrong

- 2026-12-16: `JUSTICE.reset()` says it resets the model to its initial state;
  it reloads a stored FaIR state that differs from the one a new model
  computes, so the first evaluation of a new model differs from the later ones
  (fix 9).

- 2026-12-16: fix 5 said the `v1.1.0` parallel Borg runs were "not
  reproducible" because Borg seeded itself; the C source never seeds
  `libborgmm.so`, so every rank probably started from the generator's
  default seed (read, not tested;
  [docs](../docs/moma_options.md#what-the-borg-c-source-says-mm-borg-distribution-read-2026-12-16)).

- 2026-12-15: the comment in `transform_data` (`hypervolume.py`) that DEAP
  handles maximized objectives; it assumes minimization (fix 8).
- 2026-12-11: the NU Methods describe the start-year rule as a clamp with a 0%
  minimum and no rescaling; the code rescales into [1%, 4%]. To check against
  the NU text (MOMA notes, `known_issues_momadps.md`, item 4).
- 2026-12-16: the stored NU hypervolume file differs by 0.01 to 0.02 from a
  recomputation with the `v1.1.0` code; deap 1.4.1 to 1.4.3 give the same
  recomputation. NU stays as it is (user).
- 2026-12-16: `v1.1.0` reproduces the archived NU objectives to about 6e-11
  relative, closest without AVX-512; not bit for bit.
