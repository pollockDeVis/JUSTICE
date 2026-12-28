# Decisions

What was decided, newest first under each topic: the date, what, why, and
"(user)" when the user decided. Link to the docs page that holds the detail.
When a decision is replaced, replace its entry with one line naming what
replaced it; git keeps the old text. Budget: 400 lines.

## Scope and branches

- 2026-12-16: the MOMA paper comes first: experiments, HPC runs and
  submission (planned January 2027) before the heavy v2 restructuring (user).
- 2026-12-16: Fable reviews JUSTICE, the MOMA paper and RICE50x, and writes
  every task in detail with recommendations, MOMA first, then v2. It reads
  the local clone and writes only to the git-ignored `dev-notes/fable/`
  (user). The prompt is in `dev-notes/fable/PROMPT.md`.
- 2026-12-16: v2 is built for efficiency, modularity and ease of use (user);
  scope in [product.md](product.md).
- 2026-12-16: in v2, restructure and redesign the modules MOMA needs first;
  the rest of the legacy code later (user).
- 2026-12-16: the MOMARL code (`rl/`, torch) is not needed for MOMA; its
  dependencies are the optional extra `rl` (user, `37dee30`).
- 2026-12-16: the docs stay a scaffold until the restructuring and the fixes
  are done; `docs/moma_options.md` is the exception (user).
- 2026-12-16: no golden outputs for MOMA: the rerun changes the MOMA results
  anyway (user).
- 2026-12-16: only the NU fix goes to `main`, for an NU release from `main`;
  everything else goes into `justice-v2` (user). `main` (`v1.1.0`) already
  holds the NU region aggregation fix (`d393b18`), and merging
  `nu-region-mapping-fix` would bring `7b7ba25`, which changes the NU
  outputs; how to tag is still open ([roadmap.md](roadmap.md)).
- 2026-12-16: NU is fine and stays as it is (user).
- 2026-12-16: `fixes-v1.2` holds `main` (`v1.1.0`) and
  `nu-region-mapping-fix` only; the other branches stay as they are (user).
- 2026-12-16: all MOMA fixes go in before the MOMA rerun, so the
  optimization runs once. Every behavior change is opt-in for the MOMA code
  paths with the `v1.1.0` behavior as the default, so the NU paths do not
  change. Tag `v1.1.0` (`553ef65`) and the NU Zenodo zip stay untouched
  (user, handoff note of 2026-12-16).

## MOMA rerun

Detail and numbers: [docs/moma_options.md](../docs/moma_options.md).

- 2026-12-16: the rerun runs as `python -m analysis.moma_pipeline <stage>`
  with one run folder per game, as the build brief specifies (B2). Stages that
  share a folder have their own marker, `DONE.<stage>`; a run folder is bound
  to its game file (SHA-256 in the manifest); Borg snapshots every 1,000
  evaluations by default; the evaluation log for the seeding check is written
  in Python, because `libborgmm.so` has no `output_evaluations`
  ([docs](../docs/moma_options.md#the-rerun-pipeline)).
- 2026-12-16: one driver job per game and one array for the single-agent
  runs, as the plan recommends (`01_moma_plan.md`, 6.5); the last array task
  to finish runs the verdict. The scripts default to `--mem-per-cpu=3900M`, a
  variable to set after the smoke job (B4,
  [docs](../docs/moma_options.md#on-the-cluster)).
- 2026-12-16: on DelftBlue everything uses the 2026 module stack (`2026`,
  `cpu`, `openmpi`): the environment, the Borg libraries and every job, since
  MPI libraries of different stacks are not compatible (user).
- 2026-12-16: the cluster is driven from a folder outside git,
  `~/Desktop/pollockdevis_git/moma_hpc` (`hpc.sh`): committed code goes to one
  copy per commit on scratch, jobs get their copy through `MOMA_REPO`, and
  results come back by rsync into that folder, not into the repository
  (user). `mpi_test.sh` runs before the first long job, so that a bug shows
  after one short queue wait.
- 2026-12-16: the jobs run Python, packages and code from the node's local
  disk, unpacked once per job from one `runtime.tar` per code copy: on
  DelftBlue every Python process that read the environment from `/scratch`
  waited minutes on BeeGFS (measured: 4.5 to 5.5 minutes per stage; the
  node caches almost nothing of it). Run folders stay on scratch
  ([docs](../docs/moma_options.md#on-the-cluster)).
- 2026-12-16: the `payoff` stage sorts the payoff table by profile, so the
  equilibria in `pareto_nash.csv` are numbered the same for the same inputs;
  without a uniform profile among the undominated equilibria, focal profile 0
  is the one nearest the median fraction (lowest row on ties), as the build
  brief asks (B3, [docs](../docs/moma_options.md#focal-profiles-and-indicators)).
- 2026-12-16: region-specific MOMA options are written by macro-region name;
  a missing or unknown name is an error, and the model's order is the key
  order of `R5_regions.json`. The first is `regional_time_preference` (B1 of
  the build brief); `null` keeps the v1.1.0 computation
  ([docs](../docs/moma_options.md#experiment-options)).
- 2026-12-16: experiments are chosen by the argument, not by the outcome:
  the expected results are written down before the runs, and every variant
  run is reported, for example in the SI (user agreed).
- 2026-12-16: candidate experiments: different discounting for developed and
  for developing or vulnerable regions, and inequality within regions over
  consumption deciles as in RICE50x; Fable assesses both (user).
- 2026-12-16: the RICE50x decile shares
  (`data/input/decile_shares_ssp2_ed57.csv`) are published in the JUSTICE
  repository; the docs name the source, and work that uses them cites
  RICE50x (user).
- 2026-12-18: the rerun widens the RBF radius bound to 5 (new opt-in option
  `rbf_radius_max`, default 1.0 as in v1.1.0; games g0r, g1s, g1d). With
  three scaled inputs and weights normalized to sum 1, radii of at most 1
  cannot express high abatement: a policy asking for full abatement reaches
  fraction above 2 °C 0.48 at radius 1, 0.38 at 2, 0.30 (the physical best)
  at 5 and 10, against g0's front edge of 0.50. Wider radii, not a constant
  term (user); Palok's earlier work used temperature as the only input.
- 2026-12-18: g1s and g1d use the population-weighted mean of the country
  rates per macro region, scaled to a 1.5% mean; no median variant (user).
  Two seeds (66 and 555) for every main-text game (user).
- 2026-12-18: all new games (g0r, g1s, g1d, g2, g3) run on one setup:
  `rbf_radius_max` 5, consumption input bounds 0 to 70 (data-driven: the
  1001-member maximum is 65.2), `borg_preseed` "full_abatement" for joint
  seed 555 only (seed 66 starts fully random; the gap measures the search
  limitation, reported in the paper) and always for single-agent runs
  (user, after Fable's review). Acceptance check: the preseeded run reaches
  at most 0.32 above 2 °C (physical best 0.30).
- 2026-12-18: g2 = g0r plus inequality aversion 2 for R5ASIA, R5LAM, R5MAF
  and 0 for R5OECD, R5REF, damage elasticity 0.55 (Gilli et al. 2024, SSP2),
  gains proportional (1.0; Gilli's benefit IQR contains 1; aversion-2
  regions gain a little after 2150, and 1.23 leaves the equilibria of both
  income-group runs unchanged, checked 2026-12-28), floor 0.22828 thousand 2005 USD PPP per year
  (half of the 1.25 USD/day line JUSTICE already uses,
  `config/default_parameters.py`; Ferreira et al. 2016), no rebalancing,
  discounting 1.5%. g3 = g2 plus pure time preference 0 for R5ASIA, R5LAM,
  R5MAF and 1.5% for R5OECD, R5REF (user).
- 2026-12-18: joint budget 300,000 evaluations per island for the new games
  (g0's hypervolume still rose 2.2% and 2.4% over its last 20% at 200,000,
  item 36 of the handoff); a bound chosen to keep the computation
  manageable, stated as such in the paper (user). Driver launched with
  `--time=36:00:00` and `JOINT_HOURS=10`.
- 2026-12-20: DelftBlue scratch is a work area, not a store (it is purged and
  not backed up). The optimization data of every game is kept on the project
  drive `smb://tudelft.net/staff-umbrella/justicedrive/`, which the DelftBlue
  login nodes see as `/tudelft.net/staff-umbrella/justicedrive`, under
  `moma_runs/<game>/`, `moma_slurm_logs/` and `moma_bundles/`. It is copied by
  `moma_hpc/hpc.sh drive-sync` (outside git, like `hpc.sh`) and checked by a
  second, dry-run pass. The Mac folders of the dissertation, the MOMA paper,
  normative uncertainty and `moma_hpc` go to the same drive with
  `moma_hpc/drive_sync.sh`, one way and never deleting on the drive. Git
  history and virtual environments are not copied, and the licensed MM-Borg
  source is in no synced folder (user).
- 2026-12-16: the main argument stays: the case for sanctions in climate
  clubs is an artefact of the modelling assumptions (user).
- 2026-12-16: re-evaluation and post-processing run on the HPC, chained
  after the optimizations, so only the analysis runs locally; several
  experiments are launched by Saturday 19 December 2026, the last day before
  the Christmas break (user).

- 2026-12-16: fix 9 before the launch: the MOMA sites reset the model to the
  state of a new model (`model_reset = "initial_state"`), opt-in, so NU keeps
  the v1.1.0 reset (user asked for the fix before DelftBlue).
- 2026-12-16: the MOMA convergence plots use the corrected hypervolume, fix 8
  (user).
- 2026-12-16: training on 50 climate members and re-evaluating the chosen
  policies on 1001 is by design (user).
- 2026-12-16: the Borg seeding (fix 5) is checked on the HPC with trial runs
  (user).
- 2026-12-16: the main run uses isoelastic utility with the elasticity of the
  UTILITARIAN defaults, 1.45 (fix 4); a linear-utility sensitivity run is
  optional (user).
- 2026-12-16: the pilot runs with a smaller welfare epsilon than 10; the final
  epsilons come from the pilot front (fix 6, user).
- 2026-12-16: one joint optimization with 5 islands, then 15 single-agent
  runs (3 focal profiles x 5 regions) (user, handoff note).
- 2026-12-16: the options live in `MomaOptions`
  (`justice/util/moma_options.py`); a run opts in through the `moma_options`
  block of its config; `analysis/momadps_config.json` opts in to all of them.
- 2026-12-16: Borg gets maximized objectives negated, and returns them
  negated back (`ae639dd`); minimize-only problems such as NU are unchanged.
  Not opt-in: Borg minimized the MOMA welfare by mistake.

## Stack

- 2026-12-16: v2 drops the EMA workbench and Platypus as core dependencies;
  the EMA workbench stays usable through a connector (user).
- 2026-12-16: v2 has its own optimization suite: MOEAs on CPU and GPU,
  MM-Borg as an optional backend for licence holders, later an own
  island-model MOEA, and a single-objective optimizer for comparison with
  traditional IAMs (user). The GPU framework is decided later, with a
  benchmark (user).
- 2026-12-16: v2 has its own FaIR, checked against the `fair` library; only
  CO2 is endogenous now, land use and methane later; the latest FaIR and its
  calibration come later (user).

- 2026-12-16: a justfile for the common commands comes later (user).
- 2026-12-16: GitHub Actions runs every pre-commit hook and the tests on
  `main` and `justice-v2` (`8222edb`).
- 2026-12-16: pre-commit for the hooks: ruff, basedpyright, whitespace and
  file checks, gitleaks, and a commit-message check (`8222edb`).
- 2026-12-16: basedpyright in standard mode on the core model, with a
  baseline of the 33 existing errors (`62902d3`).
- 2026-12-16: ruff on the core model only, line length 88; format and safe
  fixes applied, the other 196 findings stay listed per file in
  `pyproject.toml` until they are fixed (user: fix them in v2, not skip them)
  (`81a34a6`).
- 2026-12-16: uv with a lockfile instead of Poetry (`032c82c`). Python 3.10
  (`.python-version`), `requires-python >=3.10,<3.12`; the numerical
  libraries are pinned in `[tool.uv] constraint-dependencies` (numpy 1.24.3,
  as NU). mkdocs-material 9.7.7, because 9.8 needs Python 3.11.

## Agents

- 2026-12-16: `AGENTS.md`, `CLAUDE.md`, `.claude/` and `context/` stay in
  `justice-v2` as they are for now; their wording is not neutralized before
  the push (user).
- 2026-12-16: **golden rule**: every commit is authored and committed by
  Palok (`PBiswas <p.biswas@tudelft.nl>`), never by Claude or any other AI,
  and commit messages describe the change only: no co-author or session
  lines, no mention of AI or of who asked. The public repository must not
  read as AI-written (user). Checked by the commit-message hooks
  (`no-ai-attribution`, `commit-author`); see `AGENTS.md`, *Golden rules*.
- 2026-12-16: the shared state of the work lives in `context/`, as in
  antislop-scaffolding; the `update-context` skill keeps it short (user).
- 2026-12-16: the agent asks the user before pushing, deleting branches, or
  deciding anything the notes leave open, and never commits to `main` (user).

## Testing

- 2026-12-16: the NU regression test (`tests/regression`) compares SHA-256
  digests of the outputs per environment (OS, machine, numpy, AVX-512), and
  falls back to a tolerance (objectives rtol 1e-9, diagnostics atol 1e-6) in
  an environment without recorded digests. numpy's own exp, log and pow give
  different last bits with and without AVX-512. The policies are kept as
  verbatim CSV text, because the pandas parser does not round-trip every
  value ([README](../tests/regression/README.md)).
