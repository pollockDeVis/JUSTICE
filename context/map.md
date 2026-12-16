# Map

The one map of the code: each component with its job, its command, its
inputs and outputs, its docs page and its status. Update a line when one of
these changes. Budget: 150 lines.

Status: *core* is linted and type-checked (ruff, basedpyright); *legacy* is
not yet; *MOMA* reads `MomaOptions`. The docs pages are a scaffold until the
restructuring is done.

## Model

| Component | Job | Command | Inputs, outputs | Docs | Status |
| --- | --- | --- | --- | --- | --- |
| `justice/model.py` | The `JUSTICE` model (a class-level singleton): runs the modules below year by year | `JUSTICE_example.py` | config, `data/input` -> `model.data` | [model](../docs/model/index.md) | core |
| `justice/economy/neoclassical.py` | Neoclassical growth: output, capital, consumption | - | GDP, population, savings | [economy](../docs/model/economy.md) | core |
| `justice/emissions/emission.py` | Regional emissions | - | output, control rate | [emissions](../docs/model/emissions.md) | core |
| `justice/abatement/abatement_enerdata.py` | Abatement cost | - | control rate | [abatement](../docs/model/abatement.md) | core |
| `justice/climate/` | FaIR 2.1.3 coupling, temperature downscaling; reset to the stored or to the initial state (fix 9) | - | emissions -> temperature | [climate](../docs/model/climate.md) | core |
| `justice/damage/kalkuhl.py` | Kalkuhl-Wenz damages | - | temperature -> damages | [damages](../docs/model/damages.md) | core |
| `justice/welfare/social_welfare_function.py` | Welfare; regional welfare with linear or isoelastic utility and an optional time preference rate per region | - | consumption per capita -> welfare | [welfare](../docs/model/welfare.md) | core, MOMA |
| `justice/welfare/decile_welfare.py` | Consumption by income decile within regions after a run (RICE50x shares), floor, EDE per macro region | - | model outputs -> decile consumption | [MOMA options](../docs/moma_options.md#inequality-within-regions-over-income-deciles-regional_inequality_aversion) | core, MOMA |
| `justice/objectives/objective_functions.py` | Objectives of the optimizations | - | model outputs | [objectives](../docs/model/objectives.md) | core |
| `config/` | Default parameters of the modules and welfare functions; model config | - | - | - | legacy |
| `justice/util/data_loader.py`, `model_time.py`, `enumerations.py`, `regional_configuration.py` | Data loading, time horizon, enums, region maps | - | `data/input` | [regions](../docs/reference/regions.md) | legacy |
| `justice/util/emission_control_constraint.py` | Policy output -> emission control rate (start year, growth limit) | - | network outputs | [MOMA options](../docs/moma_options.md) | legacy, MOMA |
| `justice/util/moma_options.py` | The opt-in MOMA fixes; defaults are `v1.1.0` | - | `moma_options` block of a config | [MOMA options](../docs/moma_options.md) | MOMA |

## Optimization and policies

| Component | Job | Command | Inputs, outputs | Docs | Status |
| --- | --- | --- | --- | --- | --- |
| `solvers/emodps/rbf.py` | RBF policy network; `set_parameters` for named levers | - | levers -> actions | [MOEA](../docs/optimisation/moea.md) | legacy, MOMA |
| `solvers/moea/` | Borg (serial, MS, MM) through Platypus; negates maximized objectives | - | problem -> archives, runtime CSVs | [MOEA](../docs/optimisation/moea.md) | legacy |
| `solvers/convergence/hypervolume.py` | Hypervolume of island archives, maximized objectives flipped | - | archives -> hypervolume | [MOMA options](../docs/moma_options.md) | legacy |
| `solvers/convergence/pareto.py` | Epsilon-nondominated sorting | - | CSVs -> reference set | - | legacy |
| `justice/util/EMA_model_wrapper.py` | EMA wrappers: NU (`model_wrapper_emodps`) and MOMA (joint and single-agent) | - | levers -> objectives | - | legacy, MOMA |
| `run_optimization.py` | Optimization runners for NU, MOMA joint and single-agent; MOMA runners take `run_dir` and the Borg settings (`maxTime`, snapshot interval, evaluation log) | `uv run python run_optimization.py` (edited by hand); MOMA through `analysis/moma_pipeline` | config -> `data/` archives | - | legacy, MOMA |
| `analysis/hpc_run.py`, `analysis/hpc_slurm_scripts/` | Cluster entry point and SLURM scripts of the earlier runs (kept as they were) | `hpc_run.py <nfe> <swf> <seed> ...` | -> run folders | - | legacy |
| `analysis/moma_pipeline/` | The MOMA rerun as one command per stage, one run folder per game (STATUS, manifest, DONE markers) | `python -m analysis.moma_pipeline <stage> --run <run>` | game file -> run folder | [MOMA options](../docs/moma_options.md#the-rerun-pipeline) | MOMA |
| `analysis/hpc/` | The rerun on DelftBlue: setup of a code copy (uv, Borg build, preflight), MPI test, smoke job, one driver per game, the single-agent array, status | `sbatch analysis/hpc/driver.sh <game>`; from the Mac, `moma_hpc/hpc.sh` (outside git) | -> run folder | [MOMA options](../docs/moma_options.md#on-the-cluster) | MOMA |
| `analysis/games/` | Game files: the MOMA config plus a `game` block and the game's options | - | - | [MOMA options](../docs/moma_options.md#game-files) | MOMA |
| `analysis/*_config.json` | Run configs; `momadps_config.json` opts in to the MOMA fixes | - | - | [MOMA options](../docs/moma_options.md) | MOMA |
| `rl/` | MOMARL (PPO, GNN); optional extra `rl` | `uv sync --extra rl` | - | [MOMARL](../docs/optimisation/momarl.md) | legacy |

## Analysis

| Component | Job | Command | Inputs, outputs | Docs | Status |
| --- | --- | --- | --- | --- | --- |
| `justice/util/pareto_nash_search.py` | MOMA payoff table of 5^5 profiles (members from the config, or overridden), Pareto-Nash set | `main()` | policy bank -> payoffs | - | legacy, MOMA |
| `justice/util/pareto_nash_simulate.py` | Simulates Nash profiles | - | profiles -> datasets | - | legacy, MOMA |
| `justice/util/output_data_processor.py` | Re-evaluation of optimal policies (NU on 1001 members, `run_momadps_policy`) | - | archives -> outputs | - | legacy, MOMA |
| `justice/util/visualizer.py` | Figures (6,400 lines) | - | outputs -> figures | - | legacy |
| `justice/util/` (rest) | Regret, feature importance, archive processing, RICE50 converter | - | - | - | legacy |
| `analysis/check_archive_direction.py`, `check_moma_input_scaling.py`, `pilot_epsilons.py`, `check_decile_floor.py`, `check_seeding.py` | Checks for the MOMA rerun | `uv run python analysis/<script>.py` | archives, model runs -> report | [MOMA options](../docs/moma_options.md) | MOMA |
| `NU_reproduction.ipynb`, `MOMA_reproduction.ipynb` | Paper figures and tables | Jupyter | run outputs -> figures | - | legacy |

## Tests and tooling

| Component | Job | Command | Inputs, outputs | Docs | Status |
| --- | --- | --- | --- | --- | --- |
| `tests/regression/` | NU outputs bit for bit against `v1.1.0` | `uv run pytest tests/regression` | golden digests | [README](../tests/regression/README.md) | done |
| `tests/` | Unit and site tests (129 on 2026-12-16) | `uv run pytest` | - | - | done |
| `.pre-commit-config.yaml` | ruff, basedpyright, file checks, gitleaks, no AI attribution | `uv run pre-commit run --all-files` | - | `AGENTS.md` | done |
| `.github/workflows/` | CI (hooks and tests); docs build and deploy | GitHub Actions | - | - | done |
