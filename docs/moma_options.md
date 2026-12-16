# MOMA options

The fixes for the MOMA rerun (December 2026) change how MOMA policies are
evaluated. Each change is an option of `MomaOptions`
(`justice/util/moma_options.py`). Every default is the behavior of JUSTICE
v1.1.0, which the Normative Uncertainty (NU) paper uses and which
`tests/regression` checks bit for bit.

A MOMA run opts in through the `moma_options` block of its config
(`analysis/momadps_config.json`). Without that block, a MOMA run behaves as in
v1.1.0. All MOMA sites read the block: `model_wrapper_momadps` and
`model_wrapper_momadps_single_agent` (as the EMA constant `moma_options`, set by
`run_optimization_momadps`, `run_single_agent_momadps` and
`setup_model_from_config`), `pareto_nash_search._init_worker`,
`NashProfileSimulator` and `run_momadps_policy`.

The background of each fix is in the MOMA paper notes
(`known_issues_momadps.md`, `handoff_justice_fixes_2026-12-16.md`).

| Option | v1.1.0 default | Rerun | Fix |
|---|---|---|---|
| `emission_control_start_mode` | `"rescale"` | `"clip"` | 1 |
| `emission_control_growth_mode` | `"legacy"` | `"capped"` | 1 |
| `rbf_parameter_layout` | `"legacy"` | `"named"` | 2 |
| `regional_utility` | `"linear"` | `"isoelastic"` | 4 |
| `borg_seed_mode` | `"none"` | `"seed_plus_rank"` | 5 |

The experiments of the rerun (the games G1 to G3) add options that vary
between the game files (`analysis/games/`), described under
[Experiment options](#experiment-options). Their defaults are also v1.1.0.

| Option | v1.1.0 default | Games |
|---|---|---|
| `regional_time_preference` | `null` (0.015 for every region) | g1, g1m, g3 |

## Fix 1: emission control rate in the start year and after

`EmissionControlConstraint` turns the policy outputs into emission control rates.

**Start year (`emission_control_start_mode`).** In v1.1.0 (`"rescale"`), one
min-max over all regions and states of the world (SOWs) maps the outputs of the
start year (2025) to the range from 1% to 4%. The region and SOW with the lowest
output always start at 1% and the highest at 4%, whatever the absolute outputs
are, so one region's policy changes every other region's start rate. In MOMA the
regions are agents, so they would not act independently, and the unilateral
deviation test of the Pareto-Nash analysis would not be unilateral. With
`"clip"`, each element is clipped to the same range on its own: start rate =
min(max(output, 1%), 4%).

**Later years (`emission_control_growth_mode`).** In v1.1.0 (`"legacy"`), the
rates change only in a year in which at least one region and SOW would increase
by more than 4% (the maximum annual growth rate). In all other years the previous
rates are kept, so increases below the cap are not applied. Commit `7b7ba25`
(Nov 19, 2026) fixed this: with `"capped"`, the new rates apply every year, and
increases are capped at 4%. That commit changed the default and therefore the NU
outputs; the default is now the v1.1.0 rule again, and MOMA opts in to the fix.

In both modes a decrease is held at the previous rate (mitigation is not
reversed).

## Fix 2: RBF parameter layout

Each MOMA agent's policy is a radial basis function (RBF) network with 5 RBFs
and 3 inputs. Its levers are named `center m i`, `radii m i` and `weights m i`,
and every MOMA site passes them as one vector with the centers, radii and
weights in three blocks. `RBF.set_decision_vars` (`solvers/emodps/rbf.py`)
reads a different layout, with the center and radius of each RBF and input
interleaved. So in v1.1.0 (`"legacy"`) the network takes its centers from the
levers c0, c2, ..., c14, r1, r3, ..., r13 and its radii from c1, c3, ..., c13,
r0, r2, ..., r14. Some radii then come from center levers in [-1, 1] and some
centers from radius levers in (0, 1], and the lever names in the archives do not
match their role. The weights are the last block in both layouts and are read
correctly.

With `"named"`, the sites call the new `RBF.set_parameters(centers, radii,
weights)`, which uses each lever as named. `set_decision_vars` and the NU
wrapper are unchanged. Archives from runs before this fix must be evaluated
with `"legacy"`, or their policies change meaning.

## Fix 3: scaling of the policy inputs

Not an option but config values. The MOMA policies observe the global
temperature, its five-year change and the macro-region consumption per capita
(thousand USD per person), each min-max scaled with bounds from the config and
clipped to [0, 1]. The rerun config changes two of the three bounds:

| Input | v1.1.0 bounds | Rerun bounds |
|---|---|---|
| Temperature (°C) | 0.5 to 5.0 | 0.5 to 5.0 (unchanged) |
| Five-year temperature change (°C) | -0.5 to 2.0 | -0.05 to 0.25 |
| Macro consumption per capita (thousand USD) | 20 to 3500 | 0 to 250 |

`analysis/check_moma_input_scaling.py` runs the MOMA wrapper with a
no-mitigation policy (rate held at 1%) and a fast-mitigation policy (4% in 2025,
then 4% more each year), SSP245, the 50 climate members of the config.
Measured on Dec 16, 2026 (both policies pooled):

| Input | Raw range | Covered with v1.1.0 bounds | Covered with rerun bounds |
|---|---|---|---|
| Temperature | 0.66 to 11.95 °C | 96% | 96% (16% of values at 1) |
| Temperature change | -0.039 to 0.32 °C | 14% | 96% (0.3% at 1) |
| Consumption per capita | 4.1 to 209.5 | 5% (13.5% at 0) | 82% |

With the v1.1.0 bounds the consumption input stayed below 0.06, so the
policies responded almost only to the temperature (known issue 1). The
temperature clips at 1 only in the no-mitigation run, from 2094 in one SOW and
almost only after 2100. The temperature change passes 0.25 °C from 2040 in a few
no-mitigation SOWs.

## Fix 4: regional welfare with declining marginal utility

The MOMA objectives are the welfare of each macro region,
`calculate_spatially_disaggregated_welfare`
(`justice/welfare/social_welfare_function.py`): the discounted sum over the
years of (per-period utility - 1), with the states of the world averaged first
(risk aversion 0). In v1.1.0 (`"linear"`) the per-period utility is the
consumption per capita itself, that is linear utility (elasticity 0), although
the UTILITARIAN parameters set an elasticity of marginal utility of 1.45, which
the global welfare applies (known issue 3).

With `"isoelastic"`, the per-period utility is `utility_function(c, 1.45)` =
c^(1 - 1.45) / (1 - 1.45), the same isoelastic utility the global welfare
applies to the equally distributed equivalent consumption, followed by the same
- 1 and discounting (pure rate of time preference 1.5%). The elasticity comes
from the welfare function, so it follows the UTILITARIAN defaults
(`config/default_parameters.py`).

Unit: the macro consumption per capita the MOMA sites pass is the
population-weighted mean of the model's consumption per capita (1e3 x
consumption / population, thousand USD per person), the quantity the global
welfare receives. So 1.45 means the same as in the NU and npj papers. The site
tests check this at every MOMA site.

Scale: with elasticity 1.45 the regional welfare is negative, about -93 to -110
for random policies (SSP245, 50 climate members, Dec 16, 2026), against about
1,650 to 3,400 with linear utility. Higher is still better, and the Borg
adapter handles maximized negative objectives (direction fix), so no `abs()` is
applied. Across four random policies each region's welfare varied by only 0.02
to 0.05 (3 to 10 with linear utility), so the welfare epsilon of 10 in the
config does not fit this scale. The epsilons are set from a pilot run (fix 6).

Whether to also run linear utility as a sensitivity analysis is still open.

## Fix 5: Borg seeding

`MSBorgMOEA` and `MMBorgMOEA` (`run_optimization.py`) never seeded the parallel
Borg library, so the run seed only named files and folders. The Python wrapper
(`solvers/moea/borg.py`) seeds the first library it loads with process id x
time when it is imported, but the MPI classes then load `libborgms.so` or
`libborgmm.so`, which nothing seeded. Runs were therefore not reproducible.

With `"seed_plus_rank"`, the MOMA runners (`run_optimization_momadps`,
`run_single_agent_momadps`) pass the run seed to the Borg algorithm, and every
MPI rank seeds its library with seed + rank, so the islands differ and a run
with the same seed and rank layout is reproducible. The seeding happens after
`Configuration.startMPI` and right before `solveMPI`, so the MPI startup cannot
overwrite it. Rank 0 writes the seeds to `borg_seeds.json` in the run folder
(`BORG_RUNTIME_DIR`). With `"none"`, and in the NU runs, Borg seeds itself as
in v1.1.0. `Configuration.seed(0)` now seeds with 0; before, it ignored 0 and
used the clock.

Open: check in the Borg C source on the cluster how `borgms` and `borgmm` seed
themselves, in particular whether `BORG_Algorithm_ms_run` reseeds after the
Python call. If it does, the seed has to be set another way.

## Fix 6: epsilons from a pilot run (prepared, needs the pilot)

The welfare epsilon of 10 was sized for the old front (welfare minimized by
mistake, fix in the Borg adapter) and for linear utility. With isoelastic
utility (fix 4) the regional welfare is about -100 and varies by hundredths
between random policies, so the epsilons must come from a pilot run with all
fixes: 5 islands, about 10,000 to 20,000 evaluations per island.

`analysis/pilot_epsilons.py` does the analysis once the pilot has run:

1. checks that each island's final archive is epsilon-nondominated in the
   declared directions (as `analysis/check_archive_direction.py`);
2. proposes the welfare epsilons as 1% of each region's welfare range on the
   pilot front, and 0.01 for the fraction above 2 °C (which moves in steps of
   0.02 with 50 SOWs);
3. searches the coarse filter of notebook section 1b (in v1.1.0: 50 for
   welfare, 0.1 for the fraction) that leaves exactly five candidate policies,
   the five strategies of each region in the game. If no filter does, the front
   is too narrow; stop and discuss before going on.

Still to do: run the pilot (it needs MM-Borg on the cluster), choose its
provisional epsilons, then set `epsilons` in `analysis/momadps_config.json` and
the coarse filter in the notebook from the script's output.

## Fix 7: no unused welfare computation

Not an option: the results do not change. The MOMA sites called
`model.stepwise_evaluate` every year and `model.evaluate()` at the end. Both only
compute welfare (`welfare`, `spatially_aggregated_welfare`,
`temporally_disaggregated_welfare`, `states_aggregated_consumption_per_capita`,
`stepwise_marl_reward`), which the MOMA objectives do not use: those come from
the regional welfare and the temperature. The sites now read `model.data` after
`model.stepwise_run`. `NashProfileSimulator.simulate` and `run_momadps_policy`
return the physical outputs without the welfare entries
(`moma_options.model_outputs`), so stale values cannot be read by mistake; the
saved datasets (`DEFAULT_DATASETS_TO_SAVE`) and the notebook's `DATASET_KEYS`
hold no welfare entries.

Measured on Dec 16, 2026: the objectives of all five sites for three random
policies, with the v1.1.0 and the rerun options, and the simulator's physical
outputs were bit-identical before and after. One evaluation of
`model_wrapper_momadps` with the 50 climate members took 0.645 s before and
about 0.57 s after (median of 7, about 11% less); `run_momadps_policy` with all
1001 members 17.8 s and 15.6 s. The welfare was a small part of the cost.

`run_momadps_policy` builds the model without the config's climate members, so
it re-evaluates a policy on all 1001 members. This is by design: the policies are
trained on the 50 members of the config, a representative sample of the 1001, and
re-evaluated on all of them.

## Fix 8: hypervolume with maximized objectives

Not an option of the MOMA sites, but a correction of the convergence indicator
(`solvers/convergence/hypervolume.py`). `calculate_hypervolume_from_archives`
scaled the objectives to [0, 1] and passed them to DEAP's hypervolume, which
assumes that every objective is minimized. The flip of maximized objectives was
commented out, so for MOMA the five welfare objectives were treated as
minimized: raising every welfare by 0.5 lowered the hypervolume (known issue 5).
Maximized objectives are now turned into minimization (1 - scaled value).
Problems that minimize every objective, such as NU, give exactly the same
numbers as before. Callers that declared maximized objectives (MOMA, and the
npj analysis) now get different, corrected numbers.

Normalization. By default the scaler is fitted on the global reference set, as
before. For MOMA that box leaves most island solutions outside (3% to 18% of
each island's final solutions were inside it), so the indicator says little.
`normalization_bounds=(lower, upper)` sets the box explicitly, in the units of
the objectives; the reference point is then its worst corner (1 in every scaled
objective). `objective_bounds_from_archives` gives bounds over all checkpoints
of the given archives (for example all islands of a run) and the reference set,
so every solution is inside. Use the same bounds for every island of a run so
the curves are comparable.

Tests: improving a solution never lowers the hypervolume, with either
normalization; raising every welfare by 0.5 raises it (and lowered it without
the flip); all-minimized problems reproduce the v1.1.0 computation exactly.

## Experiment options

### Pure rate of time preference per region (`regional_time_preference`)

The regional welfare discounts year index i by 1 / (1 + rho) ** (timestep * i),
with the pure rate of time preference rho = 0.015 of the UTILITARIAN welfare
function for every region. `regional_time_preference` gives each macro region
its own rho, written by macro-region name:

```json
"regional_time_preference": {"R5ASIA": 0.0, "R5LAM": 0.0, "R5MAF": 0.0,
                             "R5OECD": 0.015, "R5REF": 0.015}
```

Every macro region must be named and no other name may appear; the error
lists both. The position in the JSON does not matter: the rates are put in
the model's macro-region order, the key order of `data/input/R5_regions.json`
(R5ASIA, R5LAM, R5MAF, R5OECD, R5REF). The MOMA runners and the Nash
analysis check the names before the first evaluation.

`MomaOptions.regional_welfare` passes the rates to
`calculate_spatially_disaggregated_welfare(regional_time_preference=...)`,
which discounts region r by 1 / (1 + rho_r) ** (timestep * i), the same
formula as `calculate_discount_rate`. With `null` (the default) the function
runs the v1.1.0 code unchanged. Only the objectives change: the policies
observe the temperature and consumption, not the discount rate.

Tests (`tests/test_regional_time_preference.py`): without the option the
values are bit-identical to the v1.1.0 computation; 0.015 for all five
regions gives the same values to 1e-12; a region with rate 0 gets the plain
sum of (utility - 1); changing one region's rate leaves the other four
bit-identical; every MOMA site passes the rates in the region order.
Checked on Dec 16, 2026: the objectives of the five sites for random
policies, with no options block and with the rerun options, are
bit-identical to `justice-v2` (`06d5670`).
