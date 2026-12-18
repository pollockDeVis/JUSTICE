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
| `model_reset` | `"legacy"` | `"initial_state"` | 9 |

The experiments of the rerun (the games G1 to G3) add options that vary
between the game files (`analysis/games/`), described under
[Experiment options](#experiment-options). Their defaults are also v1.1.0.

| Option | v1.1.0 default | Games |
|---|---|---|
| `regional_time_preference` | `null` (0.015 for every region) | g1, g1m, g3 |
| `regional_inequality_aversion` | `null` (macro mean consumption per capita) | g2, g3 |
| `damage_income_elasticity`, `damage_gain_income_elasticity`, `decile_floor_rebalancing` | none: required with a positive aversion | g2, g3 |
| `abatement_income_elasticity` | `"budolfson"` | g2, g3 |
| `decile_consumption_floor` | 0.2733 (thousand USD) | g2, g3 |
| `decile_shares_path` | `null` (`data/input/decile_shares_ssp2_ed57.csv`) | g2, g3 |
| `rbf_radius_max` | 1.0 (upper bound of the RBF radii) | any |
| `borg_preseed` | `null` (random initial populations) | any (g0r, g1s, g1d) |
| `borg_preseed_seeds` | `null` (every joint run is preseeded when `borg_preseed` is set) | any (g0r, g1s, g1d: `[555]`) |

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

The Borg C source settles the open question (below, "What the Borg C source
says"): no MPI driver reseeds. Measured on 2026-12-16 with `libborgmm.so`
built from that source (OpenMPI 4.1.6, 7 ranks, two islands, the first 20
evaluations per island, `analysis/check_seeding.py`): with `"seed_plus_rank"`
runs with seeds 42 and 42 start from the same populations, seed 43 from other
ones, and the two islands from different ones. With `"none"` the seed changes
nothing, and both islands start from the same population.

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

## Fix 9: the model after a reset starts from the state of a new model

Every MOMA site keeps one JUSTICE model and resets it before each evaluation.
In v1.1.0 (`"legacy"`), `JUSTICE.reset()` reloads FaIR's gas partitions, the
state of the carbon cycle at the start year, from
`data/input/fair/gas_partitions_array_default.npy`, and sets the CO2
emissions from the start year on to 0. The stored partitions differ from the
ones the model computes when it is built, by about 1e-8 relative in 54 of
their 512 values (two climate members). So the first evaluation of a new
model differed from all later ones: the global temperature from 2017 on, and
the welfare of a random policy by about 5e-7 relative. Every worker's first
evaluation, and every `run_momadps_policy` (which builds a new model),
differed from the evaluations after a reset; for the same policy on all 1001
members, `run_momadps_policy` and the simulator gave the same fraction and
welfare 3e-7 apart (measured Dec 16, 2026).

`CoupledFAIR` now keeps the gas partitions and the CO2 and CO2 FFI emissions
and cumulative emissions from the start year on, as they are when the model
is built. With `"initial_state"`, the MOMA sites call
`JUSTICE.reset(initial_state=True)`, which puts them back, so every evaluation
equals the first evaluation of a new model, bit for bit. The default and the
NU wrapper keep the v1.1.0 reset, so the NU outputs do not change
(`tests/regression`).

Tests (`tests/test_model_reset.py`): after a run and a reset the climate state
equals the stored one; the default reset still loads the file; with
`"initial_state"` an evaluation after another policy equals the first one in
the objectives and in every model output, at the joint and the single-agent
wrapper; the payoff-table worker and the simulator give the objectives of the
joint wrapper on a new model for the same policy; with `"legacy"` they still
differ. The re-evaluation test now finds `run_momadps_policy` and the
simulator equal on all 1001 members.

Checked on Dec 16, 2026 against `justice-v2`: without an options block the
objectives of the five sites are bit-identical. With the rerun options, the
evaluations on a new model (the two wrappers, `run_momadps_policy`) are
unchanged, and the payoff-table worker and the simulator, which reset before
every profile, changed: they now give the new-model values.

`g0.json` opts in with `momadps_config.json`; `g1.json` and `g1m.json` are left
as they were, since `g1s.json` and `g1d.json` replace them.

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

### Inequality within regions, over income deciles (`regional_inequality_aversion`)

A macro region with a positive inequality aversion a gets its welfare from the
consumption of the ten income deciles of each of its regions, after RICE50x
(`modules/mod_inequality.gms`). The deciles are computed from the model outputs
after the run and do not feed back into the economy, so the model dynamics are
those of G0; only the objective changes (`justice/welfare/decile_welfare.py`).
A region with aversion 0, and every region without the option, keeps the
existing path, bit for bit.

For region n, year t and decile d, with q the decile's income share:

```
w_dam  = q^xi / sum_d q^xi            xi: damage_income_elasticity
w_gain = q^xi_g / sum_d q^xi_g        xi_g: damage_gain_income_elasticity
w_abat = q^omega / sum_d q^omega      omega: abatement_income_elasticity, or
         omega = 3.3219 - 0.2334 ln(baseline GDP per capita in USD)   ("budolfson")
k    = consumption / net output                      (1 - savings rate)
G    = mean over SOWs of gross output * k
Dpos = mean over SOWs of max(damage, 0) * k          damages
Dneg = mean over SOWs of max(-damage, 0) * k         gains (negative damages)
A    = mean over SOWs of abatement cost * k
c    = 1e3 (G q - Dpos w_dam + Dneg w_gain - A w_abat) / (0.1 population)
c    = max(c, floor), after the rebalancing if it is on
EDE(r, t) = [sum over n in r, d of (0.1 pop(n,t) / pop(r,t)) c^(1-a)]^(1/(1-a))
W(r) = sum over t of discount(r, t) (u(EDE) - 1)
```

`u` is the per-period utility of `regional_utility` (isoelastic, 1.45, in the
rerun) and the discount follows `regional_time_preference` if it is set. The
SOW mean comes first because the risk aversion is 0, as in the existing
regional welfare. c is in thousand USD per person, the unit of the macro
consumption per capita; without a floor the deciles of a region add up to its
consumption. The baseline GDP per capita is the scenario's exogenous GDP over
population (`economy.gdp_array`, trillion USD, over `population_array`,
million), not the model's output. Damages are split into their positive and
negative parts in each SOW before the mean, so that gains get their own
elasticity.

**The shares** come from RICE50x (`data_ed57`, parameter `quantiles`, SSP2),
converted without a GAMS licence by `analysis/convert_rice50x_deciles.py` into
`data/input/decile_shares_ssp2_ed57.csv` (57 regions, 2015 to 2100 in five-year
steps). On load they are ordered as the model's regions, interpolated linearly
to the model's years, held at the 2100 value after 2100, and divided by their
sum per region and year (two raw cells do not sum to 1: `sui` 2015, 1.0548,
and `golf57` 2015, 1.0109). Their order is kept as given: in 136 of the 1,026
region-years a decile has a smaller share than the one below it. They are
published in this repository with Palok's agreement (2026-12-16); work that
uses them cites RICE50x as their source.

**Options without a default.** `damage_income_elasticity`,
`damage_gain_income_elasticity` and `decile_floor_rebalancing` must be set in
any config with a positive aversion; a config without them is refused. Their
values are not fixed in the code.

**The floor and the rebalancing.** `decile_consumption_floor` (thousand USD per
person and year; `null` for none) bounds each decile from below. With
`decile_floor_rebalancing`, RICE50x's loop (`mod_inequality.gms`, lines 316 to
322) runs first on each region and year: every decile below the floor is raised
to it, the amount added is taken from all ten deciles in equal parts, and this
repeats; the region's total is kept. In RICE50x this loop is a calibration
step, not part of a policy run. Where a region's mean is below the floor, no
redistribution can lift every decile; there every decile ends at the floor.

**The floor diagnostic** (`analysis/check_decile_floor.py`) runs the two fixed
policies of `check_moma_input_scaling.py` and reports the share of (region,
year up to 2100, decile) cells below the floor per macro region, the regions
and years where it binds, and the region-years with net gains. The decile
choices are its arguments. Measured on Dec 16, 2026 (SSP245, the 50 climate
members of the config, floor 0.2733, no rebalancing, gain elasticity 1): with a
damage elasticity of 0.60 or of 0.85, no cell is below the floor in either
run; the lowest decile consumption is 0.278. Net gains occur in `fin`, `nor`
(R5OECD) and `rus` (R5REF) from 2019; in R5ASIA, R5LAM and R5MAF only under
fast mitigation, from 2141, at most 0.03% of gross output.

Tests (`tests/test_decile_welfare.py`): the shares sum to 1 and keep their
order; the deciles sum to the regional consumption (1e-10, regions with gains
included); equal shares with unit elasticities give every decile the mean;
gains use their own weights, and with the damage elasticity for gains the
result equals the signed formula; a hand-computed case with two regions,
three years and two SOWs; the EDE never rises with the aversion; aversion 0 on
the decile path gives the G0 objectives to 1e-9; only the regions with a
positive aversion change; the rebalancing keeps the total; every MOMA site
computes the decile welfare; the diagnostic counts the cells. Checked on Dec
16, 2026: without the option the objectives of the five sites are
bit-identical to `justice-v2`. One evaluation of `model_wrapper_momadps` with
50 members took 0.608 s without the deciles and 0.622 s with them in three
regions (median of 7).

### RBF radius bound (2026-12-18)

`rbf_radius_max` (default 1.0, must be > 0) is the upper bound of the RBF radii
in the optimization: the joint runs, the pilot's random policies and the
single-agent runs all draw radii from [1e-9, `rbf_radius_max`]. Centers and
weights keep their bounds, and the RBF evaluation does not clip radii. Measured on
g0 settings: a policy asking for full abatement with every radius at 1 reaches only
0.80 to 0.84 abatement and `fraction_above_threshold` 0.48 (g0's front edge was
0.50); with radii up to 2 it reaches 0.38, and up to 5 and 10 it reaches 0.30, the
physical best under the 0.04-per-year ramp. Normalized weights make the output a
weighted average of the Gaussians, so it is near 1 only where all are near their
peak; with three scaled inputs moving over their range, radii of at most 1 cannot
hold that.

### Borg preseed (2026-12-18)

`borg_preseed` (default `null`: Borg's random initialization; `"full_abatement"`;
other values raise) starts every island from an initial population that contains
one ambitious policy. Reason: 200 random policies within the bounds reach at best
0.60 of members above 2 degC, while a policy with every RBF radius at its upper
bound and equal weights reaches the physical best, 0.30; the search should not
have to find the full-abatement region from random starts. The seed policy has,
for every macro region of the problem (all five in the joint and pilot runs, the
one variable region in the single-agent runs), centers at the middle of their
bounds and every radius and weight at its upper bound (`rbf_radius_max`; weights
are normalized anyway). It is built from the lever list the optimization uses.

How it is set: `Borg.setInitialPopulation` (`solvers/moea/borg.py`) calls
`BORG_Algorithm_initial_population` on every rank after `startMPI` and the rank
seeding, before `solveMPI`; workers ignore it. Pitfall: with asynchronous workers
the master calls `next()` several times before any result returns, and each call
with an empty queue and an empty population runs the preseed again, so a small
preseed is evaluated many times. The initial set is therefore complete: 2 x
population capacity solutions (200, the size of Borg's uniform initialization), the
seed policy first and 199 uniform random policies within the bounds, drawn with a
per-rank RNG seeded with the Borg seed of the rank (run seed + rank, fix 5), so
islands start from different random sets. The games g0r, g1s and g1d use it, with
`consumption_max` 70 (from 250).

`borg_preseed_seeds` (default `null`) limits the preseed in joint runs (the pilot and
the joint seeds) to the game seeds in the list; single-agent runs are always
preseeded when `borg_preseed` is set, so that the deviation test is as strong as
possible. The pilot uses the game's first seed. The games use `[555]`: seed 66
starts fully random and seed 555 preseeded, so the merged front holds both, and the
gap between the two seeds measures the search limitation of the optimization (to be
reported in the paper's limitations). Acceptance check after the runs: the preseeded
run's lowest fraction above 2 degC is at most 0.32 (physical best 0.30). With the
list `[555]` the pilot (seed 66) is not preseeded. Values that are not ints, or
seeds that are not game seeds (pipeline game check), raise.

## The rerun pipeline

`analysis/moma_pipeline` runs the rerun as one command per stage, each a thin
call to the existing functions:

```
python -m analysis.moma_pipeline <stage> --run <run folder> ...
```

Exit code 0 means done or skipped, 3 `NEEDS_DECISION`, anything else failed.
A command can be started from any folder; it works from the repository root.

### Game files

`analysis/games/<game>.json` is a MOMA config with the keys of
`analysis/momadps_config.json` plus a `game` block (`name`, `seeds`,
`islands`, `nfe_per_island`, `pilot_nfe_per_island`) and the options of the
game. `g0.json` is `momadps_config.json` plus the block (seeds 66 and 555);
`g1.json` and `g1m.json` add `regional_time_preference` (seed 66). The tests
check that the other keys equal `momadps_config.json` and that `g0.json`
gives bit-identical objectives. `g2.json` and `g3.json` come with the decile
welfare (B5).

### Run folder

```
<run>/config.json  manifest.json  STATUS
<run>/00_prepilot/  01_pilot/  02_joint/seed_<s>/  03_reference/  04_game/
<run>/05_reeval/    06_single/profile_<p>/agent_<k>/    07_convergence/
```

- `config.json` is the game file as `prepilot` found it, plus the epsilons
  from the pilot (`epsilons` stage). Every later stage reads it; the game file
  is never edited. If the game file changes after `prepilot` created the run
  folder, `prepilot` refuses to go on: start a new run folder.
- Each stage ends by writing a marker in its folder: `DONE` for the stage
  that owns the folder, `DONE.<stage>` for a stage that shares it (`epsilons`
  in `01_pilot`). A stage that finds its marker returns at once with exit
  code 0. A stage that starts without it first empties what it writes: the
  owner the whole folder, the others their own files. So a requeued job
  starts the stage again from scratch. To redo a finished stage, delete its
  marker; the later stages are not redone unless their markers are deleted
  too.
- `STATUS` has one line per stage, `<stage> RUNNING|DONE|FAILED|NEEDS_DECISION
  <time>`, rewritten in place under a lock file (several jobs of the
  single-agent array write it at once).
- `manifest.json`: the game, the SHA-256 of its file, the commit
  (`git rev-parse HEAD`, or the file `COMMIT` in the repository root when
  the code came by rsync without `.git`, with a flag for modified files),
  the packages (`uv pip freeze`, or the installed distributions when uv is
  not on the PATH), the host and SLURM job, and per stage its arguments,
  seeds, start, end, status, commit and job.
- Under `mpirun` every rank runs the command; only rank 0 writes files. A
  serial stage started under `mpirun` does its work on rank 0 only.

### Stages

| Stage | Does |
|---|---|
| `prepilot --game --run [--n-policies 100]` | Creates `config.json` and `manifest.json`. Evaluates 100 policies drawn uniformly within the lever bounds (`numpy.random.default_rng(0)`, one draw of 100 x 175 values) with `model_wrapper_momadps` and the game's config, serially. Pilot epsilon of a region = 2% of the range of its welfare over them; 0.01 for the fraction. Writes `policies.csv`, `ranges.json`, `pilot_epsilons.json` and `config_pilot.json` (the config with the pilot epsilons). |
| `pilot --run [--nfe] [--max-time-hours]` | `run_optimization_momadps` with `config_pilot.json`, the first seed of the game and `run_dir=01_pilot`. `--nfe` is per island (default: the game's `pilot_nfe_per_island`). |
| `epsilons --run` | `analysis/pilot_epsilons.analyse` on the final snapshot of each island (`mm_intermediate/mm_<i>/<nfe>.csv`; without island snapshots, the run's final archive). Every direction check must be `ok`, else FAILED. Epsilons = 1% of each welfare range on the pilot front; if the front at those epsilons has more than 2,000 policies, 2%, then 5%. Fraction 0.01. Writes `pilot_report.json`, `epsilons.json` and the epsilons into `config.json`. |
| `seeds --game` | Prints the seeds of the game, space-separated. |
| `joint --run --seed [--nfe] [--max-time-hours]` | `run_optimization_momadps` with `config.json` into `02_joint/seed_<s>`. Needs the `epsilons` stage; refuses a seed the game does not list. |

| `reference --run` | Needs every seed's `joint`. Merges the final archives of all seeds: the last snapshot of each island and the archive the optimizer returned, with the columns `seed` and `source` added. `front.csv` = epsilon-nondominated at the run's epsilons (`eps_sort`, welfare maximized); `reference_set.csv` = the same with one tenth of the welfare epsilons and 0.001 for the fraction. `reference.json` has the sizes. |
| `candidates --run [--rows r0 r1 r2 r3 r4]` | The coarse filters of notebook section 1b (`pilot_epsilons`: welfare shares 0.05 to 1.00, fraction steps 0.02 to 0.40) on the front. Among the filters that leave exactly five policies, the smallest welfare share, then the smallest fraction step. `candidates.csv` = those five rows in front order: the five strategies of every region, action 0 to 4. If no filter leaves five: `filter_grid.csv` (the count per cell), `NEEDS_DECISION`, exit code 3. With `--rows`, the five named rows of `front.csv` (0-based, in the order given) instead of a filter, recorded in `filter.json` (`"by_hand": true`) and in the manifest; this settles a `NEEDS_DECISION`, after which the driver is resubmitted. To change a finished choice, delete `DONE.candidates` and every later stage first. |
| `payoff --run --workers N` | `run_5pow5_payoff_table` on `candidates.csv` with `config.json` and N worker processes (always given: `cpu_count()` counts the whole node). The rows are then sorted by profile, each line kept as written, so the table and the numbering of the equilibria do not depend on the order in which the workers finished. |
| `equilibria --run` | `pareto_nash_set` and `undominated_equilibria` on the payoff table. `pareto_nash.csv` numbers the equilibria 0, 1, ... in payoff-table order (column `payoff_row`: the row in the payoff table); the focal profiles and the single-agent runs refer to these rows. Writes `focal_profiles.json` and `indicators.json` (below), and simulates the focal profiles into `simulations/` with `simulate_nash_profiles_by_row_index` (the datasets of notebook section 3). |
| `single --run --profile 0..2 --agent 0..4 --nfe [--max-time-hours]` | `run_single_agent_momadps` into `06_single/profile_<p>/agent_<k>`: region k free, the other four at their strategy of focal profile p (`policy_index` = its row in `pareto_nash.csv`, the policy bank `candidates.csv`), the first seed of the game. Epsilons: one fifth of region k's welfare epsilon in `config.json`, and 0.01 for the fraction. `--nfe` is per island and has no default. |
| `verdict --run` | Needs all 15 single-agent runs. Per focal profile and region, with (w\*, f\*) the region's payoff at the profile and e_w, e_f the joint run's epsilons for its welfare and the fraction, on every point of the run's final archives (island snapshots and the optimizer's archive): FAIL if a point has w >= w\* and f <= f\* and w > w\* + e_w or f < f\* - e_f; PASS if not FAIL and a point lies within e_w and e_f of (w\*, f\*); INCONCLUSIVE otherwise. Also the highest-welfare point: its welfare gain over w\* (absolute and in % of \|w\*\|) and its change in the fraction. Writes `06_single/verdicts.json` with the counts per profile. |
| `reevaluate --run [--workers 30] [--payoff]` | The focal profiles simulated with all 1001 climate members (`simulate_nash_profiles_by_row_index` with `config_all_members.json`, the config without its members), datasets in `05_reeval/simulations/` as notebook section 3 expects, and `focal_objectives.json` with the objectives on 50 and on 1001 members. With `--payoff` (a second marker, `DONE.payoff`): the payoff table on all members (`payoff_table_1001.csv`, `--workers` processes of about 6 GB each), its Pareto-Nash set (`pareto_nash_1001.csv`), and in `x3.json` how many undominated equilibria of the 50-member game are still equilibria, and still undominated, on all members (check X3). `driver.sh` passes `--payoff` unless `REEVAL_PAYOFF=0`. |
| `convergence --run` | A stub this week: writes only `DONE`; the hypervolume curves come in January. Deletes nothing. |
| `bundle --run` | Tars every file under 5 MB of the run folder into `results_<game>.tar.gz`. Always rebuilt, since the single-agent runs add files after the driver. |

`pilot` and `joint` also take `--optimizer` (`MMBorgMOEA` by default;
`EpsNSGAII` runs serially, for tests), `--population-size` (100),
`--snapshot-every` (1,000) and `--log-evaluations`. With MM-Borg they set
`BORG_ISLANDS` from the game block, and fail if the environment already holds
another value. After the run, rank 0 writes `final_archive.csv` (the
archive the optimizer returns) and `epsilon_progress.csv`.

### On the cluster

`analysis/hpc/` holds the SLURM scripts and the scripts that set up a code copy
on DelftBlue. Their settings are variables at the top, and environment
variables override them (`MOMA_REPO`, the code copy, default
`/scratch/$USER/JUSTICE`; `MOMA_RUNS`, default `/scratch/$USER/moma_runs`;
`MOMA_MODULES`, default `2026 cpu openmpi`; `MOMA_MPIRUN`; the hours given to
Borg). Every script loads the same module stack: the Python environment, the
Borg libraries and the jobs must use one OpenMPI, since MPI libraries of
different stacks are not compatible. If `module` is not defined in the job's
shell, the scripts source `/etc/profile` first. Untested on DelftBlue so far:
`mpi_test.sh` is the first job to run.

| Script | Does |
|---|---|
| `setup_remote.sh` | Run from a code copy on a login node (which has internet). uv (installed with `pip --user` if missing; cache on scratch), Python 3.10, `uv sync --frozen` with that Python (read timeout 300 s, 8 downloads at once, no Python downloads by uv), the Borg libraries with `build_borg.sh`, then `preflight.sh`. Python is the build uv itself would install (its download list is built in), but fetched with curl (resumes, retries; uv's mirror, then GitHub) and unpacked with tar into `/scratch/$USER/.local/python`: on DelftBlue on 2026-12-16 uv's own install, which downloads and unpacks in one stream, stalled past its 30 s read timeout four times. `MOMA_PYTHON` names another Python 3.10 instead. Prints the download speed and the time of `uv sync`. |
| `build_runtime.sh <code> <python archive>` | Packs the jobs' runtime into `<code>/runtime.tar`: the Python 3.10 build with every locked package (no dev group, `uv export`) in its own site-packages, and the code without `.venv`, `tests`, `docs` and notebooks, bytecode compiled. Built in the login node's local `/tmp`, written to scratch as one file (1.1 GB, about 40,000 files inside). `setup_remote.sh` runs it after the Borg build. |
| `runtime.sh` | Sourced by every job script before it changes into the code: unpacks `runtime.tar` once per job into `$TMPDIR/moma_runtime` (the node's local disk, removed with the job) and points `REPO` and `PY` there; MPI ranks and worker processes then start from local disk. The run folders stay on scratch. `MOMA_LOCAL_RUNTIME=0`, or no `runtime.tar`, leaves `REPO` and `PY` as they were. The jobs are single-node, so one copy per job serves every rank. It also sets `PYTHONNOUSERSITE=1`: a plain Python reads the user's own packages (`~/.local/lib/python3.10/site-packages`) before its own, and in the smoke job of 2026-12-17 an old scipy from there shadowed the locked one; the preflight checks that numpy, scipy, pandas, `justice`, `ema_workbench` and `platypus` load from the runtime. |
| `build_borg.sh <src> <build> [<code>]` | Compiles `libborg.so` (gcc), `libborgms.so` and `libborgmm.so` (mpicc) from the MM-Borg source as its makefile does (-O3, -shared -fPIC, -lm) into a build folder, records compilers, modules and source SHA-256 in `build_info.txt`, rebuilds only when a source changed, fails if `libborgmm.so` lacks `ms_max_time` or `output_frequency`, and copies the libraries into the code copy. The source is licensed and never goes into the repository. |
| `preflight.sh` | Checks on a login node, no job needed: Python 3.10 in `.venv`, imports, `libmpi.so`, the three libraries and the two symbols, the serial Borg direction test, every game file, that `runtime.tar` unpacks and runs the pipeline on its own, a 3-policy prepilot of g0, and `sbatch --test-only` of every job script (wrong account, partition or memory line). Exits with the number of failed checks. |
| `mpi_test.sh [game]` | 13 cores, about 20 minutes: `driver.sh` and then the 15 tasks of `single_agent_array.sh`, one after the other, on the game shrunk (the first 5 climate members, two islands, 200 evaluations per island, 100 for the single-agent runs) in `mpi_test_<game>_<job>`. If `candidates` needs a decision, it takes five rows spread over the front with `--rows` and resumes the driver. `SEEDING=1` adds the seeding check (three pilots, seeds 42, 42, 43). Ends with `MPI TEST PASSED` or `MPI TEST FAILED`. |
| `smoke.sh [game]` | `prepilot` and a pilot in a fresh run folder `smoke_<game>_<job>`, with Borg's own limit (0.1 h) and the evaluation log; prints the exported Borg symbols and the number of evaluations in the time, then runs `epsilons`. The throughput measurement for the walltimes. |
| `driver.sh <game>` | One node, 61 ranks: every stage of the game in order, `pilot` and `joint` under `mpirun`, the rest serially (`payoff` with 60 workers). `--requeue`; resubmitting resumes at the first unfinished stage. Stops at the first failure, and at `candidates` with exit code 3. Runs `reevaluate` only if the code copy has it. |
| `single_agent_array.sh <game>` | The 15 single-agent runs as an array (`0-14%5`; task i: profile i // 5, region i % 5), submitted with `--dependency=afterok:<driver job>` and `--kill-on-invalid-dep=yes`. The task that finds all 15 runs done runs `verdict` and `bundle` (a `mkdir` lock makes it one task). |
| `status.sh [game ...]` | `STATUS` of every game, flagged when a stage failed or needs a decision, then `squeue` and the jobs of the last three days. |

Why the jobs run from local disk. Measured on DelftBlue on 2026-12-16 (job
2004375, `mpi_test.sh`, node cmp219, the environment in `.venv` on `/scratch`,
BeeGFS): every stage took 4.5 to 5.5 minutes, the trivial ones (`epsilons`,
`reference`) included; the stage processes waited in the BeeGFS client
(`SocketTk_poll`) at 0.2% CPU, reading one library or `.pyc` file after another.
The node kept about 0.1 GB of the job's files in its page cache, with 241 GB
free. On the same node, `import numpy, pandas, scipy.stats, scipy.optimize` took
more than 150 s, then 72 s, 7 s and 1 to 2 s in four runs in a row; the loaded
modules made no difference (one folder in `LD_LIBRARY_PATH`). On the login node,
unpacking the Python build (thousands of small files) onto scratch took 148 s;
its download took 0.7 s. The environment is 1.2 GB in 32,424 files, so a process
that touches a few thousand of them waits minutes; one archive read does not.
The payoff table of that job ran at 12 profiles per second with 12 workers and
5 members, worker start-up included.

Smoke job 2010359 (2026-12-17, g0, 61 ranks, 55 workers, 50 members, Borg's
limit 0.1 h): 26,762 evaluations in 526 s, start-up included (51 per second);
batch step MaxRSS 35.1 GB (about 0.58 GB per process, of 238 GB). At that speed
a joint seed of g0 (200,000 evaluations per island, 5 islands) takes about
5.5 hours, under `JOINT_HOURS=8`; the pilot about 35 minutes; a single-agent run
(50,000 per island) about 1.4 hours, under `SINGLE_HOURS=3`. The MPI test
2010039 (13 cores) peaked at 8.25 GB of 50.7 GB.

With the local runtime, the same `mpi_test.sh` rehearsal in the cloud workspace
(7 ranks, `TMPDIR` set, `runtime.tar` built by `setup_remote.sh`) unpacked it in
1 s, ran every rank and worker from it and passed in 1,098 s; it wrote nothing
into the local copy but 9 bytecode files, and every output into the run folder.

The order on the cluster: a code copy per commit under
`/scratch/$USER/code/JUSTICE-<sha>` with a `COMMIT` file (no `.git`; the
manifest takes the commit from it), `setup_remote.sh` in it, `mpi_test.sh`,
`smoke.sh`, then `driver.sh` and `single_agent_array.sh` per game. Jobs get
the code copy through `MOMA_REPO`, so a new copy never changes the code under
a running or requeued job. An interactive allocation serves for debugging:

```
srun --partition=compute-p2 --account=research-tpm-mas --ntasks=13 \
    --cpus-per-task=1 --mem-per-cpu=3900M --time=01:00:00 --pty bash -il
MOMA_MPIRUN="srun --overlap -n 13" bash analysis/hpc/mpi_test.sh
```

By hand, from a code copy:

```
mkdir -p logs
sbatch analysis/hpc/mpi_test.sh g0
sbatch analysis/hpc/smoke.sh g0
sbatch --job-name=moma_g0 analysis/hpc/driver.sh g0
sbatch --dependency=afterok:<driver job id> --kill-on-invalid-dep=yes analysis/hpc/single_agent_array.sh g0
analysis/hpc/status.sh
```

Measured in the cloud workspace on 2026-12-16 (2 cores, OpenMPI 4.1.6, the
libraries built by `build_borg.sh` from the MM-Borg source): `mpi_test.sh`
with 7 ranks under `mpirun --oversubscribe`, 2 climate members, 60
evaluations per island and 30 per single-agent island, `SEEDING=1`: every
stage through `driver.sh` (prepilot to bundle, `reevaluate` on 1001 members
included), the 15 tasks of `single_agent_array.sh`, the verdict and the
seeding check, `MPI TEST PASSED` in 1,130 s, of which the payoff table took
about 9 minutes (6 workers on 2 cores).

`tests/test_hpc_scripts.py` checks that every script parses, is executable,
passes shellcheck and loads the same module stack, that `build_borg.sh`
refuses an incomplete source, and runs `driver.sh` without SLURM, modules or
`mpirun` (EpsNSGAII, two climate members): it stops with exit code 3,
`status.sh` flags it, and a second submission skips the finished stages.
`tests/test_moma_single.py` runs one task of `single_agent_array.sh` the same
way, with the other 14 runs already done: it runs its single-agent run, then
the verdict and the bundle. `tests/test_check_seeding.py` tests the seeding
check on synthetic evaluation logs.

### The members of the payoff table

`run_5pow5_payoff_table` and `pareto_nash_search._init_worker` take
`climate_ensemble_members`: by default the config's members, as before; a list,
or `None` for all 1001. The `reevaluate --payoff` stage passes `None`.

A uniform profile is a candidate's joint policy, so `reevaluate` and
`run_momadps_policy` evaluate the same policy on all members; with fix 9 the
test finds the same objectives, bit for bit.

### Focal profiles and indicators

The focal profiles are chosen among the undominated equilibria, in the order of
the single-agent stage's `--profile`:

0. the profile in which all five regions play the same candidate (if several,
   the lowest fraction). If there is none, the equilibrium whose fraction is
   nearest the median fraction, and `focal_profiles.json` records
   `"uniform_in_pn_star": 0`, so the chain does not stop;
1. the lowest fraction;
2. the highest fraction.

Ties go to the lowest row of `pareto_nash.csv`.

`indicators.json`:

- I1: the number of profiles, of Pareto-Nash equilibria and of undominated
  equilibria;
- I2: the minimum, median and maximum fraction over the undominated
  equilibria, and how many are below 0.5;
- I3: every undominated equilibrium simulated with the config's climate
  members; per macro region the abatement cost as a share of gross output
  (the sum over the member regions of `abatement_cost` over the sum of
  `gross_economic_output`, mean over 2025 to 2100 and the SOWs). An
  equilibrium is `capacity_based` if R5OECD's share is the highest or second
  highest and R5MAF's the lowest or second lowest; the count is reported;
- I4: which of the five uniform profiles are Pareto-Nash equilibria, and which
  are undominated.

On the payoff table of the December runs
(`PROCESSED_DATA_ECR_FIX/payoff_table_5x5x5x5x5.csv`, not in git) the stage
gives 3,125 profiles, 99 equilibria, 80 undominated, fractions 0.38 to 0.60
with median 0.48, 47 below 0.5, and the focal rows 98 (profile 4,4,4,4,4),
10 (0,1,4,3,2) and 58 (3,3,3,2,0), as checked by hand on 16 December
(`tests/test_moma_postprocess.py`, skipped where the file is absent). The
tests also check the equilibria against a brute-force reading of the
definitions on a synthetic table.

### Settings of the parallel Borg

`run_optimization_momadps` and `run_single_agent_momadps` take four optional
arguments; their defaults keep the v1.1.0 behavior, and only `MSBorgMOEA` and
`MMBorgMOEA` receive the Borg settings:

- `run_dir`: the output folder, instead of
  `<datapath>/MOMADPS_<year>_<month>_<random>_ref<scenario>_<seed>`.
- `max_time_hours`: passed to `solveMPI(maxTime=...)`, Borg's own
  wall-clock limit. Borg then stops and returns its archive, so a run killed
  at the SLURM walltime no longer leaves nothing. Keep it well under the
  job's walltime.
- `output_frequency`: Borg writes a runtime snapshot (the island archive)
  every this many evaluations, through `BORG_Algorithm_output_frequency`;
  Borg's default is 100. If the library does not export the symbol, a
  message says so and the default stays.
- `log_evaluations`: every rank appends each evaluation it runs to
  `evaluations/island_<i>_rank_<r>.txt` in the run folder: the start time,
  then the decision variables as Borg passed them. Sorted by time, the first
  100 lines of an island are its initial population, which is what the
  seeding check compares. This is written in Python, because the C option
  (`solveMPI(allEvaluations=...)`) does not exist in `libborgmm.so` (below).

### What the Borg C source says (MM-Borg distribution, read 2026-12-16)

- `libborgmm.so` is built from `borgmm.c`, which includes `borgms.c` and
  `borg.c`. `BORG_Algorithm_ms_max_time` and
  `BORG_Algorithm_output_frequency` are defined in `borgms.c` outside any
  conditional, so both MPI libraries export them.
  `BORG_Algorithm_output_evaluations` sits in `#ifndef _BORG_MMDRIVER_H_`, so
  it is compiled into `libborgms.so` only, and only the master-slave loop
  writes the evaluation file.
- No MPI driver seeds the random number generator: `BORG_Random_seed` (in
  `borg.c`) is called by neither `borgms.c` nor `borgmm.c`, and
  `BORG_Algorithm_ms_run` does not reseed. The seed fix 5 sets before
  `solveMPI` therefore stays in force.
- Without a seed the generator (`mt19937ar.c`) starts from its built-in
  default seed. The Python wrapper seeds only the library it loads at import
  (`Configuration.initialize`); `setBorgLibrary` then loads `libborgmm.so`,
  which nobody seeds. So in the v1.1.0 MM runs every rank started from the
  same generator state, whatever the run seed. Measured (fix 5): without a
  seed, both islands of a run start from the same population, and the run
  seed changes nothing.

Tests (`tests/test_moma_pipeline.py`): a serial dry run of `prepilot`,
`pilot`, `epsilons` and `joint` (EpsNSGAII, two climate members) writes the
layout above and a second call skips every stage; the STATUS, manifest, marker
and rank rules; the epsilons from synthetic island archives, including the
2% and 5% steps and a failed direction check; the pipeline evaluates the same
problem as `run_optimization_momadps` (constants, levers, outcomes);
`g0.json` and `momadps_config.json` give bit-identical objectives for three
random policies (50 climate members); the Borg settings reach `solveMPI` only
when set, through a fake Borg module.
