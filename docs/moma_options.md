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
