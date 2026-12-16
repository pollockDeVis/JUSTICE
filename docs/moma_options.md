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
