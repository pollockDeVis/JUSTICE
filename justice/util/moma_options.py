"""
Behavior options for the MOMA (multi-objective multi-agent) code paths.

The fixes for the MOMA rerun (December 2026) change how MOMA policies are evaluated.
Each change is an option here, and every default is the behavior of JUSTICE v1.1.0,
which the Normative Uncertainty (NU) code paths keep. A MOMA run opts in through the
`moma_options` block of its config (analysis/momadps_config.json); without that
block it runs as in v1.1.0.

The four MOMA sites read the options from the config:

- model_wrapper_momadps and model_wrapper_momadps_single_agent
  (justice/util/EMA_model_wrapper.py), as the EMA constant `moma_options`;
- pareto_nash_search._init_worker and NashProfileSimulator
  (justice/util/pareto_nash_simulate.py).

The options are listed in docs/moma_options.md, with the reason for each.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any, Mapping, Optional

import numpy as np

from justice.util.emission_control_constraint import (
    EmissionControlConstraint,
    GrowthMode,
    StartMode,
)
from justice.welfare.social_welfare_function import RegionalUtility

CONFIG_KEY = "moma_options"

# The emission control limits of all MOMA sites (unchanged since v1.1.0).
MAX_ANNUAL_GROWTH_RATE = 0.04
MIN_EMISSION_CONTROL_RATE = 0.01


# The model outputs that only stepwise_evaluate and evaluate compute. The MOMA sites
# skip those calls (fix 7), so these entries of model.data are not up to date there.
WELFARE_KEYS = (
    "spatially_aggregated_welfare",
    "stepwise_marl_reward",
    "states_aggregated_consumption_per_capita",
    "temporally_disaggregated_welfare",
    "welfare",
)


def model_outputs(model) -> dict:
    """The outputs a MOMA site returns: model.data without the welfare entries,
    which it does not compute (fix 7)."""
    return {key: value for key, value in model.data.items() if key not in WELFARE_KEYS}


def _name_keyed_rates(option, values) -> Optional[dict]:
    """A per-region option as a plain {macro region name: float}, or None."""
    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise ValueError(
            f"{option} must map macro-region names to values, got {type(values).__name__}"
        )
    rates = {}
    for name, value in values.items():
        if not isinstance(name, str):
            raise ValueError(f"{option}: region names must be strings, got {name!r}")
        rate = float(value)
        if not np.isfinite(rate) or rate <= -1.0:
            raise ValueError(f"{option}[{name!r}] = {value!r} is not a valid rate")
        rates[name] = rate
    return rates


def _by_region(option, values, macro_region_names) -> Optional[np.ndarray]:
    """The values of a name-keyed option in the order of macro_region_names. Every
    macro region must be named, and no other name may appear."""
    if values is None:
        return None
    if macro_region_names is None:
        raise ValueError(f"{option} is set per macro region: the region names are needed")
    names = [str(name) for name in macro_region_names]
    missing = [name for name in names if name not in values]
    unknown = sorted(set(values) - set(names))
    if missing or unknown:
        raise ValueError(
            f"{option}: missing macro regions {missing}, unknown names {unknown} "
            f"(the macro regions are {names})"
        )
    return np.array([values[name] for name in names], dtype=float)


class BorgSeedMode(str, Enum):
    """How the MOMA Borg runs (MSBorgMOEA, MMBorgMOEA) are seeded."""

    # v1.1.0: Borg seeds itself; the run seed only names files and folders.
    NONE = "none"
    # Every MPI rank is seeded with the run seed + its rank (run_optimization.py).
    SEED_PLUS_RANK = "seed_plus_rank"


class RbfParameterLayout(str, Enum):
    """How an agent's policy vector (centers, radii, weights in blocks) sets its RBF."""

    # v1.1.0: the vector goes to RBF.set_decision_vars, which reads centers and radii
    # interleaved, so they come from the wrong positions (known issue 2). Needed to
    # evaluate archives from runs before this fix.
    LEGACY = "legacy"
    # RBF.set_parameters: each lever is used as its name says.
    NAMED = "named"


@dataclass(frozen=True)
class MomaOptions:
    """Opt-in behavior changes for MOMA; every default is the v1.1.0 behavior."""

    # Fix 1: start-year emission control rate ("rescale": v1.1.0, "clip": per element)
    emission_control_start_mode: str = StartMode.RESCALE.value
    # Fix 1: annual growth limit ("legacy": v1.1.0, "capped": commit 7b7ba25)
    emission_control_growth_mode: str = GrowthMode.LEGACY.value
    # Fix 2: RBF parameter layout ("legacy": v1.1.0, "named": as the levers are named)
    rbf_parameter_layout: str = RbfParameterLayout.LEGACY.value
    # Fix 4: per-period utility of the regional welfare ("linear": v1.1.0,
    # "isoelastic": the elasticity of the welfare function, 1.45 for UTILITARIAN)
    regional_utility: str = RegionalUtility.LINEAR.value
    # Fix 5: Borg seeding ("none": v1.1.0, "seed_plus_rank": run seed + MPI rank)
    borg_seed_mode: str = BorgSeedMode.NONE.value
    # B1: pure rate of time preference per macro region, keyed by name (None: v1.1.0,
    # every region discounted with the welfare function's rate, 0.015)
    regional_time_preference: Optional[Mapping[str, float]] = None

    def __post_init__(self):
        StartMode(self.emission_control_start_mode)
        GrowthMode(self.emission_control_growth_mode)
        RbfParameterLayout(self.rbf_parameter_layout)
        RegionalUtility(self.regional_utility)
        BorgSeedMode(self.borg_seed_mode)
        object.__setattr__(
            self,
            "regional_time_preference",
            _name_keyed_rates("regional_time_preference", self.regional_time_preference),
        )

    @classmethod
    def from_dict(cls, values: Optional[Mapping[str, Any]]) -> "MomaOptions":
        """Options from a mapping; missing keys keep the v1.1.0 default."""
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown MOMA options: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "MomaOptions":
        """Options from the `moma_options` block of a MOMA config."""
        return cls.from_dict(config.get(CONFIG_KEY))

    def to_dict(self) -> dict:
        return asdict(self)

    def emission_control_constraint(
        self, emission_control_start_timestep: int
    ) -> EmissionControlConstraint:
        """The emission control constraint of the MOMA sites, with these options."""
        return EmissionControlConstraint(
            max_annual_growth_rate=MAX_ANNUAL_GROWTH_RATE,
            emission_control_start_timestep=emission_control_start_timestep,
            min_emission_control_rate=MIN_EMISSION_CONTROL_RATE,
            start_mode=self.emission_control_start_mode,
            growth_mode=self.emission_control_growth_mode,
        )

    def set_rbf_policy(self, rbf, decision_vars) -> None:
        """Set an agent's RBF from its policy vector.

        decision_vars holds the agent's centers, radii and weights one block after
        the other, in the order of the levers "center m i", "radii m i" and
        "weights m i", as all MOMA sites build it from the archives."""
        if RbfParameterLayout(self.rbf_parameter_layout) is RbfParameterLayout.LEGACY:
            rbf.set_decision_vars(decision_vars)
            return
        (n_centers,), (n_radii,), (n_weights,) = rbf.get_shape()
        values = np.asarray(decision_vars, dtype=float)
        if values.shape != (n_centers + n_radii + n_weights,):
            raise ValueError(
                f"expected {n_centers + n_radii + n_weights} policy values, got {values.shape}"
            )
        rbf.set_parameters(
            values[:n_centers],
            values[n_centers : n_centers + n_radii],
            values[n_centers + n_radii :],
        )


    def regional_welfare(
        self, welfare_function, macro_consumption_per_capita, macro_region_names=None
    ):
        """The welfare of each macro region (the MOMA objectives).

        macro_region_names: the names of the macro regions in the order of the first
        axis of macro_consumption_per_capita; needed when an option is set per region.
        """
        if self.regional_time_preference is None:
            return welfare_function.calculate_spatially_disaggregated_welfare(
                macro_consumption_per_capita, utility=self.regional_utility
            )
        return welfare_function.calculate_spatially_disaggregated_welfare(
            macro_consumption_per_capita,
            utility=self.regional_utility,
            regional_time_preference=self.regional_time_preference_rates(
                macro_region_names
            ),
        )

    def regional_time_preference_rates(self, macro_region_names) -> Optional[np.ndarray]:
        """The pure rate of time preference of each macro region, in the order of
        macro_region_names, or None when the option is not set."""
        return _by_region(
            "regional_time_preference", self.regional_time_preference, macro_region_names
        )

    def check_region_names(self, macro_region_names) -> None:
        """Raise if a per-region option misses a macro region or names an unknown one."""
        self.regional_time_preference_rates(macro_region_names)

    def borg_seed(self, run_seed) -> Optional[int]:
        """The seed to give the Borg algorithm, or None to keep Borg's own seeding."""
        if run_seed is None or BorgSeedMode(self.borg_seed_mode) is BorgSeedMode.NONE:
            return None
        return int(run_seed)
