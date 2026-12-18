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
from typing import Any, Mapping, Optional, Union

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


def _name_keyed_aversions(option, values) -> Optional[dict]:
    """A per-region inequality aversion as {macro region name: float >= 0}, or None."""
    aversions = _name_keyed_rates(option, values)
    if aversions is not None:
        for name, value in aversions.items():
            if value < 0:
                raise ValueError(f"{option}[{name!r}] = {value!r} must be >= 0")
    return aversions


# B5: the options of the decile welfare that have no default: a run that uses the
# decile welfare must set each of them in its config.
DECILE_OPTIONS_WITHOUT_DEFAULT = (
    "damage_income_elasticity",
    "damage_gain_income_elasticity",
    "decile_floor_rebalancing",
)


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


class BorgPreseed(str, Enum):
    """The policy Borg's islands start from, in the initial population."""

    # "full_abatement": every region asks for the highest abatement the RBF can give
    # (centers in the middle of their range, every radius and weight at its upper
    # bound). The rest of the initial set is random, as without a preseed.
    FULL_ABATEMENT = "full_abatement"


class ModelReset(str, Enum):
    """How the MOMA sites reset the JUSTICE model before each evaluation."""

    # v1.1.0: FaIR's carbon-cycle state is reloaded from a stored file, which
    # differs slightly from the state of a new model, so the first evaluation of a
    # new model differs from the later ones.
    LEGACY = "legacy"
    # The state the model had when it was built is restored: every evaluation
    # equals the first evaluation of a new model.
    INITIAL_STATE = "initial_state"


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
    # Fix 9: model reset before each evaluation ("legacy": v1.1.0, the climate
    # state from a file; "initial_state": the state of the model when it was built)
    model_reset: str = ModelReset.LEGACY.value
    # B1: pure rate of time preference per macro region, keyed by name (None: v1.1.0,
    # every region discounted with the welfare function's rate, 0.015)
    regional_time_preference: Optional[Mapping[str, float]] = None
    # B5: inequality aversion over the income deciles within each macro region,
    # keyed by name (None: v1.1.0, the macro mean consumption per capita; a region
    # with 0 keeps that path too). With a positive value the options below apply;
    # the three in DECILE_OPTIONS_WITHOUT_DEFAULT must then be set.
    regional_inequality_aversion: Optional[Mapping[str, float]] = None
    decile_shares_path: Optional[str] = None  # None: data/input/decile_shares_ssp2_ed57.csv
    damage_income_elasticity: Optional[float] = None  # xi: damages by decile
    damage_gain_income_elasticity: Optional[float] = None  # negative damages (gains)
    abatement_income_elasticity: Union[str, float] = "budolfson"  # or a number
    decile_consumption_floor: Optional[float] = 0.2733  # thousand USD; None: no floor
    decile_floor_rebalancing: Optional[bool] = None  # RICE50x's rebalancing loop
    # Upper bound of the RBF radii in the optimization (1.0: v1.1.0; the lower bound
    # is unchanged). Measured 2026-12-18 on g0 settings: a policy asking for full
    # abatement with every radius at 1 reaches only 0.80 to 0.84 abatement and
    # fraction_above_threshold 0.48 (g0's front edge was 0.50); with radii up to 2
    # it reaches 0.38, up to 5 and 10 it reaches 0.30, the physical best under the
    # 0.04-per-year ramp. Normalized weights make the output a weighted average of
    # the Gaussians, near 1 only where all are near their peak; with three scaled
    # inputs moving over their range, radii of at most 1 cannot hold that.
    rbf_radius_max: float = 1.0
    # Borg preseed (2026-12-18): None starts every island from random policies, as
    # before; "full_abatement" puts one full-abatement policy into each island's
    # initial population (see docs/moma_options.md).
    borg_preseed: Optional[str] = None
    # Joint runs (pilot and joint seeds) that start preseeded: those whose game seed
    # is in this list (None: all). Single-agent runs are always preseeded when
    # borg_preseed is set. The pilot uses the game's first seed.
    borg_preseed_seeds: Optional[list] = None

    def __post_init__(self):
        StartMode(self.emission_control_start_mode)
        GrowthMode(self.emission_control_growth_mode)
        RbfParameterLayout(self.rbf_parameter_layout)
        RegionalUtility(self.regional_utility)
        BorgSeedMode(self.borg_seed_mode)
        ModelReset(self.model_reset)
        if self.borg_preseed is not None:
            BorgPreseed(self.borg_preseed)
        if self.borg_preseed_seeds is not None:
            seeds = self.borg_preseed_seeds
            if isinstance(seeds, (str, bytes)) or not hasattr(seeds, "__iter__"):
                raise ValueError("borg_preseed_seeds must be a list of ints")
            checked = []
            for value in seeds:
                if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                    raise ValueError(
                        f"borg_preseed_seeds must hold ints, got {value!r}"
                    )
                checked.append(int(value))
            object.__setattr__(self, "borg_preseed_seeds", checked)
        object.__setattr__(
            self,
            "regional_time_preference",
            _name_keyed_rates("regional_time_preference", self.regional_time_preference),
        )
        object.__setattr__(
            self,
            "regional_inequality_aversion",
            _name_keyed_aversions(
                "regional_inequality_aversion", self.regional_inequality_aversion
            ),
        )
        radius_max = float(self.rbf_radius_max)
        if not np.isfinite(radius_max) or radius_max <= 0:
            raise ValueError(f"rbf_radius_max = {self.rbf_radius_max!r} must be > 0")
        self._check_decile_options()

    def _check_decile_options(self) -> None:
        for name in ["damage_income_elasticity", "damage_gain_income_elasticity"]:
            value = getattr(self, name)
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f"{name} = {value!r} is not a number")
        abatement = self.abatement_income_elasticity
        if isinstance(abatement, str):
            if abatement != "budolfson":
                raise ValueError(
                    f'abatement_income_elasticity must be "budolfson" or a number, '
                    f"got {abatement!r}"
                )
        elif not np.isfinite(float(abatement)):
            raise ValueError(f"abatement_income_elasticity = {abatement!r}")
        floor = self.decile_consumption_floor
        if floor is not None and not float(floor) > 0:
            raise ValueError(f"decile_consumption_floor = {floor!r} must be > 0 or null")
        if self.decile_floor_rebalancing not in (None, True, False):
            raise ValueError("decile_floor_rebalancing must be true or false")
        if self.uses_deciles:
            missing = [
                name for name in DECILE_OPTIONS_WITHOUT_DEFAULT
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(
                    f"regional_inequality_aversion is set: set {missing} too "
                    "(these options have no default)"
                )

    @property
    def uses_deciles(self) -> bool:
        """True if some macro region has a positive inequality aversion."""
        aversion = self.regional_inequality_aversion
        return aversion is not None and any(v > 0 for v in aversion.values())

    def decile_settings(self):
        """The settings of justice/welfare/decile_welfare.py from these options."""
        from justice.welfare.decile_welfare import DecileSettings

        return DecileSettings(
            damage_income_elasticity=float(self.damage_income_elasticity),
            damage_gain_income_elasticity=float(self.damage_gain_income_elasticity),
            abatement_income_elasticity=self.abatement_income_elasticity,
            consumption_floor=(
                None
                if self.decile_consumption_floor is None
                else float(self.decile_consumption_floor)
            ),
            floor_rebalancing=bool(self.decile_floor_rebalancing),
            shares_path=self.decile_shares_path,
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
        self,
        welfare_function,
        macro_consumption_per_capita,
        macro_region_names=None,
        model=None,
        region_to_macro=None,
    ):
        """The welfare of each macro region (the MOMA objectives).

        macro_region_names: the names of the macro regions in the order of the first
        axis of macro_consumption_per_capita; needed when an option is set per region.
        model, region_to_macro: the JUSTICE model after the run and the macro region
        of each of its regions; needed for the decile welfare (B5).
        """
        if self.regional_time_preference is None:
            welfare = welfare_function.calculate_spatially_disaggregated_welfare(
                macro_consumption_per_capita, utility=self.regional_utility
            )
        else:
            welfare = welfare_function.calculate_spatially_disaggregated_welfare(
                macro_consumption_per_capita,
                utility=self.regional_utility,
                regional_time_preference=self.regional_time_preference_rates(
                    macro_region_names
                ),
            )
        if not self.uses_deciles:
            return welfare
        return self._with_decile_welfare(
            welfare, welfare_function, macro_region_names, model, region_to_macro
        )

    def _with_decile_welfare(
        self, welfare, welfare_function, macro_region_names, model, region_to_macro
    ):
        """welfare with the regions of positive inequality aversion replaced by
        their welfare over income deciles (justice/welfare/decile_welfare.py)."""
        from justice.welfare import decile_welfare

        if model is None or region_to_macro is None:
            raise ValueError(
                "the decile welfare needs the model and region_to_macro at this site"
            )
        if welfare_function.risk_aversion != 0:
            raise ValueError("the decile welfare takes the mean over SOWs: risk aversion 0")
        aversion = _by_region(
            "regional_inequality_aversion",
            self.regional_inequality_aversion,
            macro_region_names,
        )
        regions = [int(r) for r in np.flatnonzero(aversion > 0)]
        deciles = decile_welfare.model_decile_consumption(model, self.decile_settings())
        population = model.economy.population_array
        ede = np.stack([
            decile_welfare.equally_distributed_equivalent(
                deciles.consumption, population, region_to_macro, r, aversion[r]
            )
            for r in regions
        ])
        rates = self.regional_time_preference_rates(macro_region_names)
        values = welfare_function.calculate_welfare_of_equivalent_consumption(
            ede,
            utility=self.regional_utility,
            regional_time_preference=None if rates is None else rates[regions],
        )
        welfare = np.array(welfare, dtype=float, copy=True)
        welfare[regions] = values
        return welfare

    def regional_time_preference_rates(self, macro_region_names) -> Optional[np.ndarray]:
        """The pure rate of time preference of each macro region, in the order of
        macro_region_names, or None when the option is not set."""
        return _by_region(
            "regional_time_preference", self.regional_time_preference, macro_region_names
        )

    def check_region_names(self, macro_region_names) -> None:
        """Raise if a per-region option misses a macro region or names an unknown one."""
        self.regional_time_preference_rates(macro_region_names)
        _by_region(
            "regional_inequality_aversion",
            self.regional_inequality_aversion,
            macro_region_names,
        )

    def reset_model(self, model) -> None:
        """Reset the JUSTICE model before an evaluation, as model_reset says."""
        model.reset(
            initial_state=ModelReset(self.model_reset) is ModelReset.INITIAL_STATE
        )

    def preseeds_run(self, run_seed, single_agent: bool = False) -> bool:
        """Whether a run starts from the preseeded initial population: never without
        borg_preseed; single-agent runs always; joint runs if their game seed is in
        borg_preseed_seeds (None: all)."""
        if self.borg_preseed is None:
            return False
        if single_agent or self.borg_preseed_seeds is None:
            return True
        return run_seed is not None and int(run_seed) in self.borg_preseed_seeds

    def borg_seed(self, run_seed) -> Optional[int]:
        """The seed to give the Borg algorithm, or None to keep Borg's own seeding."""
        if run_seed is None or BorgSeedMode(self.borg_seed_mode) is BorgSeedMode.NONE:
            return None
        return int(run_seed)
