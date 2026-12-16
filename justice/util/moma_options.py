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
from typing import Any, Mapping, Optional

from justice.util.emission_control_constraint import (
    EmissionControlConstraint,
    GrowthMode,
    StartMode,
)

CONFIG_KEY = "moma_options"

# The emission control limits of all MOMA sites (unchanged since v1.1.0).
MAX_ANNUAL_GROWTH_RATE = 0.04
MIN_EMISSION_CONTROL_RATE = 0.01


@dataclass(frozen=True)
class MomaOptions:
    """Opt-in behavior changes for MOMA; every default is the v1.1.0 behavior."""

    # Fix 1: start-year emission control rate ("rescale": v1.1.0, "clip": per element)
    emission_control_start_mode: str = StartMode.RESCALE.value
    # Fix 1: annual growth limit ("legacy": v1.1.0, "capped": commit 7b7ba25)
    emission_control_growth_mode: str = GrowthMode.LEGACY.value

    def __post_init__(self):
        StartMode(self.emission_control_start_mode)
        GrowthMode(self.emission_control_growth_mode)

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
