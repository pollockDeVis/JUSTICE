"""
This is a helper module that contains the emission control constraint function for the model.

Two rules are configurable. Both default to the behavior of JUSTICE v1.1.0, which the
Normative Uncertainty (NU) paper uses; the MOMA code paths opt in to the other rules
through `justice.util.moma_options.MomaOptions`.

- Start year (`start_mode`):
  - `"rescale"` (v1.1.0): one min-max over all regions and SOWs maps the outputs to
    [min_emission_control_rate, max_annual_growth_rate]. The lowest output always
    starts at the minimum and the highest at the maximum, so each region's start
    rate depends on the outputs of all other regions.
  - `"clip"`: each element is clipped to the same range on its own, so a region's
    start rate depends only on its own output.
- Later years (`growth_mode`):
  - `"legacy"` (v1.1.0): the rates change only in a year in which at least one
    region and SOW would increase by more than max_annual_growth_rate; in other
    years the previous rates are kept. Kept exactly as in v1.1.0, including that it
    writes into the array it is given.
  - `"capped"` (commit 7b7ba25): the new rates apply every year, with increases
    capped at max_annual_growth_rate.
  In both, a decrease is held at the previous rate unless allow_fallback is True.
"""

from enum import Enum

import numpy as np

SMALL_NUMBER = 1e-9


class StartMode(str, Enum):
    """How the start-year rates are derived from the policy outputs."""

    RESCALE = "rescale"  # v1.1.0
    CLIP = "clip"


class GrowthMode(str, Enum):
    """How the annual growth limit is applied after the start year."""

    LEGACY = "legacy"  # v1.1.0
    CAPPED = "capped"  # commit 7b7ba25


class EmissionControlConstraint:
    """
    A class that represents an emission control constraint.

    Attributes:
        max_annual_growth_rate (float): The maximum annual growth rate allowed.
        emission_control_start_timestep (int): The timestep at which emission control starts.
        min_emission_control_rate (float): The lowest start-year rate.
        start_mode (StartMode): The start-year rule (default: v1.1.0 rescaling).
        growth_mode (GrowthMode): The growth rule (default: v1.1.0 behavior).
        previous_emission_control_rate (ndarray): The previous emission control rate.

    Methods:
        constrain_emission_control_rate(emission_control_rate, timestep, allow_fallback=False):
            Constrains the emission control rate based on the given timestep and maximum growth rate.
    """

    def __init__(
        self,
        max_annual_growth_rate,
        emission_control_start_timestep,
        min_emission_control_rate=0.01,
        start_mode=StartMode.RESCALE,
        growth_mode=GrowthMode.LEGACY,
    ):
        self.max_annual_growth_rate = max_annual_growth_rate
        self.emission_control_start_timestep = emission_control_start_timestep
        self.previous_emission_control_rate = None
        self.constrained_emission_control_rate = None
        self.min_emission_control_rate = min_emission_control_rate
        self.start_mode = StartMode(start_mode)
        self.growth_mode = GrowthMode(growth_mode)

    def constrain_emission_control_rate(
        self, emission_control_rate, timestep, allow_fallback=False
    ):
        """
        Constrains the emission control rate based on the given timestep and maximum growth rate.

        Args:
            emission_control_rate (ndarray): The emission control rate.
            timestep (int): The current timestep.
            allow_fallback (bool, optional): Whether to allow fallback if growth rate is negative. Defaults to False.

        Returns:
            ndarray: The constrained emission control rate.
        """

        if timestep >= self.emission_control_start_timestep:

            # Check if emission_control_rate has any negative elements. If yes, set to zero
            if np.any(emission_control_rate < 0):
                mask_negative = emission_control_rate < 0
                emission_control_rate[mask_negative] = 0

            # Initialize the constrained_emission_control_rate
            if timestep == self.emission_control_start_timestep:
                if self.start_mode is StartMode.CLIP:
                    self.constrained_emission_control_rate = np.clip(
                        emission_control_rate,
                        self.min_emission_control_rate,
                        self.max_annual_growth_rate,
                    )
                else:
                    self._rescale_start_year(emission_control_rate)
            elif timestep > self.emission_control_start_timestep:
                if self.growth_mode is GrowthMode.CAPPED:
                    self._capped_growth(emission_control_rate, allow_fallback)
                else:
                    self._legacy_growth(emission_control_rate, allow_fallback)

            self.previous_emission_control_rate = self.constrained_emission_control_rate

        # Timesteps before the emission_control_start_timestep
        elif timestep < self.emission_control_start_timestep:
            # Initialize the constrained_emission_control_rate to zeros same as the emission_control_rate shape
            self.constrained_emission_control_rate = np.zeros_like(
                emission_control_rate
            )

        return self.constrained_emission_control_rate

    def _rescale_start_year(self, emission_control_rate):
        """v1.1.0: one min-max over all regions and SOWs into [min rate, max growth]."""
        global_min_ecr = np.min(emission_control_rate)
        global_max_ecr = np.max(emission_control_rate)
        global_range_ecr = global_max_ecr - global_min_ecr

        # Check if the range is smaller than 1e-16 # TODO Update this from the hardcoded value
        if global_range_ecr < 1e-16:
            # If the range is too small, set the emission_control_rate to a small value
            scaled_emission_control_rate = np.zeros_like(emission_control_rate)
        else:
            scaled_emission_control_rate = (
                emission_control_rate - global_min_ecr
            ) / global_range_ecr
        # Adjusting the feature range
        scaled_emission_control_rate = (
            scaled_emission_control_rate
            * (self.max_annual_growth_rate - self.min_emission_control_rate)
        ) + self.min_emission_control_rate

        # Setting the constrained_emission_control_rate to the scaled_emission_control_rate
        self.constrained_emission_control_rate = scaled_emission_control_rate

    def _legacy_growth(self, emission_control_rate, allow_fallback):
        """v1.1.0, unchanged: rates change only in a year where an increase hits the cap."""
        annual_growth_rate = emission_control_rate - self.previous_emission_control_rate

        if np.any(annual_growth_rate > self.max_annual_growth_rate):
            mask_high_growth = annual_growth_rate > self.max_annual_growth_rate
            emission_control_rate[mask_high_growth] = (
                self.previous_emission_control_rate[mask_high_growth]
                + self.max_annual_growth_rate
            )
            self.constrained_emission_control_rate = emission_control_rate

        if allow_fallback == False:  # noqa: E712 (kept as in v1.1.0)
            if np.any(annual_growth_rate < 0):
                mask_fallback = annual_growth_rate < 0
                self.constrained_emission_control_rate[mask_fallback] = (
                    self.previous_emission_control_rate[mask_fallback]
                )

    def _capped_growth(self, emission_control_rate, allow_fallback):
        """Commit 7b7ba25: apply the new rates every year, capping increases."""
        annual_growth_rate = emission_control_rate - self.previous_emission_control_rate

        # Work on a copy so the input is not modified.
        constrained_emission_control_rate = np.array(
            emission_control_rate, dtype=float, copy=True
        )
        mask_high_growth = annual_growth_rate > self.max_annual_growth_rate
        constrained_emission_control_rate[mask_high_growth] = (
            self.previous_emission_control_rate[mask_high_growth]
            + self.max_annual_growth_rate
        )

        # Mitigation cannot be reversed: hold rates that would decrease
        if not allow_fallback:
            mask_fallback = annual_growth_rate < 0
            constrained_emission_control_rate[mask_fallback] = (
                self.previous_emission_control_rate[mask_fallback]
            )

        self.constrained_emission_control_rate = constrained_emission_control_rate
