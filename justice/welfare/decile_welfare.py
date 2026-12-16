"""
Consumption by income decile within each region, and the equally distributed
equivalent consumption of a macro region over its regions and deciles.

After RICE50x `modules/mod_inequality.gms` (Emmerling, Andreoni and Tavoni 2024):
the deciles do not feed back into the economy; they are computed from the regional
gross output, damages and abatement cost after a run. For region n, year t, decile
d, with q the decile's income share:

    w_dam  = q^xi / sum_d q^xi             damages (xi: damage income elasticity)
    w_gain = q^xi_g / sum_d q^xi_g         negative damages, gains (xi_g)
    w_abat = q^omega / sum_d q^omega       abatement cost
    omega  = 3.3219 - 0.2334 ln(baseline GDP per capita, USD)   (Budolfson et al.)

    k    = consumption / net output          (1 - savings rate)
    G    = mean over SOWs of gross output * k
    Dpos = mean over SOWs of max(damage, 0) * k
    Dneg = mean over SOWs of max(-damage, 0) * k
    A    = mean over SOWs of abatement cost * k
    c    = 1e3 (G q - Dpos w_dam + Dneg w_gain - A w_abat) / (0.1 population)

c is in thousand USD per person, the unit of the model's consumption per capita.
Without a floor the deciles of a region sum to its consumption (the SOW mean).
The MOMA option regional_inequality_aversion uses this module (moma_options.py).
"""

from __future__ import annotations

import csv
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

N_DECILES = 10
DECILE_POPULATION_SHARE = 1.0 / N_DECILES
TO_THOUSAND_USD = 1e3  # as the model's consumption per capita: 1e3 * consumption / pop
TRILLION_PER_MILLION_IN_USD = 1e6  # GDP (trillion USD) / population (million) -> USD
BUDOLFSON_INTERCEPT = 3.3219
BUDOLFSON_SLOPE = 0.2334
BUDOLFSON = "budolfson"
SMALL_NUMBER = 1e-6  # as the welfare function: consumption is kept above it
MAX_REBALANCING_ROUNDS = 1000

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "input"
DEFAULT_SHARES_FILE = DATA_DIR / "decile_shares_ssp2_ed57.csv"


@dataclass(frozen=True)
class DecileSettings:
    """The choices of the decile computation (MOMA options of the same names)."""

    damage_income_elasticity: float
    damage_gain_income_elasticity: float
    abatement_income_elasticity: float | str = BUDOLFSON
    consumption_floor: float | None = None  # thousand USD per person; None: none
    floor_rebalancing: bool = False
    shares_path: str | None = None


# --------------------------------------------------------------------------------
# Shares and weights
# --------------------------------------------------------------------------------
def load_decile_shares(
    region_list: Sequence[str], years: Sequence[float], path: str | Path | None = None
) -> np.ndarray:
    """Decile income shares (regions x years x deciles) in the order of
    region_list: linear interpolation between the data years, the last data year
    held after it (and the first before it), each (region, year) divided by its
    sum. The file has the columns region, year, decile, share."""
    table: dict[tuple[str, int], dict[int, float]] = {}
    with Path(path or DEFAULT_SHARES_FILE).open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["region"].strip().lower(), int(row["year"]))
            table.setdefault(key, {})[int(row["decile"])] = float(row["share"])
    regions = {region for region, _ in table}
    missing = sorted(set(map(str, region_list)) - regions)
    if missing:
        raise ValueError(f"decile shares missing for regions {missing}")
    data_years = np.array(sorted({year for _, year in table}))
    model_years = np.asarray(years, dtype=float)
    shares = np.empty((len(region_list), len(model_years), N_DECILES))
    for i, region in enumerate(map(str, region_list)):
        values = np.empty((len(data_years), N_DECILES))
        for j, year in enumerate(data_years):
            cell = table.get((region, int(year)), {})
            if sorted(cell) != list(range(1, N_DECILES + 1)):
                raise ValueError(f"decile shares of {region} {year}: need deciles 1-10")
            values[j] = [cell[d] for d in range(1, N_DECILES + 1)]
        for d in range(N_DECILES):
            shares[i, :, d] = np.interp(model_years, data_years, values[:, d])
    return shares / shares.sum(axis=-1, keepdims=True)


def income_weights(shares: np.ndarray, elasticity: np.ndarray | float) -> np.ndarray:
    """Weights q^e / sum_d q^e over the last axis (the deciles)."""
    elasticity = np.asarray(elasticity, dtype=float)
    if elasticity.ndim:
        elasticity = elasticity[..., None]
    powered = np.power(shares, elasticity)
    return powered / powered.sum(axis=-1, keepdims=True)


def budolfson_elasticity(gdp_per_capita_usd: np.ndarray | float) -> np.ndarray:
    """Income elasticity of abatement cost: 3.3219 - 0.2334 ln(GDP per capita in
    USD) (Budolfson et al. 2021; RICE50x mod_inequality.gms)."""
    return BUDOLFSON_INTERCEPT - BUDOLFSON_SLOPE * np.log(gdp_per_capita_usd)


@dataclass(frozen=True)
class DecileWeights:
    """Shares and weights, regions x years x deciles."""

    shares: np.ndarray
    damage: np.ndarray
    gain: np.ndarray
    abatement: np.ndarray


def decile_weights(
    shares: np.ndarray, settings: DecileSettings, gdp_per_capita_usd: np.ndarray
) -> DecileWeights:
    if settings.abatement_income_elasticity == BUDOLFSON:
        omega = budolfson_elasticity(gdp_per_capita_usd)
    else:
        omega = float(settings.abatement_income_elasticity)
    return DecileWeights(
        shares=shares,
        damage=income_weights(shares, settings.damage_income_elasticity),
        gain=income_weights(shares, settings.damage_gain_income_elasticity),
        abatement=income_weights(shares, omega),
    )


_WEIGHTS_CACHE: weakref.WeakKeyDictionary[Any, dict] = weakref.WeakKeyDictionary()


def model_weights(model: Any, settings: DecileSettings) -> DecileWeights:
    """The weights for a JUSTICE model, computed once per economy and settings:
    shares on the model's years, and Budolfson's omega from the scenario's
    exogenous GDP over population (not the model's output)."""
    economy = model.economy
    key = (settings, len(economy.model_time_horizon))
    cache = _WEIGHTS_CACHE.setdefault(economy, {})
    if key not in cache:
        shares = load_decile_shares(
            economy.region_list, economy.model_time_horizon, settings.shares_path
        )
        gdp_per_capita = (
            TRILLION_PER_MILLION_IN_USD * economy.gdp_array / economy.population_array
        )
        cache[key] = decile_weights(shares, settings, gdp_per_capita)
    return cache[key]


# --------------------------------------------------------------------------------
# Decile consumption
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class DecileConsumption:
    """Decile consumption (regions x years x deciles, thousand USD per person)
    before the floor, after it, where it binds, and where a region gains."""

    raw: np.ndarray
    consumption: np.ndarray
    at_floor: np.ndarray
    gains: np.ndarray  # regions x years: the SOW mean of the negative damages > 0


def decile_consumption(
    data: Mapping[str, np.ndarray], population: np.ndarray, weights: DecileWeights
) -> np.ndarray:
    """c per region, year and decile from the model outputs (regions x years x SOWs)
    and the population (regions x years), before any floor."""
    parts = _sow_means(data)
    gross, damage, gain, abatement = (
        parts[key][..., None] for key in ("gross", "damage", "gain", "abatement")
    )
    income = (
        gross * weights.shares
        - damage * weights.damage
        + gain * weights.gain
        - abatement * weights.abatement
    )
    return TO_THOUSAND_USD * income / (DECILE_POPULATION_SHARE * population[..., None])


def _sow_means(data: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    k = data["consumption"] / data["net_economic_output"]
    damage = data["economic_damage"]
    return {
        "gross": np.mean(data["gross_economic_output"] * k, axis=-1),
        "damage": np.mean(np.maximum(damage, 0.0) * k, axis=-1),
        "gain": np.mean(np.maximum(-damage, 0.0) * k, axis=-1),
        "abatement": np.mean(data["abatement_cost"] * k, axis=-1),
    }


def rebalance_to_floor(consumption: np.ndarray, floor: float) -> np.ndarray:
    """RICE50x's rebalancing loop (mod_inequality.gms, lines 316 to 322), on each
    (region, year): raise every decile below the floor to it, take the amount added
    from all ten deciles in equal parts, and repeat. The total of each (region,
    year) is kept. Where the mean is below the floor no redistribution can lift
    every decile to it; those cells get the mean in every decile (and the floor,
    applied after this, then lifts them all to the floor)."""
    c = np.array(consumption, dtype=float, copy=True)
    mean = c.mean(axis=-1, keepdims=True)
    infeasible = np.broadcast_to(mean <= floor, c.shape)
    for _ in range(MAX_REBALANCING_ROUNDS):
        deficit = np.maximum(floor - c, 0.0)
        deficit[infeasible] = 0.0
        added = deficit.sum(axis=-1, keepdims=True)
        if not np.any(added > floor * 1e-12):
            break
        c = c + deficit - added / N_DECILES
    else:
        raise RuntimeError("the floor rebalancing did not converge")
    return np.where(infeasible, mean, c)


def apply_floor(
    consumption: np.ndarray, floor: float | None, rebalancing: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The decile consumption after the floor, and where the floor binds before it
    is applied. Without a floor, consumption is only kept above SMALL_NUMBER."""
    if floor is None:
        return np.maximum(consumption, SMALL_NUMBER), np.zeros(consumption.shape, bool)
    at_floor = consumption < floor
    floored = rebalance_to_floor(consumption, floor) if rebalancing else consumption
    return np.maximum(floored, floor), at_floor


def model_decile_consumption(model: Any, settings: DecileSettings) -> DecileConsumption:
    """Decile consumption of a JUSTICE model after a run."""
    weights = model_weights(model, settings)
    population = model.economy.population_array
    raw = decile_consumption(model.data, population, weights)
    consumption, at_floor = apply_floor(
        raw, settings.consumption_floor, settings.floor_rebalancing
    )
    gains = _sow_means(model.data)["gain"] > 0
    return DecileConsumption(
        raw=raw, consumption=consumption, at_floor=at_floor, gains=gains
    )


# --------------------------------------------------------------------------------
# Equally distributed equivalent consumption of a macro region
# --------------------------------------------------------------------------------
def equally_distributed_equivalent(
    consumption: np.ndarray,
    population: np.ndarray,
    region_to_macro: np.ndarray,
    macro_index: int,
    inequality_aversion: float,
) -> np.ndarray:
    """EDE(r, t) = [sum over n in r, d of (0.1 pop(n,t) / pop(r,t)) c^(1-a)]^(1/(1-a))
    (the log form for a = 1), per year."""
    members = np.flatnonzero(np.asarray(region_to_macro) == macro_index)
    c = consumption[members]  # regions x years x deciles
    share = (
        DECILE_POPULATION_SHARE * population[members] / population[members].sum(axis=0)
    )
    share = np.broadcast_to(share[..., None], c.shape)
    a = float(inequality_aversion)
    if np.isclose(a, 1.0):
        return np.exp(np.sum(share * np.log(c), axis=(0, 2)))
    return np.power(np.sum(share * np.power(c, 1.0 - a), axis=(0, 2)), 1.0 / (1.0 - a))
