"""
This module calculate the welfare based on the different Disributive Justice Principles.
Derived from RICE50 model which is based on Berger et al. (2020).
* REFERENCES
* Berger, Loic, and Johannes Emmerling (2020): Welfare as Equity Equivalents, Journal of Economic Surveys 34, no. 4 (26 August 2020): 727-752. https://doi.org/10.1111/joes.12368.
"""

from enum import Enum
from typing import Any

import numpy as np

from justice.objectives.objective_functions import (
    calculate_gini_index_c1,
)

SMALL_NUMBER = 1e-6  # Small number to avoid division by zero or log of zero


class RegionalUtility(str, Enum):
    """The per-period utility of calculate_spatially_disaggregated_welfare."""

    LINEAR = "linear"  # v1.1.0: consumption per capita itself (elasticity 0)
    ISOELASTIC = (
        "isoelastic"  # utility_function with the elasticity of marginal utility
    )


# TODO: Need to change the name of this class to a more general name
class SocialWelfareFunction:
    """
    This class computes the welfare for the JUSTICE model.
    """

    def __init__(
        self,
        input_dataset,
        time_horizon,
        climate_ensembles,
        population,
        risk_aversion,
        elasticity_of_marginal_utility_of_consumption,
        pure_rate_of_social_time_preference,
        inequality_aversion,
        sufficiency_threshold,
        egality_strictness,
        limitarian_threshold_emissions,
        limitarian_start_year_of_remaining_budget,
    ):
        """
        This method initializes the Social Welfare Function class.
        """
        self.region_list = input_dataset.REGION_LIST

        self.timestep = time_horizon.timestep
        self.data_timestep = time_horizon.data_timestep
        self.data_time_horizon = time_horizon.data_time_horizon
        self.model_time_horizon = time_horizon.model_time_horizon
        self.time_horizon = time_horizon
        self.climate_ensembles = climate_ensembles
        self.risk_aversion = risk_aversion
        self.elasticity_of_marginal_utility_of_consumption = (
            elasticity_of_marginal_utility_of_consumption
        )
        self.pure_rate_of_social_time_preference = pure_rate_of_social_time_preference
        self.inequality_aversion = inequality_aversion
        self.sufficiency_threshold = sufficiency_threshold
        self.egality_strictness = egality_strictness
        self.limitarian_threshold_emissions = limitarian_threshold_emissions
        self.limitarian_start_year_of_remaining_budget = (
            limitarian_start_year_of_remaining_budget
        )

        # Population is exogenous. So we don't need the 1001 copies across the ensemble members. Hence we select the first ensemble member
        population = population[:, :, 0]
        # Calculate the total population for each timestep # Validated
        total_population = np.sum(population, axis=0)

        # Calculate the population ratio for each timestep # Validated
        self.population_ratio = population / total_population

    def calculate_welfare(self, consumption_per_capita, emissions=None, **kwargs):
        """
        This method calculates the welfare.
        """
        # Check if consumption_per_capita has negative values # FIXME Optimize this
        # consumption_per_capita = np.where(
        #     consumption_per_capita <= 0, SMALL_NUMBER, consumption_per_capita
        # )

        # Use np.maximum instead of np.where to be more efficient
        consumption_per_capita = np.maximum(consumption_per_capita, SMALL_NUMBER)

        # Aggregate the states dimension
        states_aggregated_consumption_per_capita = self.states_aggregator(
            consumption_per_capita,
            self.climate_ensembles,
            self.risk_aversion,
        )

        # Limitarian Threshold Check
        if self.limitarian_threshold_emissions > 0 and emissions is not None:
            global_emissions = np.sum(emissions, axis=0)
            cumulative_emissions = np.cumsum(global_emissions, axis=0)

            index_from_year = self.time_horizon.year_to_timestep(
                (self.limitarian_start_year_of_remaining_budget - self.timestep),
                timestep=self.timestep,
            )  # Remaining Budget from the beginning of the year. Hence we take the cumulative emissions from the previous year

            # Taking the ensemble mean of global cumulative emissions
            mean_global_cumulative_emissions = np.mean(cumulative_emissions, axis=1)
            emission_before_start_year = mean_global_cumulative_emissions[
                index_from_year
            ]
            updated_limitarian_threshold = (
                self.limitarian_threshold_emissions + emission_before_start_year
            )
            # Get the index when the global cumulative emissions exceed the updated limitarian threshold
            emission_limit_index = np.argmax(
                mean_global_cumulative_emissions > updated_limitarian_threshold
            )

            # For emission_limit_index onwards, the states_aggregated_consumption_per_capita should be the value of states_aggregated_consumption_per_capita[emission_limit_index - self.timestep] for all time steps
            # Get the slice of states_aggregated_consumption_per_capita from emission_limit_index - self.timestep
            states_aggregated_consumption_per_capita_before_limit = (
                states_aggregated_consumption_per_capita[  # Shape (regions,)
                    :, (emission_limit_index - self.timestep)
                ]
            )

            # Replicate the value of states_aggregated_consumption_per_capita_before_limit for the remaining timesteps in states_aggregated_consumption_per_capita which is of shape (regions, timesteps)
            states_aggregated_consumption_per_capita[:, emission_limit_index:] = (
                states_aggregated_consumption_per_capita_before_limit[:, None]
            )

        # Aggregate the Spatial Dimension
        spatially_aggregated_welfare = self.spatial_aggregator(
            states_aggregated_consumption_per_capita,
            self.population_ratio,
            self.elasticity_of_marginal_utility_of_consumption,
            self.inequality_aversion,
            self.egality_strictness,
            self.sufficiency_threshold,
            **kwargs,
        )

        # Aggregate the Temporal Dimension
        temporally_disaggregated_welfare, welfare = self.temporal_aggregator(
            data=spatially_aggregated_welfare,
            pure_rate_of_social_time_preference=self.pure_rate_of_social_time_preference,
            model_time_horizon=self.model_time_horizon,
            timestep=self.timestep,
        )

        return (
            states_aggregated_consumption_per_capita,
            spatially_aggregated_welfare,
            temporally_disaggregated_welfare,
            welfare,
        )

    def calculate_state_disaggregated_welfare(self, consumption_per_capita, **kwargs):
        """
        This method calculates the welfare.
        """
        # Use np.maximum instead of np.where to be more efficient
        consumption_per_capita = np.maximum(consumption_per_capita, SMALL_NUMBER)

        # Aggregate the states dimension
        # states_aggregated_consumption_per_capita = self.states_aggregator(
        #     consumption_per_capita,
        #     self.climate_ensembles,
        #     self.risk_aversion,
        # )

        # Aggregate the Spatial Dimension
        spatially_aggregated_welfare = self.spatial_aggregator(
            consumption_per_capita,
            self.population_ratio,
            self.elasticity_of_marginal_utility_of_consumption,
            self.inequality_aversion,
            self.egality_strictness,
            self.sufficiency_threshold,
            **kwargs,
        )

        # Aggregate the Temporal Dimension
        temporally_disaggregated_welfare, welfare = self.temporal_aggregator(
            data=spatially_aggregated_welfare,
            pure_rate_of_social_time_preference=self.pure_rate_of_social_time_preference,
            model_time_horizon=self.model_time_horizon,
            timestep=self.timestep,
        )

        return (
            spatially_aggregated_welfare,
            temporally_disaggregated_welfare,
            welfare,
        )

    def calculate_spatially_disaggregated_welfare(
        self,
        consumption_per_capita,
        utility=RegionalUtility.LINEAR,
        regional_time_preference=None,
        **kwargs,
    ):
        """
        This method calculates the welfare of each region: the discounted sum over
        time of (per-period utility - 1), with the states of the world aggregated
        first.

        utility "linear" (default, v1.1.0) uses the consumption per capita itself.
        "isoelastic" applies utility_function with this welfare function's
        elasticity of marginal utility of consumption, as calculate_welfare does
        for the global welfare; the result is then negative for elasticities above 1.

        regional_time_preference: None (default, v1.1.0) discounts every region with
        this welfare function's pure rate of time preference. Otherwise one rate per
        region, in the order of the first axis of consumption_per_capita; region r is
        discounted by 1 / (1 + rate_r) ** (timestep * i) in year index i.
        """
        if regional_time_preference is not None:
            return self._regionally_discounted_welfare(
                consumption_per_capita,
                RegionalUtility(utility),
                regional_time_preference,
            )
        utility = RegionalUtility(utility)
        # Use np.maximum instead of np.where to be more efficient
        consumption_per_capita = np.maximum(consumption_per_capita, SMALL_NUMBER)

        # Aggregate the states dimension
        states_aggregated_consumption_per_capita = self.states_aggregator(
            consumption_per_capita,
            self.climate_ensembles,
            self.risk_aversion,
        )

        # Get the discount rate array
        discount_rate = self.calculate_discount_rate(
            pure_rate_of_social_time_preference=self.pure_rate_of_social_time_preference,
            model_time_horizon=self.model_time_horizon,
            timestep=self.timestep,
        )

        # TODO: Change that -1 later
        # Calculate the welfare disaggregated temporally
        spatially_disaggregated_welfare = np.zeros_like(
            states_aggregated_consumption_per_capita
        )

        if utility is RegionalUtility.ISOELASTIC:
            per_period_utility = self.utility_function(
                states_aggregated_consumption_per_capita,
                self.elasticity_of_marginal_utility_of_consumption,
            )
        else:
            per_period_utility = states_aggregated_consumption_per_capita

        # Need to apply the discount rate over time dimension.
        spatially_disaggregated_welfare = (per_period_utility - 1) * discount_rate[
            None, :
        ]

        # Calculate the welfare by summing across the temporal axis
        spatially_disaggregated_welfare = np.sum(
            spatially_disaggregated_welfare,
            axis=1,
        )

        return spatially_disaggregated_welfare

    def _regionally_discounted_welfare(
        self, consumption_per_capita, utility, regional_time_preference
    ):
        """calculate_spatially_disaggregated_welfare with one pure rate of time
        preference per region (MOMA option regional_time_preference)."""
        rates = np.asarray(regional_time_preference, dtype=float)
        n_regions = np.shape(consumption_per_capita)[0]
        if rates.shape != (n_regions,):
            raise ValueError(
                f"expected one time preference rate per region ({n_regions}), "
                f"got shape {rates.shape}"
            )
        consumption_per_capita = np.maximum(consumption_per_capita, SMALL_NUMBER)
        states_aggregated_consumption_per_capita = self.states_aggregator(
            consumption_per_capita,
            self.climate_ensembles,
            self.risk_aversion,
        )
        discount_rate = self.calculate_regional_discount_rate(
            rates, self.model_time_horizon, self.timestep
        )
        if utility is RegionalUtility.ISOELASTIC:
            per_period_utility = self.utility_function(
                states_aggregated_consumption_per_capita,
                self.elasticity_of_marginal_utility_of_consumption,
            )
        else:
            per_period_utility = states_aggregated_consumption_per_capita
        return np.sum((per_period_utility - 1) * discount_rate, axis=1)

    def calculate_welfare_of_equivalent_consumption(
        self,
        equivalent_consumption,
        utility=RegionalUtility.LINEAR,
        regional_time_preference=None,
    ):
        """The welfare of each region from its equally distributed equivalent
        consumption per year (regions x years, the states of the world already
        aggregated): the discounted sum over time of (per-period utility - 1), as
        calculate_spatially_disaggregated_welfare (MOMA decile welfare)."""
        utility = RegionalUtility(utility)
        ede = np.maximum(np.asarray(equivalent_consumption, dtype=float), SMALL_NUMBER)
        if regional_time_preference is None:
            discount_rate = self.calculate_discount_rate(
                pure_rate_of_social_time_preference=self.pure_rate_of_social_time_preference,
                model_time_horizon=self.model_time_horizon,
                timestep=self.timestep,
            )[None, :]
        else:
            rates = np.asarray(regional_time_preference, dtype=float)
            if rates.shape != (ede.shape[0],):
                raise ValueError(
                    f"expected one time preference rate per region ({ede.shape[0]}), "
                    f"got shape {rates.shape}"
                )
            discount_rate = self.calculate_regional_discount_rate(
                rates, self.model_time_horizon, self.timestep
            )
        if utility is RegionalUtility.ISOELASTIC:
            per_period_utility = self.utility_function(
                ede, self.elasticity_of_marginal_utility_of_consumption
            )
        else:
            per_period_utility = ede
        return np.sum((per_period_utility - 1) * discount_rate, axis=1)

    @staticmethod
    def calculate_regional_discount_rate(rates, model_time_horizon, timestep):
        """Discount factors (regions x years): 1 / (1 + rate_r) ** (timestep * i), as
        calculate_discount_rate computes them for one rate."""
        timestep_list = np.arange(len(np.array(model_time_horizon)))
        return 1 / (
            np.power(
                (1 + np.asarray(rates, dtype=float))[:, None],
                (timestep * timestep_list)[None, :],
            )
        )

    def calculate_stepwise_welfare(self, consumption_per_capita, timestep):
        """
        This method calculates the welfare.
        """
        # New feature: consumption_per_capita is checked to have negative values
        # consumption_per_capita = np.where(
        #     consumption_per_capita < 0, SMALL_NUMBER, consumption_per_capita
        # )
        # Use np.maximum instead of np.where to be more efficient
        consumption_per_capita = np.maximum(consumption_per_capita, SMALL_NUMBER)
        # Aggregate the states dimension
        states_aggregated_consumption_per_capita = self.states_aggregator(
            consumption_per_capita,
            self.climate_ensembles,
            self.risk_aversion,
        )

        # Reward of individual agents - MARL
        # Applying declining marginal utility to states aggregated welfare
        stepwise_marl_reward = self.utility_function(
            states_aggregated_consumption_per_capita,
            self.elasticity_of_marginal_utility_of_consumption,
        )

        spatially_aggregated_welfare = self.spatial_aggregator(
            states_aggregated_consumption_per_capita,
            self.population_ratio[:, timestep],
            self.elasticity_of_marginal_utility_of_consumption,
            self.inequality_aversion,
            self.egality_strictness,
            self.sufficiency_threshold,
        )

        # No Temporal aggregation in Stepwise calculation

        return spatially_aggregated_welfare, stepwise_marl_reward

    @classmethod
    def utility_function(self, data, parameter):
        """
        This method calculates the isoelastic utility.
        """
        # Check if data has negative values
        data = np.maximum(data, SMALL_NUMBER)
        if parameter == 1:
            utility = np.log(data)
        else:
            utility = np.power(data, 1 - parameter) / (1 - parameter)
        return utility

    @classmethod
    def inverse_utility_function(self, data, parameter):
        """
        This method calculates the inverse utility.
        """
        if parameter == 1:
            utility = np.exp(data)
        else:
            utility = np.power((data * (1 - parameter)), 1 / (1 - parameter))
        return utility

    # TODO: Remove this method
    @classmethod
    def spatial_aggregator(
        self,
        data,
        population_ratio,
        elasticity_of_marginal_utility_of_consumption,
        inequality_aversion,
        egality_strictness,
        sufficiency_threshold,
        **kwargs,
    ):
        """
        This method calculates the spatial aggregator.
        According to Berger & Emmerling (2017), the social welfare function across a dimension is equal to
        the equity equivalent of consumption at the particular dimension
        The aggregated welfare can be calculated in the following steps:
        1. Transform consumption to utility
        2. Weigh the utility with respective weights & sum across the selected dimension
        3. Invert the utility to consumption for next dimension
        """
        # Check kwargs for welfare_loss flag
        if (
            "welfare_loss" in kwargs
        ):  # Sufficentarian threshold not to be applied on non-consumption related metric (doesn't make sense)
            welfare_loss = kwargs["welfare_loss"]
        else:
            # Adjust data with sufficiency threshold # Validated
            data = data - sufficiency_threshold

        # Calculate the consumption per capita raised to the power of 1 - inequality_aversion
        inequality_aversion_transformed_utility = self.utility_function(
            data, inequality_aversion
        )

        population_weighted_utility = np.zeros_like(
            inequality_aversion_transformed_utility
        )

        # Check if inequality_aversion_transformed_utility is a 1D, 2D or a 3D array
        if len(inequality_aversion_transformed_utility.shape) == 1:
            # Stepwise: population_ratio is 1D (regions,)
            population_weighted_utility = (
                population_ratio * inequality_aversion_transformed_utility
            )
        elif len(inequality_aversion_transformed_utility.shape) == 2:
            population_weighted_utility = (
                population_ratio * inequality_aversion_transformed_utility
            )
        elif len(inequality_aversion_transformed_utility.shape) == 3:
            # Calculate the population weighted consumption per capita
            population_weighted_utility = (
                population_ratio[:, :, None] * inequality_aversion_transformed_utility
            )

        # Aggregate Spatially
        weighted_sum_of_utility = np.sum(population_weighted_utility, axis=0)

        # Calculate the gini index of the data
        if egality_strictness != 0:
            gini = calculate_gini_index_c1(data)

            # Adjusted gini with egality strictness parameter #Transforming inequality_aversion_transformed_utility with gini here makes no difference
            gini = gini * egality_strictness
            # Equality-Prioritarianism by Peterson. (1 - g(w1, w2, ..., wn)) * F(w1, w2, ..., wn), where g is the gini index
            # and F is the prioritarian transformation
            # # Applying gini to spatially aggregated welfare
            # [Enflo] egalitarian measure should incorporate a measure of equality, multiplied or added to a measure of individual welfare
            weighted_sum_of_utility = weighted_sum_of_utility * (1 - gini)

        # Invert the utility to consumption
        inequality_aversion_inverted_utility = self.inverse_utility_function(
            weighted_sum_of_utility, inequality_aversion
        )

        # Applying declining marginal utility to spatially aggregated welfare # Adding gini improves the welfare here
        spatially_aggregated_welfare = self.utility_function(
            inequality_aversion_inverted_utility,
            elasticity_of_marginal_utility_of_consumption,
        )

        # returning disaggregated & aggregated version
        return spatially_aggregated_welfare

    # @classmethod
    def temporal_aggregator(
        self,
        data,
        pure_rate_of_social_time_preference,
        model_time_horizon,
        timestep,
    ):
        """
        This method calculates the temporal aggregator.
        """
        # Get the discount rate array
        discount_rate = self.calculate_discount_rate(
            pure_rate_of_social_time_preference=pure_rate_of_social_time_preference,
            model_time_horizon=model_time_horizon,
            timestep=timestep,
        )

        # TODO: Change that -1 later
        # Calculate the welfare disaggregated temporally
        temporally_disaggregated_welfare = np.zeros_like(data)
        # Check if data is 1D or 2D
        if len(data.shape) == 1:
            temporally_disaggregated_welfare = (data - 1) * discount_rate
        elif len(data.shape) == 2:
            # If data is 3D, we need to apply the discount rate across the first axis (regions)
            temporally_disaggregated_welfare = (data - 1) * discount_rate[:, None]

        # Calculate the welfare
        welfare = np.sum(
            temporally_disaggregated_welfare,
            axis=0,
        )

        return (
            # welfare_regional_temporal,
            temporally_disaggregated_welfare,
            # welfare_regional,
            welfare,
        )

    @classmethod
    def states_aggregator(self, data, climate_ensembles, risk_aversion):
        """
        This method calculates the states aggregator.
        According to Berger & Emmerling (2017), the social welfare function across a dimension is equal to
        the equity equivalent of consumption at the particular dimension
        The aggregated welfare can be calculated in the following steps:
        1. Transform consumption to utility
        2. Weigh the utility with respective weights & sum across the selected dimension
        3. Invert the utility to consumption for next dimension
        """

        # Transform the data according to the risk aversion
        risk_aversion_transformed_utility = self.utility_function(data, risk_aversion)

        # Weight the utility with the respective weight - probability of each states in this case.
        # Probability of each state is 1/climate_ensembles
        weighted_utility = risk_aversion_transformed_utility * (1 / climate_ensembles)

        # Sum the weighted utility across the states. Axis is 2 because data shape is (regions, timesteps, states)
        aggregated_utility = np.sum(weighted_utility, axis=-1)

        # Invert the utility
        risk_aversion_inverted_utility = self.inverse_utility_function(
            aggregated_utility, risk_aversion
        )

        return risk_aversion_inverted_utility

    def calculate_discount_rate(
        self, pure_rate_of_social_time_preference, model_time_horizon, timestep
    ):
        """
        This method calculates the discount rate.
        """

        # Time horizon
        timestep_list = np.arange(len(np.array(model_time_horizon)))
        # np.arange(0, len(model_time_horizon), timestep)

        # Calculate the discount rate
        discount_rate = 1 / (
            np.power(
                (1 + pure_rate_of_social_time_preference),
                (timestep * (timestep_list)),
            )
        )
        return discount_rate

    def calculate_discount_rate_v2(  # Tested. Generates more optimistic welfare values than the previous method
        self, pure_rate_of_social_time_preference, model_time_horizon
    ):
        """
        This method calculates the discount rate with a different mathematical formula
        discount_rate = e^(-pure_rate_of_social_time_preference * timestep_list)

        """

        # Time horizon
        timestep_list = np.arange(len(np.array(model_time_horizon)))

        # Vectorize the computation to get the discounted values
        discount_rate = np.exp(-pure_rate_of_social_time_preference * timestep_list)

        return discount_rate

    def __getattribute__(self, __name: str) -> Any:
        """
        This method returns the value of the attribute of the class.
        """
        return object.__getattribute__(self, __name)
