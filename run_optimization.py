"""
Orchestrates a multi-objective optimization of the JUSTICE model using Borg.
- Builds the EMA Model (constants, levers, outcomes).
- Registers the model wrapper with the Borg adapter (direct evaluation).
- Defines MPI (MS/MM) subclasses that only tweak Borg’s library/settings.
- Drives EMA’s optimize(...) with convergence metrics (rank 0 only).
"""

import datetime
import json
import os
import random
import pandas as pd
import warnings
from pathlib import Path
from typing import Optional
from justice.util.regional_configuration import build_macro_region_mapping
from solvers.emodps.rbf import RBF
import numpy as np
from ema_workbench import (
    Model,
    Policy,
    RealParameter,
    ScalarOutcome,
    CategoricalParameter,
    ema_logging,
    MultiprocessingEvaluator,
    SequentialEvaluator,
    MPIEvaluator,
    Constant,
    Scenario,
    perform_experiments,
)
from ema_workbench.em_framework.optimization import (
    ArchiveLogger,
    EpsilonProgress,
    EpsNSGAII,
)

from justice.util.moma_options import BorgPreseed, MomaOptions
from justice.util.EMA_model_wrapper import (
    model_wrapper_emodps,
    model_wrapper_momadps,
    model_wrapper_momadps_single_agent,
)
from justice.util.data_loader import DataLoader
from justice.util.enumerations import (
    Abatement,
    DamageFunction,
    Economy,
    Evaluator,
    Optimizer,
    WelfareFunction,
)
from justice.util.model_time import TimeHorizon

from solvers.moea.borg_platypus_adapter import (
    BorgMOEA,
    set_ema_context,
    _ArchiveView,
    _AlgorithmStub,
    _create_intermediate_archives,
    objective_signs_from_outcomes,
)
from platypus import Solution

SMALL_NUMBER = 1e-9
warnings.filterwarnings("ignore")

_dir = os.path.dirname(os.path.abspath(__file__))


def _mpi_rank() -> int:
    """Determine MPI/Slurm rank if present, else 0."""
    for key in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID", "MPI_RANK"):
        val = os.environ.get(key)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return 0


def _mpi_size() -> Optional[int]:
    """Number of MPI/Slurm ranks if known, else None."""
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "SLURM_NTASKS", "MPI_SIZE"):
        val = os.environ.get(key)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    return None


BORG_SEEDS_FILE = "borg_seeds.json"


def _seed_borg_for_rank(base_seed: int, runtime_dir: Optional[str]) -> int:
    """Seed this rank's Borg library with base_seed + MPI rank.

    Every rank seeds its own copy of the parallel library, so the islands differ
    and a run with the same seed and rank layout is reproducible. Called after
    Configuration.startMPI and right before solveMPI, so the MPI startup cannot
    overwrite it. Rank 0 records the seeds in runtime_dir/borg_seeds.json."""
    from solvers.moea.borg import Configuration

    rank = _mpi_rank()
    rank_seed = int(base_seed) + rank
    Configuration.seed(rank_seed)
    if rank == 0 and runtime_dir:
        size = _mpi_size()
        record = {
            "base_seed": int(base_seed),
            "rule": "base_seed + MPI rank",
            "n_ranks": size,
            "seeds": None if size is None else [int(base_seed) + r for r in range(size)],
        }
        with open(os.path.join(runtime_dir, BORG_SEEDS_FILE), "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
    return rank_seed


def _preseed_policy(levers, kind: str) -> dict:
    """The decision vector Borg's islands are preseeded with, and the bounds of the
    levers it comes from (the lever list the optimization uses, so the order is
    right). "full_abatement": every region's centers at the middle of their bounds,
    every radius and weight at its upper bound (weights are normalized anyway)."""
    if BorgPreseed(kind) is not BorgPreseed.FULL_ABATEMENT:  # pragma: no cover
        raise ValueError(f"Unknown borg_preseed {kind!r}")
    lows = np.array([float(lever.lower_bound) for lever in levers])
    highs = np.array([float(lever.upper_bound) for lever in levers])
    vector = highs.copy()
    for i, lever in enumerate(levers):
        if lever.name.startswith("center"):
            vector[i] = 0.5 * (lows[i] + highs[i])
        elif not lever.name.startswith(("radii", "weights")):
            raise ValueError(f"Unexpected lever {lever.name!r} for borg_preseed")
    return {"vector": vector.tolist(), "lows": lows.tolist(), "highs": highs.tolist()}


def _initial_population(
    preseed: dict, capacity: int, rank_seed: Optional[int]
) -> list:
    """The complete initial set of one island: 2 x capacity solutions, the preseed
    policy first and the rest drawn uniformly within the bounds, with an RNG seeded
    from this rank's Borg seed (None: fresh entropy), so ranks draw different sets."""
    rng = np.random.default_rng(rank_seed)
    lows = np.asarray(preseed["lows"], dtype=float)
    highs = np.asarray(preseed["highs"], dtype=float)
    count = 2 * int(capacity)
    population = [list(preseed["vector"])]
    population.extend(rng.uniform(lows, highs).tolist() for _ in range(count - 1))
    return population


def _preseed_borg(borg, preseed: Optional[dict], capacity: Optional[int], base_seed):
    """Give the Borg library its initial population (on every rank; workers ignore
    it). Call after Configuration.startMPI and the rank seeding, before solveMPI."""
    if preseed is None:
        return
    rank_seed = None if base_seed is None else int(base_seed) + _mpi_rank()
    # Borg's queue is a stack (the last solution pushed is evaluated first): the
    # list goes in reversed, so the seed policy is the first one evaluated
    population = _initial_population(
        preseed, capacity or DEFAULT_BORG_CAPACITY, rank_seed
    )
    borg.setInitialPopulation(population[::-1])


DEFAULT_BORG_CAPACITY = 100


def _borg_algorithm_kwargs(
    algorithm_class,
    moma_options: MomaOptions,
    seed,
    max_time_hours: Optional[float] = None,
    output_frequency: Optional[int] = None,
    log_evaluations: bool = False,
    levers=None,
    single_agent: bool = False,
) -> dict:
    """Extra optimize() arguments for a MOMA run with the parallel Borg: the Borg seed
    (if opted in), the wall-clock limit, the snapshot interval and the evaluation log.
    Settings left at None (or False) are not passed, so the Borg call is the v1.1.0
    one; other optimizers get none of them."""
    if algorithm_class not in (MSBorgMOEA, MMBorgMOEA):
        return {}
    kwargs = {}
    borg_seed = moma_options.borg_seed(seed)
    if borg_seed is not None:
        kwargs["seed"] = borg_seed
    if max_time_hours is not None:
        kwargs["max_time_hours"] = float(max_time_hours)
    if output_frequency is not None:
        kwargs["output_frequency"] = int(output_frequency)
    if log_evaluations:
        kwargs["log_evaluations"] = True
    if moma_options.preseeds_run(seed, single_agent):
        if levers is None:
            raise ValueError("borg_preseed needs the lever list")
        kwargs["preseed"] = _preseed_policy(levers, moma_options.borg_preseed)
    return kwargs


EVALUATIONS_DIR = "evaluations"


def _mm_island(rank: int, size: Optional[int], islands: int) -> int:
    """The island of an MPI rank in the multi-master Borg (-1: the controller),
    as BORG_Algorithm_ms_run in borgmm.c assigns them."""
    if islands <= 1 or size is None:
        return 0
    if rank == 0:
        return -1
    island = (rank - 1) // ((size - 1) // islands)
    return rank % islands if island >= islands else island


def _logging_callback(callback, runtime_dir: str, islands: int):
    """Wrap a Borg callback so that every evaluation is logged on the rank that
    runs it: one line per evaluation, the start time (seconds since the epoch)
    followed by the decision variables as Borg passed them. The file is
    <runtime_dir>/evaluations/island_<i>_rank_<r>.txt; sorting an island's lines by
    time gives the order in which its master sent the solutions, so the first
    population-size lines are its initial population (the seeding check)."""
    import time

    rank = _mpi_rank()
    island = _mm_island(rank, _mpi_size(), islands)
    path = os.path.join(
        runtime_dir, EVALUATIONS_DIR, f"island_{island}_rank_{rank}.txt"
    )
    state = {"file": None}

    def cb(*x):
        if state["file"] is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            state["file"] = open(path, "a", buffering=1, encoding="utf-8")
        state["file"].write(
            " ".join([repr(time.time())] + [repr(float(v)) for v in x]) + "\n"
        )
        return callback(*x)

    return cb


def _set_output_frequency(configuration, output_frequency: int) -> bool:
    """Ask the loaded Borg library to write a runtime snapshot every
    output_frequency evaluations (Borg's default is 100). The symbol may be missing
    from a library; then the default stays and False is returned."""
    from ctypes import c_int

    setter = getattr(configuration.libborg, "BORG_Algorithm_output_frequency", None)
    if setter is None:
        if _mpi_rank() == 0:
            print(
                "[Borg] BORG_Algorithm_output_frequency is not exported by the "
                "library; the snapshot interval stays at Borg's default (100)",
                flush=True,
            )
        return False
    setter(c_int(int(output_frequency)))
    return True


def _solve_mpi(borg, configuration, islands, max_evaluations, runtime, settings):
    """borg.solveMPI with the optional settings of a MOMA run. Without them the call
    is the v1.1.0 one (islands, maxEvaluations, runtime)."""
    solve_kwargs = {
        "islands": islands,
        "maxEvaluations": int(max_evaluations),
        "runtime": runtime,
    }
    if settings.get("max_time_hours") is not None:
        solve_kwargs["maxTime"] = float(settings["max_time_hours"])
    if settings.get("output_frequency") is not None:
        _set_output_frequency(configuration, settings["output_frequency"])
    return borg.solveMPI(**solve_kwargs)


class MSBorgMOEA(BorgMOEA):
    """Master–Slave Borg (islands = 1)."""

    def __init__(
        self,
        problem,
        epsilons,
        population_size=None,
        seed=None,
        max_time_hours=None,
        output_frequency=None,
        log_evaluations=False,
        preseed=None,
        **kwargs,
    ):
        # seed: None keeps Borg's own seeding (v1.1.0); otherwise every rank is
        # seeded with seed + MPI rank (see _seed_borg_for_rank)
        self.borg_seed = seed
        # wall-clock limit in hours, snapshot interval, evaluation log (None, None,
        # False: the v1.1.0 call; see _solve_mpi and _logging_callback)
        self.borg_settings = {
            "max_time_hours": max_time_hours,
            "output_frequency": output_frequency,
        }
        self.log_evaluations = bool(log_evaluations)
        # initial population with a preseed policy (None: Borg's random start)
        self.borg_preseed = preseed
        self.borg_capacity = population_size
        super().__init__(
            problem,
            epsilons,
            population_size=population_size,
            # borg_library_path="./libborgms.so",  # NOTE: For mac, use "./libborg.dylib", for linux use "./libborgms.so"
            borg_library_path=os.path.join(_dir, "solvers", "moea", "libborgms.so"),
            solve_settings={},
            seed=None,  # the serial seeding of BorgMOEA does not apply to MPI runs
            direct_evaluation=True,  # use the evaluation function registered in context
            **kwargs,
        )

    def run(self, max_evaluations: int):
        """Run Borg in master–slave MPI mode (islands = 1)."""
        from solvers.moea.borg import Borg, Configuration

        if self.borg_library_path:
            Configuration.setBorgLibrary(self.borg_library_path)

        nvars = self.problem.nvars
        nobjs = self.problem.nobjs
        nconstr = getattr(self.problem, "nconstr", 0)
        callback = self._make_callback()
        runtime_dir = os.environ.get("BORG_RUNTIME_DIR")
        if self.log_evaluations:
            callback = _logging_callback(callback, runtime_dir or ".", islands=1)
        borg = Borg(nvars, nobjs, nconstr, callback)

        self._set_bounds(borg)
        borg.setEpsilons(*self.epsilons)

        if _mpi_rank() == 0:
            print(f"[MSBorgMOEA] epsilons = {self.epsilons}", flush=True)

        try:
            Configuration.startMPI()
            if self.borg_seed is not None:
                _seed_borg_for_rank(self.borg_seed, runtime_dir)
            _preseed_borg(borg, self.borg_preseed, self.borg_capacity, self.borg_seed)
            borg_result = _solve_mpi(
                borg,
                Configuration,
                islands=1,
                max_evaluations=max_evaluations,
                runtime=b"ms.runtime",
                settings=self.borg_settings,
            )
        finally:
            Configuration.stopMPI()

        self.result = []
        if borg_result is not None:
            for s_borg in borg_result:
                sol = Solution(self.problem)
                sol.variables = list(s_borg.getVariables())
                sol.objectives = self._to_natural(s_borg.getObjectives())
                if nconstr:
                    sol.constraints = list(s_borg.getConstraints())
                self.result.append(sol)
            self.nfe = int(max_evaluations)
        else:
            self.nfe = 0

        # Update stub
        self.archive = _ArchiveView(self.result, improvements=len(self.result))
        self.algorithm = _AlgorithmStub(self.archive)

    def step(self):
        return


class MMBorgMOEA(BorgMOEA):
    """Multi-Master Borg (requires islands*(workers+1)+1 MPI ranks)."""

    def __init__(
        self,
        problem,
        epsilons,
        population_size=None,
        seed=None,
        max_time_hours=None,
        output_frequency=None,
        log_evaluations=False,
        preseed=None,
        **kwargs,
    ):
        islands = int(os.environ.get("BORG_ISLANDS", "2"))
        # seed: None keeps Borg's own seeding (v1.1.0); otherwise every rank is
        # seeded with seed + MPI rank (see _seed_borg_for_rank)
        self.borg_seed = seed
        # wall-clock limit in hours, snapshot interval, evaluation log (None, None,
        # False: the v1.1.0 call; see _solve_mpi and _logging_callback)
        self.borg_settings = {
            "max_time_hours": max_time_hours,
            "output_frequency": output_frequency,
        }
        self.log_evaluations = bool(log_evaluations)
        # initial population with a preseed policy (None: Borg's random start)
        self.borg_preseed = preseed
        self.borg_capacity = population_size
        super().__init__(
            problem,
            epsilons,
            population_size=population_size,
            # borg_library_path="./libborgmm.so",
            borg_library_path=os.path.join(_dir, "solvers", "moea", "libborgmm.so"),
            solve_settings={"islands": islands},
            seed=None,
            direct_evaluation=True,
            **kwargs,
        )
        self._islands = islands

    def run(self, max_evaluations: int):
        """Run Borg in multi-master MPI mode."""
        from solvers.moea.borg import Borg, Configuration

        if self.borg_library_path:
            Configuration.setBorgLibrary(self.borg_library_path)

        nvars = self.problem.nvars
        nobjs = self.problem.nobjs
        nconstr = getattr(self.problem, "nconstr", 0)
        runtime_dir = os.environ.get("BORG_RUNTIME_DIR")
        callback = self._make_callback()
        if self.log_evaluations and runtime_dir is not None:
            callback = _logging_callback(callback, runtime_dir, islands=self._islands)
        borg = Borg(nvars, nobjs, nconstr, callback)

        self._set_bounds(borg)
        borg.setEpsilons(*self.epsilons)

        if _mpi_rank() == 0:
            print(
                f"[MMBorgMOEA] epsilons = {self.epsilons}, islands = {self._islands}",
                flush=True,
            )

        if runtime_dir is None:
            raise RuntimeError(
                "BORG_RUNTIME_DIR is not set. "
                "Set this environment variable to the desired output folder before running the optimizer."
            )

        runtime_template = os.path.join(runtime_dir, "mm_%d.runtime").encode("utf-8")

        try:
            Configuration.startMPI()
            if self.borg_seed is not None:
                _seed_borg_for_rank(self.borg_seed, runtime_dir)
            _preseed_borg(borg, self.borg_preseed, self.borg_capacity, self.borg_seed)
            borg_result = _solve_mpi(
                borg,
                Configuration,
                islands=self._islands,
                max_evaluations=max_evaluations,
                runtime=runtime_template,
                settings=self.borg_settings,
            )
        finally:
            Configuration.stopMPI()

        self.result = []
        if borg_result is not None:
            for s_borg in borg_result:
                sol = Solution(self.problem)
                sol.variables = list(s_borg.getVariables())
                sol.objectives = self._to_natural(s_borg.getObjectives())
                if nconstr:
                    sol.constraints = list(s_borg.getConstraints())
                self.result.append(sol)
            self.nfe = int(max_evaluations)
        else:
            self.nfe = 0

        self.archive = _ArchiveView(self.result, improvements=len(self.result))
        self.algorithm = _AlgorithmStub(self.archive)

    def step(self):
        return


def run_optimization_adaptive(
    config_path,
    nfe=None,
    population_size=100,
    swf=0,
    seed=None,
    datapath="./data",
    filename=None,
    folder=None,
    economy_type=Economy.NEOCLASSICAL,
    damage_function_type=DamageFunction.KALKUHL,
    abatement_type=Abatement.ENERDATA,
    optimizer=Optimizer.EpsNSGAII,
    evaluator=Evaluator.SequentialEvaluator,
    reference_ssp_rcp_scenario_index=2,
):
    """Set up the EMA Model, register evaluation context, and run optimize()."""
    with open(config_path, "r") as file:
        config = json.load(file)

    start_year = config["start_year"]
    end_year = config["end_year"]
    data_timestep = config["data_timestep"]
    timestep = config["timestep"]
    emission_control_start_year = config["emission_control_start_year"]
    n_rbfs = config["n_rbfs"]
    n_inputs = config["n_inputs"]
    epsilons = config["epsilons"]
    temperature_year_of_interest = config["temperature_year_of_interest"]
    reference_index = reference_ssp_rcp_scenario_index
    stochastic_run = config["stochastic_run"]
    climate_members = config.get("climate_ensemble_members")

    social_welfare_function = WelfareFunction.from_index(swf)
    swf_type = social_welfare_function.value[0]

    model = Model("JUSTICE", function=model_wrapper_emodps)

    data_loader = DataLoader()
    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    emission_start_ts = time_horizon.year_to_timestep(
        year=emission_control_start_year, timestep=timestep
    )
    temperature_year_index = time_horizon.year_to_timestep(
        year=temperature_year_of_interest, timestep=timestep
    )

    model.constants = [
        Constant("n_regions", len(data_loader.REGION_LIST)),
        Constant("n_timesteps", len(time_horizon.model_time_horizon)),
        Constant("emission_control_start_timestep", emission_start_ts),
        Constant("n_rbfs", n_rbfs),
        Constant("n_inputs_rbf", n_inputs),
        Constant("n_outputs_rbf", len(data_loader.REGION_LIST)),
        Constant("social_welfare_function_type", swf_type),
        Constant("economy_type", economy_type.value),
        Constant("damage_function_type", damage_function_type.value),
        Constant("abatement_type", abatement_type.value),
        Constant("temperature_year_of_interest_index", temperature_year_index),
        Constant("stochastic_run", stochastic_run),
        Constant("climate_ensemble_members", climate_members),
    ]

    model.uncertainties = [CategoricalParameter("ssp_rcp_scenario", tuple(range(8)))]

    centers_shape = n_rbfs * n_inputs
    weights_shape = len(data_loader.REGION_LIST) * n_rbfs

    centers = [RealParameter(f"center {i}", -1.0, 1.0) for i in range(centers_shape)]
    radii = [
        RealParameter(f"radii {i}", SMALL_NUMBER, 1.0) for i in range(centers_shape)
    ]
    weights = [
        RealParameter(f"weights {i}", SMALL_NUMBER, 1.0) for i in range(weights_shape)
    ]
    model.levers = centers + radii + weights

    model.outcomes = [
        ScalarOutcome("welfare", variable_name="welfare", kind=ScalarOutcome.MINIMIZE),
        ScalarOutcome(
            "fraction_above_threshold",
            variable_name="fraction_above_threshold",
            kind=ScalarOutcome.MINIMIZE,
        ),
    ]

    reference_scenario = Scenario("reference", ssp_rcp_scenario=reference_index)

    filename = f"{social_welfare_function.value[1]}_{nfe}_{seed}.tar.gz"
    timestamp = datetime.datetime.now().strftime("%Y_%m")  # _%d_%H_%M_%S
    random_number = random.randint(0, 10000)
    directory_name = os.path.abspath(
        os.path.join(
            datapath,
            f"{social_welfare_function.value[1]}_{timestamp}_{random_number}_ref{reference_ssp_rcp_scenario_index}_{seed}",
        )
    )

    os.environ["BORG_RUNTIME_DIR"] = directory_name
    os.makedirs(directory_name, exist_ok=True)

    rank = _mpi_rank()
    if rank == 0:
        convergence = [
            ArchiveLogger(
                directory_name,
                [lever.name for lever in model.levers],
                [outcome.name for outcome in model.outcomes],
                base_filename=filename,
            ),
            EpsilonProgress(),
        ]
    else:
        convergence = []

    if optimizer == Optimizer.EpsNSGAII:
        algorithm_class = EpsNSGAII
    elif optimizer == Optimizer.MMBorgMOEA:
        algorithm_class = MMBorgMOEA
    elif optimizer == Optimizer.MSBorgMOEA:
        algorithm_class = MSBorgMOEA
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer}")

    set_ema_context(
        model=model,
        reference=reference_scenario,
        evaluation=model_wrapper_emodps,
        reference_index=reference_index,
    )

    if evaluator == Evaluator.MPIEvaluator:
        with MPIEvaluator(model) as _evaluator:
            results = _evaluator.optimize(
                searchover="levers",
                nfe=nfe,
                epsilons=epsilons,
                reference=reference_scenario,
                convergence=convergence,
                population_size=population_size,
                algorithm=algorithm_class,
            )
    elif evaluator == Evaluator.MultiprocessingEvaluator:
        with MultiprocessingEvaluator(model) as _evaluator:
            results = _evaluator.optimize(
                searchover="levers",
                nfe=nfe,
                epsilons=epsilons,
                reference=reference_scenario,
                convergence=convergence,
                population_size=population_size,
                algorithm=algorithm_class,
            )
    else:
        with SequentialEvaluator(model) as _evaluator:
            results = _evaluator.optimize(
                searchover="levers",
                nfe=nfe,
                epsilons=epsilons,
                reference=reference_scenario,
                convergence=convergence,
                population_size=population_size,
                algorithm=algorithm_class,
            )

    if (
        rank == 0
        and optimizer == Optimizer.MMBorgMOEA
        and os.path.isdir(directory_name)
    ):
        header = [lever.name for lever in model.levers] + [
            outcome.name for outcome in model.outcomes
        ]
        islands = int(os.environ.get("BORG_ISLANDS", "2"))
        _create_intermediate_archives(
            directory_name,
            filename,
            islands,
            header,
            objective_signs=objective_signs_from_outcomes(model.outcomes),
        )

    return results


################################################################################################################################


def _macro_levers(
    macro_idx: int,
    centers_len: int,
    radii_len: int,
    weights_len: int,
    moma_options: MomaOptions,
) -> list:
    """The levers of one macro region's RBF policy: centers, radii, weights. The
    radii go up to moma_options.rbf_radius_max (default 1.0, as in v1.1.0)."""
    levers = [
        RealParameter(f"center {macro_idx} {i}", -1.0, 1.0) for i in range(centers_len)
    ]
    levers.extend(
        RealParameter(f"radii {macro_idx} {i}", SMALL_NUMBER, moma_options.rbf_radius_max)
        for i in range(radii_len)
    )
    levers.extend(
        RealParameter(f"weights {macro_idx} {i}", SMALL_NUMBER, 1.0)
        for i in range(weights_len)
    )
    return levers


def run_optimization_momadps(
    config_path,
    nfe=None,
    population_size=100,
    seed=None,
    datapath="./data",
    economy_type=Economy.NEOCLASSICAL,
    damage_function_type=DamageFunction.KALKUHL,
    abatement_type=Abatement.ENERDATA,
    optimizer=Optimizer.EpsNSGAII,
    evaluator=Evaluator.SequentialEvaluator,
    reference_ssp_rcp_scenario_index=2,
    mapping_base_path="data/input",
    run_dir=None,
    max_time_hours=None,
    output_frequency=None,
    log_evaluations=False,
):
    """Configure and run the MOMADPS optimization experiment.

    run_dir: the output folder; None (default) creates
    <datapath>/MOMADPS_<year>_<month>_<random>_ref<scenario>_<seed>.
    max_time_hours, output_frequency, log_evaluations: settings of the parallel Borg
    (MSBorgMOEA, MMBorgMOEA): its wall-clock limit in hours, its runtime snapshot
    interval in evaluations, and a log of every evaluation per rank (see
    _borg_algorithm_kwargs). The defaults keep the v1.1.0 call; other optimizers
    ignore them."""
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    start_year = config["start_year"]
    end_year = config["end_year"]
    data_timestep = config["data_timestep"]
    timestep = config["timestep"]
    emission_control_start_year = config["emission_control_start_year"]
    # n_rbfs = config["n_rbfs"]
    n_inputs = config["n_inputs"]  # expect 3 (T, ΔT, consumption)
    epsilons = config["epsilons"]
    temperature_year_of_interest = config["temperature_year_of_interest"]
    stochastic_run = config["stochastic_run"]
    climate_members = config.get("climate_ensemble_members")

    min_temperature = config["min_temperature"]
    max_temperature = config["max_temperature"]
    min_temperature_change = config["min_temperature_change"]
    max_temperature_change = config["max_temperature_change"]
    consumption_min = config["consumption_min"]
    consumption_max = config["consumption_max"]
    # Opt-in behavior changes for MOMA (justice/util/moma_options.py)
    moma_options = MomaOptions.from_config(config)

    model = Model("JUSTICE", function=model_wrapper_momadps)

    data_loader = DataLoader()
    region_list = data_loader.REGION_LIST
    n_regions = len(region_list)

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    emission_start_ts = time_horizon.year_to_timestep(
        year=emission_control_start_year, timestep=timestep
    )
    temperature_year_index = time_horizon.year_to_timestep(
        year=temperature_year_of_interest, timestep=timestep
    )

    # Build macro-region mapping
    r5_json = Path(mapping_base_path) / "R5_regions.json"
    rice50_json = Path(mapping_base_path) / "rice50_regions_dict.json"
    region_to_macro, macro_region_names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=r5_json,
        rice50_json_path=rice50_json,
    )
    n_macro_regions = len(macro_region_names)
    moma_options.check_region_names(macro_region_names)

    # Constants fed into the wrapper
    model.constants = [
        Constant("n_regions", n_regions),
        Constant("n_timesteps", len(time_horizon.model_time_horizon)),
        Constant("emission_control_start_timestep", emission_start_ts),
        # Constant("n_rbfs", n_rbfs),
        Constant("n_inputs_rbf", n_inputs),
        Constant("n_outputs_rbf", 1),
        Constant(
            "social_welfare_function_type", WelfareFunction.from_index(0).value[0]
        ),
        Constant("economy_type", economy_type.value),
        Constant("damage_function_type", damage_function_type.value),
        Constant("abatement_type", abatement_type.value),
        Constant("temperature_year_of_interest_index", temperature_year_index),
        Constant("stochastic_run", stochastic_run),
        Constant("climate_ensemble_members", climate_members),
        Constant("region_to_macro", region_to_macro.tolist()),
        Constant("macro_region_names", list(macro_region_names)),
        Constant("n_macro_regions", n_macro_regions),
        Constant("min_temperature", min_temperature),
        Constant("max_temperature", max_temperature),
        Constant("min_temperature_change", min_temperature_change),
        Constant("max_temperature_change", max_temperature_change),
        Constant("consumption_min", consumption_min),
        Constant("consumption_max", consumption_max),
        Constant("moma_options", moma_options.to_dict()),
    ]

    model.uncertainties = [CategoricalParameter("ssp_rcp_scenario", tuple(range(8)))]

    # Determine lever shapes from an RBF template
    rbf_probe = RBF(
        n_rbfs=(n_inputs + 2),
        n_inputs=n_inputs,
        n_outputs=1,
    )
    centers_shape, radii_shape, weights_shape = rbf_probe.get_shape()
    centers_len, radii_len, weights_len = (
        centers_shape[0],
        radii_shape[0],
        weights_shape[0],
    )

    levers = []
    for macro_idx in range(n_macro_regions):
        levers.extend(
            _macro_levers(
                macro_idx, centers_len, radii_len, weights_len, moma_options
            )
        )
    model.levers = levers

    model.outcomes = [
        ScalarOutcome(
            "macro_welfare_R5ASIA",
            variable_name="macro_welfare_R5ASIA",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5LAM",
            variable_name="macro_welfare_R5LAM",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5MAF",
            variable_name="macro_welfare_R5MAF",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5OECD",
            variable_name="macro_welfare_R5OECD",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5REF",
            variable_name="macro_welfare_R5REF",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "fraction_above_threshold",
            variable_name="fraction_above_threshold",
            kind=ScalarOutcome.MINIMIZE,
        ),
    ]

    reference_scenario = Scenario(
        "reference", ssp_rcp_scenario=reference_ssp_rcp_scenario_index
    )

    filename = f"MOMADPS_{nfe}_{seed}.tar.gz"
    timestamp = datetime.datetime.now().strftime("%Y_%m")
    random_number = random.randint(0, 10000)
    directory_name = os.path.abspath(
        os.path.join(
            datapath,
            f"MOMADPS_{timestamp}_{random_number}_ref{reference_ssp_rcp_scenario_index}_{seed}",
        )
    )
    if run_dir is not None:
        directory_name = os.path.abspath(run_dir)
    os.environ["BORG_RUNTIME_DIR"] = directory_name
    os.makedirs(directory_name, exist_ok=True)

    rank = _mpi_rank()
    lever_names = [lever.name for lever in model.levers]
    outcome_names = [outcome.name for outcome in model.outcomes]
    if rank == 0:
        convergence = [
            ArchiveLogger(
                directory_name, lever_names, outcome_names, base_filename=filename
            ),
            EpsilonProgress(),
        ]
    else:
        convergence = []

    optimizer_map = {
        Optimizer.EpsNSGAII: EpsNSGAII,
        Optimizer.MMBorgMOEA: MMBorgMOEA,
        Optimizer.MSBorgMOEA: MSBorgMOEA,
    }
    algorithm_class = optimizer_map.get(optimizer)
    if algorithm_class is None:
        raise ValueError(f"Unsupported optimizer: {optimizer}")

    set_ema_context(
        model=model,
        reference=reference_scenario,
        evaluation=model_wrapper_momadps,
        reference_index=reference_ssp_rcp_scenario_index,
    )

    evaluator_map = {
        Evaluator.MPIEvaluator: MPIEvaluator,
        Evaluator.MultiprocessingEvaluator: MultiprocessingEvaluator,
        Evaluator.SequentialEvaluator: SequentialEvaluator,
    }
    evaluator_cls = evaluator_map[evaluator]

    with evaluator_cls(model) as eval_ctx:
        results = eval_ctx.optimize(
            searchover="levers",
            nfe=nfe,
            epsilons=epsilons,
            reference=reference_scenario,
            convergence=convergence,
            population_size=population_size,
            algorithm=algorithm_class,
            **_borg_algorithm_kwargs(
                algorithm_class,
                moma_options,
                seed,
                max_time_hours=max_time_hours,
                output_frequency=output_frequency,
                log_evaluations=log_evaluations,
                levers=model.levers,
            ),
        )

    if (
        rank == 0
        and optimizer == Optimizer.MMBorgMOEA
        and os.path.isdir(directory_name)
    ):
        header = lever_names + outcome_names
        islands = int(os.environ.get("BORG_ISLANDS", "2"))
        _create_intermediate_archives(
            directory_name,
            filename,
            islands,
            header,
            objective_signs=objective_signs_from_outcomes(model.outcomes),
        )

    return results


###############################################################################################################################
def run_single_agent_momadps(
    config_path: str,
    nash_profiles_path: str,
    policy_bank_path: str,
    policy_index: int,
    variable_macro_index: int,
    nfe: Optional[int] = None,
    population_size: int = 100,
    seed: Optional[int] = None,
    datapath: str = "./data",
    economy_type: Economy = Economy.NEOCLASSICAL,
    damage_function_type: DamageFunction = DamageFunction.KALKUHL,
    abatement_type: Abatement = Abatement.ENERDATA,
    optimizer: Optimizer = Optimizer.EpsNSGAII,
    evaluator: Evaluator = Evaluator.SequentialEvaluator,
    reference_ssp_rcp_scenario_index: int = 2,
    mapping_base_path: str = "data/input",
    epsilons: Optional[list[float]] = None,
    run_dir: Optional[str] = None,
    max_time_hours: Optional[float] = None,
    output_frequency: Optional[int] = None,
    log_evaluations: bool = False,
):
    """
    Re-run an adaptive MOMADPS optimization where only one macro agent is allowed to
    adjust its RBF parameters, while the other four remain fixed at a known Pareto-Nash
    solution.

    The fixed parameters for each agent are looked up independently:
      - `nash_profiles_path` (pareto_nash_profiles.csv): row `policy_index` gives
        per-agent action indices a0..a4.
      - `policy_bank_path` (COMBINED_MOMA_epsilon_nondominated_set.csv): each agent i
        reads its RBF parameters from row a_i, which may differ across agents.

    The objectives:
        * Maximize the selected agent's welfare (macro-specific).
        * Minimize the fraction of ensemble runs above the temperature threshold.

    run_dir, max_time_hours, output_frequency, log_evaluations: as in
    run_optimization_momadps (None, None, None, False: the v1.1.0 behavior).
    """

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    # --- Load Nash profile row to get per-agent action indices ---
    nash_df = pd.read_csv(nash_profiles_path)
    if policy_index < -len(nash_df) or policy_index >= len(nash_df):
        raise IndexError(
            f"policy_index={policy_index} is out of bounds for CSV with {len(nash_df)} rows."
        )
    nash_row = nash_df.iloc[int(policy_index)]

    # --- Load the policy bank (5-row CSV) ---
    policy_bank_df = pd.read_csv(policy_bank_path)

    start_year = config["start_year"]
    end_year = config["end_year"]
    data_timestep = config["data_timestep"]
    timestep = config["timestep"]
    emission_control_start_year = config["emission_control_start_year"]
    n_inputs = config["n_inputs"]
    temperature_year_of_interest = config["temperature_year_of_interest"]
    stochastic_run = config["stochastic_run"]
    climate_members = config.get("climate_ensemble_members")

    min_temperature = config["min_temperature"]
    max_temperature = config["max_temperature"]
    min_temperature_change = config["min_temperature_change"]
    max_temperature_change = config["max_temperature_change"]
    consumption_min = config["consumption_min"]
    consumption_max = config["consumption_max"]
    # Opt-in behavior changes for MOMA (justice/util/moma_options.py)
    moma_options = MomaOptions.from_config(config)

    data_loader = DataLoader()
    region_list = data_loader.REGION_LIST
    n_regions = len(region_list)

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    emission_start_ts = time_horizon.year_to_timestep(
        year=emission_control_start_year, timestep=timestep
    )
    temperature_year_index = time_horizon.year_to_timestep(
        year=temperature_year_of_interest, timestep=timestep
    )

    r5_json = Path(mapping_base_path) / "R5_regions.json"
    rice50_json = Path(mapping_base_path) / "rice50_regions_dict.json"
    region_to_macro, macro_region_names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=r5_json,
        rice50_json_path=rice50_json,
    )
    n_macro_regions = len(macro_region_names)
    moma_options.check_region_names(macro_region_names)

    if not (0 <= variable_macro_index < n_macro_regions):
        raise ValueError(
            f"variable_macro_index={variable_macro_index} invalid; must be in [0, {n_macro_regions-1}]"
        )

    # --- Extract per-agent action indices from the Nash profile row ---
    actions = [int(nash_row[f"a{i}"]) for i in range(n_macro_regions)]

    model = Model("JUSTICE", function=model_wrapper_momadps_single_agent)

    rbf_probe = RBF(
        n_rbfs=(n_inputs + 2),
        n_inputs=n_inputs,
        n_outputs=1,
    )
    centers_shape, radii_shape, weights_shape = rbf_probe.get_shape()
    centers_len, radii_len, weights_len = (
        centers_shape[0],
        radii_shape[0],
        weights_shape[0],
    )

    fixed_centers = np.zeros((n_macro_regions, centers_len), dtype=float)
    fixed_radii = np.zeros((n_macro_regions, radii_len), dtype=float)
    fixed_weights = np.zeros((n_macro_regions, weights_len), dtype=float)

    # --- Each agent reads from its own row in the policy bank ---
    for macro_idx in range(n_macro_regions):
        action_row = policy_bank_df.iloc[actions[macro_idx]]
        for i in range(centers_len):
            fixed_centers[macro_idx, i] = action_row[f"center {macro_idx} {i}"]
            fixed_radii[macro_idx, i] = action_row[f"radii {macro_idx} {i}"]
        for i in range(weights_len):
            fixed_weights[macro_idx, i] = action_row[f"weights {macro_idx} {i}"]

    model.constants = [
        Constant("n_regions", n_regions),
        Constant("n_timesteps", len(time_horizon.model_time_horizon)),
        Constant("emission_control_start_timestep", emission_start_ts),
        Constant("n_inputs_rbf", n_inputs),
        Constant("n_outputs_rbf", 1),
        Constant("social_welfare_function_type", WelfareFunction.UTILITARIAN.value[0]),
        Constant("economy_type", economy_type.value),
        Constant("damage_function_type", damage_function_type.value),
        Constant("abatement_type", abatement_type.value),
        Constant("temperature_year_of_interest_index", temperature_year_index),
        Constant("stochastic_run", stochastic_run),
        Constant("climate_ensemble_members", climate_members),
        Constant("region_to_macro", region_to_macro.tolist()),
        Constant("macro_region_names", list(macro_region_names)),
        Constant("n_macro_regions", n_macro_regions),
        Constant("min_temperature", min_temperature),
        Constant("max_temperature", max_temperature),
        Constant("min_temperature_change", min_temperature_change),
        Constant("max_temperature_change", max_temperature_change),
        Constant("consumption_min", consumption_min),
        Constant("consumption_max", consumption_max),
        Constant("moma_options", moma_options.to_dict()),
        Constant("variable_macro_index", variable_macro_index),
        Constant("fixed_centers", fixed_centers.tolist()),
        Constant("fixed_radii", fixed_radii.tolist()),
        Constant("fixed_weights", fixed_weights.tolist()),
    ]

    algorithm_map = {
        Optimizer.EpsNSGAII: EpsNSGAII,
        Optimizer.MMBorgMOEA: MMBorgMOEA,
        Optimizer.MSBorgMOEA: MSBorgMOEA,
    }
    algorithm_class = algorithm_map.get(optimizer)
    if algorithm_class is None:
        raise ValueError(f"Unsupported optimizer: {optimizer}")

    model.uncertainties = [CategoricalParameter("ssp_rcp_scenario", tuple(range(8)))]

    model.levers = _macro_levers(
        variable_macro_index, centers_len, radii_len, weights_len, moma_options
    )

    if epsilons is None:
        epsilons = [1e-3, 1e-3]

    agent_name = macro_region_names[variable_macro_index]
    model.outcomes = [
        ScalarOutcome(f"macro_welfare_{agent_name}", kind=ScalarOutcome.MAXIMIZE),
        ScalarOutcome("fraction_above_threshold", kind=ScalarOutcome.MINIMIZE),
    ]

    reference_scenario = Scenario(
        "reference", ssp_rcp_scenario=reference_ssp_rcp_scenario_index
    )

    filename = f"SingleAgent_{variable_macro_index}_{nfe}_{seed}.tar.gz"
    timestamp = datetime.datetime.now().strftime("%Y_%m")
    random_number = random.randint(0, 10000)
    directory_name = os.path.abspath(
        os.path.join(
            datapath,
            f"single_agent_{variable_macro_index}_{timestamp}_{random_number}_ref"
            f"{reference_ssp_rcp_scenario_index}_{seed}",
        )
    )
    if run_dir is not None:
        directory_name = os.path.abspath(run_dir)
    os.environ["BORG_RUNTIME_DIR"] = directory_name
    os.makedirs(directory_name, exist_ok=True)

    rank = _mpi_rank()
    lever_names = [lever.name for lever in model.levers]
    outcome_names = [outcome.name for outcome in model.outcomes]
    if rank == 0:
        convergence = [
            ArchiveLogger(
                directory_name, lever_names, outcome_names, base_filename=filename
            ),
            EpsilonProgress(),
        ]
    else:
        convergence = []

    set_ema_context(
        model=model,
        reference=reference_scenario,
        evaluation=model_wrapper_momadps_single_agent,
        reference_index=reference_ssp_rcp_scenario_index,
    )

    evaluator_map = {
        Evaluator.MPIEvaluator: MPIEvaluator,
        Evaluator.MultiprocessingEvaluator: MultiprocessingEvaluator,
        Evaluator.SequentialEvaluator: SequentialEvaluator,
    }
    evaluator_cls = evaluator_map[evaluator]

    with evaluator_cls(model) as eval_ctx:
        results = eval_ctx.optimize(
            searchover="levers",
            nfe=nfe,
            epsilons=epsilons,
            reference=reference_scenario,
            convergence=convergence,
            population_size=population_size,
            algorithm=algorithm_class,
            **_borg_algorithm_kwargs(
                algorithm_class,
                moma_options,
                seed,
                max_time_hours=max_time_hours,
                output_frequency=output_frequency,
                log_evaluations=log_evaluations,
                levers=model.levers,
                single_agent=True,
            ),
        )

    if (
        rank == 0
        and optimizer == Optimizer.MMBorgMOEA
        and os.path.isdir(directory_name)
    ):
        header = lever_names + outcome_names
        islands = int(os.environ.get("BORG_ISLANDS", "2"))
        _create_intermediate_archives(
            directory_name,
            filename,
            islands,
            header,
            objective_signs=objective_signs_from_outcomes(model.outcomes),
        )

    return results


###############################################################################################################################


def build_random_policy(model, seed=1234):
    """
    This is for testing purposes only: builds a random policy within the lever bounds.

    Args:
        model (ema_workbench.Model): The EMA Workbench model with defined levers.
        seed (int): Random seed for reproducibility.
    """

    rng = np.random.default_rng(seed)
    policy_data = {}
    for lever in model.levers:
        low, high = lever.lower_bound, lever.upper_bound
        policy_data[lever.name] = rng.uniform(low, high)
    return Policy("random_policy", **policy_data)


def setup_model_from_config(config_path, mapping_base_path="data/input"):
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    start_year = config["start_year"]
    end_year = config["end_year"]
    data_timestep = config["data_timestep"]
    timestep = config["timestep"]
    emission_control_start_year = config["emission_control_start_year"]
    n_rbfs = config["n_rbfs"]
    n_inputs = config["n_inputs"]
    temperature_year_of_interest = config["temperature_year_of_interest"]
    stochastic_run = config["stochastic_run"]
    climate_members = config.get("climate_ensemble_members")

    min_temperature = config["min_temperature"]
    max_temperature = config["max_temperature"]
    min_temperature_change = config["min_temperature_change"]
    max_temperature_change = config["max_temperature_change"]
    consumption_min = config["consumption_min"]
    consumption_max = config["consumption_max"]
    # Opt-in behavior changes for MOMA (justice/util/moma_options.py)
    moma_options = MomaOptions.from_config(config)

    model = Model("JUSTICE", function=model_wrapper_momadps)

    data_loader = DataLoader()
    region_list = data_loader.REGION_LIST
    n_regions = len(region_list)

    time_horizon = TimeHorizon(
        start_year=start_year,
        end_year=end_year,
        data_timestep=data_timestep,
        timestep=timestep,
    )
    emission_start_ts = time_horizon.year_to_timestep(
        year=emission_control_start_year, timestep=timestep
    )
    temperature_year_index = time_horizon.year_to_timestep(
        year=temperature_year_of_interest, timestep=timestep
    )

    r5_json = Path(mapping_base_path) / "R5_regions.json"
    rice50_json = Path(mapping_base_path) / "rice50_regions_dict.json"
    region_to_macro, macro_region_names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=r5_json,
        rice50_json_path=rice50_json,
    )
    n_macro_regions = len(macro_region_names)
    moma_options.check_region_names(macro_region_names)

    model.constants = [
        Constant("n_regions", n_regions),
        Constant("n_timesteps", len(time_horizon.model_time_horizon)),
        Constant("emission_control_start_timestep", emission_start_ts),
        Constant("n_rbfs", n_rbfs),
        Constant("n_inputs_rbf", n_inputs),
        Constant("n_outputs_rbf", 1),
        Constant(
            "social_welfare_function_type", WelfareFunction.from_index(0).value[0]
        ),
        Constant("economy_type", Economy.NEOCLASSICAL.value),
        Constant("damage_function_type", DamageFunction.KALKUHL.value),
        Constant("abatement_type", Abatement.ENERDATA.value),
        Constant("temperature_year_of_interest_index", temperature_year_index),
        Constant("stochastic_run", stochastic_run),
        Constant("climate_ensemble_members", climate_members),
        Constant("region_to_macro", region_to_macro.tolist()),
        Constant("macro_region_names", list(macro_region_names)),
        Constant("n_macro_regions", n_macro_regions),
        Constant("min_temperature", min_temperature),
        Constant("max_temperature", max_temperature),
        Constant("min_temperature_change", min_temperature_change),
        Constant("max_temperature_change", max_temperature_change),
        Constant("consumption_min", consumption_min),
        Constant("consumption_max", consumption_max),
        Constant("moma_options", moma_options.to_dict()),
    ]

    model.uncertainties = [CategoricalParameter("ssp_rcp_scenario", tuple(range(8)))]

    rbf_probe = model_wrapper_momadps.__globals__["RBF"](
        n_rbfs=(n_inputs + 2),
        n_inputs=n_inputs,
        n_outputs=1,
    )
    centers_shape, radii_shape, weights_shape = rbf_probe.get_shape()
    centers_len, radii_len, weights_len = (
        centers_shape[0],
        radii_shape[0],
        weights_shape[0],
    )

    levers = []
    for macro_idx in range(n_macro_regions):
        levers.extend(
            _macro_levers(
                macro_idx, centers_len, radii_len, weights_len, moma_options
            )
        )
    model.levers = levers

    model.outcomes = [
        ScalarOutcome(
            "macro_welfare_R5ASIA",
            variable_name="macro_welfare_R5ASIA",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5LAM",
            variable_name="macro_welfare_R5LAM",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5MAF",
            variable_name="macro_welfare_R5MAF",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5OECD",
            variable_name="macro_welfare_R5OECD",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "macro_welfare_R5REF",
            variable_name="macro_welfare_R5REF",
            kind=ScalarOutcome.MAXIMIZE,
        ),
        ScalarOutcome(
            "fraction_above_threshold",
            variable_name="fraction_above_threshold",
            kind=ScalarOutcome.MINIMIZE,
        ),
    ]

    return model, macro_region_names


###############################################################################################################################

# EMODPS Runs
if __name__ == "__main__":
    config_path = "analysis/normative_uncertainty_optimization.json"

    ema_logging.log_to_stderr(ema_logging.INFO)

    run_optimization_adaptive(
        config_path=config_path,
        nfe=10,
        swf=0,
        seed=10,  # None for Borg. Any integer for reproducibility with other optimizers
        datapath="./data",
        optimizer=Optimizer.MSBorgMOEA,  # Optimizer.MMBorgMOEA, Optimizer.EpsNSGAII
        population_size=2,  # default is 100. Test locally with 2
        reference_ssp_rcp_scenario_index=2,  # NOTE #TODO Get this from config json
        evaluator=Evaluator.SequentialEvaluator,
    )


# Single Agent Runs
# if __name__ == "__main__":
# config_path = "analysis/momadps_config.json"

# ema_logging.log_to_stderr(ema_logging.INFO)

# results = run_single_agent_momadps(
#     config_path="analysis/momadps_config.json",
#     nash_profiles_path="pareto_nash_profiles.csv",
#     policy_bank_path="COMBINED_MOMA_epsilon_nondominated_set.csv",
#     policy_index=9,  # row in pareto_nash_profiles.csv
#     variable_macro_index=0,  # 0=R5ASIA, 1=R5LAM, etc.
#     nfe=50,
#     population_size=2,
#     epsilons=[1e-3, 1e-3],
#     seed=10,
#     datapath="./data",
#     optimizer=Optimizer.MSBorgMOEA,
#     reference_ssp_rcp_scenario_index=2,
# )

# Multi-Agent Runs (full MOMADPS optimization)
# if __name__ == "__main__":
#     config_path = "analysis/momadps_config.json"

#     ema_logging.log_to_stderr(ema_logging.INFO)

#     run_optimization_momadps(
#         config_path=config_path,
#         nfe=50,
#         # swf=0,
#         seed=10,  # None for Borg. Any integer for reproducibility with other optimizers
#         datapath="./data",
#         optimizer=Optimizer.MSBorgMOEA,  # Optimizer.MMBorgMOEA, Optimizer.EpsNSGAII
#         population_size=2,  # default is 100. Test locally with 2
#         reference_ssp_rcp_scenario_index=2,  # NOTE #TODO Get this from config json
#         evaluator=Evaluator.SequentialEvaluator,
#     )


###############################################################################################################################

# if __name__ == "__main__":
#     config_path = "analysis/momadps_config.json"

#     model, macro_region_names = setup_model_from_config(config_path)

#     reference_scenario = Scenario("debug", ssp_rcp_scenario=2)
#     policy = build_random_policy(model, seed=42)

#     with SequentialEvaluator(model) as evaluator:
#         experiments, outcomes = perform_experiments(
#             model,
#             scenarios=[reference_scenario],
#             policies=[policy],
#             evaluator=evaluator,
#         )

#     print("Experiment outcomes:")
#     for name, values in outcomes.items():
#         print(f"{name}: {values}")

#     print("\nPolicy used:")
#     print(dict(policy))
