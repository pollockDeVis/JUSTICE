"""
Adapter that wraps the C Borg implementation (via borg.py) so it can be used as
a Platypus Algorithm inside EMA-Workbench.

Highlights
----------
- Stores EMA model/Scenario/lever names in a shared context.
- Builds a callback that either evaluates solutions via Platypus’ Problem
  (default) or directly via a user-specified evaluation function (direct mode).
- Presents minimal archive stubs so EMA convergence metrics keep working.
"""

from typing import List, Optional, Dict, Any, Iterable
import os
import tarfile

import csv
import zipfile
import numpy as np
from platypus import Algorithm, Problem, Solution, Real, Integer, Binary

# Shared EMA context; set once from user code
_EMA_CONTEXT: Dict[str, Any] = {
    "model": None,
    "reference": None,
    "lever_names": None,
    "outcome_names": None,
    "evaluation": None,
    "reference_index": None,
}


def _direction_value(direction) -> Optional[int]:
    """Return 1 for maximize, -1 for minimize, 0 for info, from an EMA kind or a
    Platypus direction (enum or int)."""
    value = getattr(direction, "value", direction)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def objective_signs_from_outcomes(outcomes) -> List[float]:
    """
    Sign per objective that turns it into a minimization objective for Borg.

    The Borg C library minimizes every objective. Outcomes declared as MAXIMIZE get
    sign -1.0 (Borg sees the negated value), all others +1.0. INFO outcomes are
    skipped because EMA does not pass them to the optimizer.
    """
    signs = []
    for outcome in outcomes:
        kind = _direction_value(getattr(outcome, "kind", None))
        if kind == 0:
            continue
        signs.append(-1.0 if kind == 1 else 1.0)
    return signs


def objective_signs_from_problem(problem) -> List[float]:
    """Same as `objective_signs_from_outcomes`, from Platypus `problem.directions`."""
    directions = getattr(problem, "directions", None)
    if directions is None:
        return [1.0] * int(getattr(problem, "nobjs", 0))
    return [-1.0 if _direction_value(d) == 1 else 1.0 for d in directions]


def _write_block_csv(header, rows, target_dir, nfe):
    if not rows:
        return
    os.makedirs(target_dir, exist_ok=True)
    csv_path = os.path.join(target_dir, f"{nfe}.csv")
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(header)
        writer.writerows(rows)


def _restore_objective_columns(values, header, objective_signs):
    """Undo the Borg sign flip on the objective columns of one runtime row.

    Runtime rows hold the variables followed by the objectives, in the order of
    `header` (lever names then outcome names)."""
    if not objective_signs:
        return values
    n_objs = len(objective_signs)
    start = len(header) - n_objs
    restored = list(values)
    for k, sign in enumerate(objective_signs):
        idx = start + k
        if sign != 1.0 and idx < len(restored):
            restored[idx] = repr(float(restored[idx]) * sign)
    return restored


def _process_runtime_file(runtime_path, header, island_dir, objective_signs=None):
    if not os.path.exists(runtime_path):
        return

    current_nfe = None
    rows = []

    with open(runtime_path, "r") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue

            if line == "#":
                if current_nfe is not None and rows:
                    _write_block_csv(header, rows, island_dir, current_nfe)
                current_nfe = None
                rows = []
                continue

            if line.startswith("//NFE="):
                try:
                    nfe_val = int(line.split("=", 1)[1])
                except ValueError:
                    nfe_val = None
                if current_nfe is not None and rows:
                    _write_block_csv(header, rows, island_dir, current_nfe)
                current_nfe = nfe_val
                rows = []
                continue

            if line.startswith("//"):
                continue

            if current_nfe is None:
                continue

            rows.append(_restore_objective_columns(line.split(), header, objective_signs))

    if current_nfe is not None and rows:
        _write_block_csv(header, rows, island_dir, current_nfe)


def _find_final_tar(directory_name, explicit_filename=None):
    if explicit_filename:
        candidate = os.path.join(directory_name, explicit_filename)
        if os.path.isfile(candidate):
            return candidate
    for entry in os.listdir(directory_name):
        if entry.endswith(".tar") or entry.endswith(".tar.gz"):
            candidate = os.path.join(directory_name, entry)
            if os.path.isfile(candidate):
                return candidate
    return None


def _extract_latest_csv_from_tar(tar_path):
    try:
        with tarfile.open(tar_path, "r:*") as tar:
            members = [
                m for m in tar.getmembers() if m.isfile() and m.name.endswith(".csv")
            ]
            if not members:
                return None

            def _key(member):
                base = os.path.basename(member.name)
                digits = "".join(ch for ch in base if ch.isdigit())
                try:
                    return int(digits)
                except ValueError:
                    return -1

            chosen = max(members, key=_key)
            extracted = tar.extractfile(chosen)
            if extracted:
                return os.path.basename(chosen.name), extracted.read()
    except (tarfile.TarError, OSError):
        pass
    return None


def _create_intermediate_archives(
    directory_name, filename, islands, header, objective_signs=None
):
    """Convert the per-island Borg runtime files into CSV snapshots and zip them.

    `objective_signs` (from `objective_signs_from_outcomes`) undoes the sign flip
    for maximized objectives, so the CSVs hold the objectives as the model
    returned them."""
    if header is None:
        return
    intermediate_root = os.path.join(directory_name, "mm_intermediate")
    for idx in range(islands):
        runtime_path = os.path.join(directory_name, f"mm_{idx}.runtime")
        island_dir = os.path.join(intermediate_root, f"mm_{idx}")
        _process_runtime_file(runtime_path, header, island_dir, objective_signs)
    if not os.path.isdir(intermediate_root):
        return
    zip_path = os.path.join(directory_name, "mm_intermediate.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(intermediate_root):
            for fname in files:
                full_path = os.path.join(root, fname)
                arcname = os.path.relpath(full_path, directory_name)
                zf.write(full_path, arcname)
        tar_path = _find_final_tar(directory_name, filename)
        if tar_path:
            zf.write(tar_path, os.path.basename(tar_path))
            extracted = _extract_latest_csv_from_tar(tar_path)
            if extracted:
                csv_name, data = extracted
                zf.writestr(os.path.join("final_archive", csv_name), data)


def set_ema_context(
    model=None,
    reference=None,
    lever_names=None,
    outcome_names=None,
    evaluation=None,
    reference_index=None,
) -> None:
    """
    Populate the EMA context so the Borg callback can fetch constants, levers,
    outcomes, evaluation function, and reference scenario.

    Parameters
    ----------
    model : ema_workbench.Model
        Model object (used for constants/levers/outcomes).
    reference : ema_workbench.Scenario
        Scenario used as the reference case.
    lever_names : list[str], optional
        Lever names (if not provided, tries to infer from model).
    outcome_names : list[str], optional
        Outcome names (if not provided, tries to infer from model).
    evaluation : callable, optional
        Function to evaluate a single policy (e.g., model_wrapper_emodps).
        Signature should be ``evaluation(**kwargs) -> Tuple[float, float]`` or similar.
    reference_index : int, optional
        Optional scenario index so the callback can set `ssp_rcp_scenario`.
    """
    _EMA_CONTEXT["model"] = model
    _EMA_CONTEXT["reference"] = reference
    _EMA_CONTEXT["evaluation"] = evaluation
    _EMA_CONTEXT["reference_index"] = reference_index

    if model is not None:
        try:
            if lever_names is None and hasattr(model, "levers"):
                lever_names = [lever.name for lever in model.levers]
        except Exception:
            pass
        try:
            if outcome_names is None and hasattr(model, "outcomes"):
                outcome_names = [outcome.name for outcome in model.outcomes]
        except Exception:
            pass

    _EMA_CONTEXT["lever_names"] = lever_names
    _EMA_CONTEXT["outcome_names"] = outcome_names


class _ArchiveView:
    """Minimal archive stub so EMA convergence metrics can iterate/inspect."""

    def __init__(self, solutions: List[Solution], improvements: int = 0) -> None:
        self._solutions = solutions
        self.improvements = improvements if improvements is not None else len(solutions)

    def __len__(self) -> int:
        return len(self._solutions)

    def __iter__(self) -> Iterable[Solution]:
        return iter(self._solutions)


class _AlgorithmStub:
    """Minimal algorithm stub exposing only an `.archive` attribute."""

    def __init__(self, archive: _ArchiveView) -> None:
        self.archive = archive


class BorgMOEA(Algorithm):
    """
    Base adapter for the C Borg MOEA (via borg.py) so it can ‘look like’ a
    Platypus Algorithm inside EMA-Workbench.

    Parameters
    ----------
    problem : platypus.Problem
        Platypus problem (variables, objectives, constraints).
    epsilons : List[float]
        Epsilon values for Borg’s epsilon-dominance archive.
    population_size : Optional[int]
        Initial population size (overrides Borg default).
    borg_library_path : Optional[str]
        Path to the compiled Borg shared library (e.g., libborg.so or libborgmm.so).
    seed : Optional[int]
        Seed for Borg’s RNG (use None to keep Borg’s default randomness).
    solve_settings : Optional[Dict[str, Any]]
        Additional Borg run settings (maxEvaluations is set automatically).
    direct_evaluation : bool
        When True, the callback calls the evaluation function stored in
        `_EMA_CONTEXT["evaluation"]` instead of `Problem.evaluate`.
    """

    def __init__(
        self,
        problem: Problem,
        epsilons: List[float],
        population_size: Optional[int] = None,
        borg_library_path: Optional[str] = None,
        seed: Optional[int] = None,
        solve_settings: Optional[Dict[str, Any]] = None,
        direct_evaluation: bool = False,
        **kwargs,
    ):
        super(BorgMOEA, self).__init__(problem)

        # Configuration parameters
        self.epsilons = epsilons
        self.population_size = population_size
        self.borg_library_path = borg_library_path
        self.seed = seed
        self.solve_settings = solve_settings or {}
        self.direct_evaluation = direct_evaluation

        # Extract optional EMA metadata if provided
        self.evaluator = kwargs.get("evaluator", None)
        self.reference = kwargs.get("reference", None)
        self.extra_kwargs = kwargs

        # Try inferring lever/outcome names from evaluator, else fallback to context
        self._lever_names = None
        self._outcome_names = None
        try:
            if self.evaluator is not None and hasattr(self.evaluator, "model"):
                self._lever_names = [
                    lever.name for lever in getattr(self.evaluator.model, "levers", [])
                ]
                self._outcome_names = [
                    outcome.name
                    for outcome in getattr(self.evaluator.model, "outcomes", [])
                ]
        except Exception:
            pass

        if not self._lever_names:
            self._lever_names = _EMA_CONTEXT.get("lever_names")
        if not self._outcome_names:
            self._outcome_names = _EMA_CONTEXT.get("outcome_names")
        if self.reference is None:
            self.reference = _EMA_CONTEXT.get("reference")

        # Borg minimizes every objective. Negate the maximized ones before Borg
        # sees them and negate them back in every result (see _to_natural).
        model_outcomes = getattr(_EMA_CONTEXT.get("model"), "outcomes", None)
        signs = objective_signs_from_outcomes(model_outcomes) if model_outcomes else []
        if len(signs) != int(getattr(problem, "nobjs", len(signs))):
            signs = objective_signs_from_problem(problem)
        self._objective_signs: List[float] = signs

        # Initialize result tracking (list of Platypus solutions)
        self.result: List[Solution] = []
        self.nfe = 0

        # Provide stub archive/algorithm for EMA convergence logging
        self.archive = _ArchiveView(self.result, improvements=0)
        self.algorithm = _AlgorithmStub(self.archive)

    # ------------------------------------------------------------------
    # Helpers for the two evaluation modes
    # ------------------------------------------------------------------
    def _evaluate_with_problem(self, casted_vars: List[Any]) -> tuple:
        """Evaluate using Problem.evaluate (Platypus default)."""
        problem = self.problem
        nconstr = getattr(problem, "nconstr", 0)

        s = Solution(problem)
        s.variables = casted_vars
        problem.evaluate(s)

        if nconstr:
            cons = list(getattr(s, "constraints", []) or [])
            if len(cons) < nconstr:
                cons += [0.0] * (nconstr - len(cons))
            return (list(s.objectives), cons)
        else:
            return list(s.objectives)

    def _evaluate_directly(self, casted_vars: List[Any]) -> tuple:
        eval_fn = _EMA_CONTEXT.get("evaluation")
        mdl = _EMA_CONTEXT.get("model")

        if eval_fn is None or mdl is None:
            raise RuntimeError(
                "Direct evaluation requested, but the evaluation function or model "
                "was not provided. Set evaluation=... in set_ema_context(...)."
            )

        base_kwargs = {c.name: c.value for c in getattr(mdl, "constants", [])}

        ref = _EMA_CONTEXT.get("reference")
        if ref is not None and hasattr(ref, "ssp_rcp_scenario"):
            base_kwargs["ssp_rcp_scenario"] = ref.ssp_rcp_scenario
        else:
            idx = _EMA_CONTEXT.get("reference_index")
            if idx is not None:
                base_kwargs["ssp_rcp_scenario"] = idx

        if self._lever_names is None or len(self._lever_names) != len(casted_vars):
            raise RuntimeError(
                f"Lever count mismatch: nvars={len(casted_vars)} "
                f"vs lever_names={len(self._lever_names) if self._lever_names else None}"
            )

        lever_map = {name: val for name, val in zip(self._lever_names, casted_vars)}
        kwargs = {**base_kwargs, **lever_map}

        raw = eval_fn(**kwargs)

        # Determine objectives/constraints based on type/length
        objectives = None
        constraints = None

        if isinstance(raw, tuple):
            # If we have constraints, and the tuple matches (objs, constr),
            # interpret accordingly. Otherwise, treat entire tuple as objectives.
            if (
                len(raw) == 2
                and getattr(self.problem, "nconstr", 0) > 0
                and isinstance(raw[1], (list, tuple, np.ndarray))
            ):
                objectives, constraints = raw
            else:
                objectives = raw
        elif isinstance(raw, dict):
            # Map by outcome names if provided
            names = self._outcome_names or list(raw.keys())
            objectives = [raw[name] for name in names]
        else:
            objectives = raw

        # Convert to numpy array for convenience, then to float list
        def _to_float_list(x):
            arr = np.asarray(x, dtype=float).flatten()
            return arr.tolist()

        objectives = _to_float_list(objectives) if objectives is not None else []

        nconstr = getattr(self.problem, "nconstr", 0)
        if nconstr:
            if constraints is None:
                constraints = [0.0] * nconstr
            else:
                constraints = _to_float_list(constraints)
                if len(constraints) < nconstr:
                    constraints += [0.0] * (nconstr - len(constraints))
                else:
                    constraints = constraints[:nconstr]
            return objectives, constraints
        else:
            return objectives

    # ------------------------------------------------------------------
    def _to_borg(self, objectives: List[float]) -> List[float]:
        """Objectives as the model returns them -> objectives Borg minimizes."""
        return [float(v) * s for v, s in zip(objectives, self._objective_signs)]

    def _to_natural(self, objectives) -> List[float]:
        """Objectives from Borg -> objectives as the model returns them."""
        return [float(v) * s for v, s in zip(objectives, self._objective_signs)]

    # ------------------------------------------------------------------
    def _make_callback(self):
        """
        Build the evaluation function Borg will call. If `direct_evaluation` is set,
        we use _evaluate_directly; otherwise we fall back to Problem.evaluate.
        """
        problem = self.problem
        direct = bool(self.direct_evaluation)

        def cb(*x):
            casted_vars = []
            for val, t in zip(x, problem.types):
                if isinstance(t, Integer):
                    lo, hi = t.min_value, t.max_value
                    v = int(round(val))
                    if lo is not None:
                        v = max(lo, v)
                    if hi is not None:
                        v = min(hi, v)
                    casted_vars.append(v)
                elif isinstance(t, Binary):
                    casted_vars.append(1 if val >= 0.5 else 0)
                else:
                    lo = getattr(t, "min_value", None)
                    hi = getattr(t, "max_value", None)
                    v = float(val)
                    if lo is not None:
                        v = max(lo, v)
                    if hi is not None:
                        v = min(hi, v)
                    casted_vars.append(v)

            if direct:
                out = self._evaluate_directly(casted_vars)
            else:
                out = self._evaluate_with_problem(casted_vars)

            # Borg minimizes: flip the maximized objectives
            if isinstance(out, tuple):
                objectives, constraints = out
                return (self._to_borg(objectives), constraints)
            return self._to_borg(out)

        return cb

    def _set_bounds(self, borg):
        """Align Platypus bounds with Borg’s expectation."""
        bounds = []
        for t in self.problem.types:
            if isinstance(t, Binary):
                lo, hi = 0.0, 1.0
            else:
                lo = getattr(t, "min_value", None)
                hi = getattr(t, "max_value", None)
                if lo is None or hi is None:
                    raise ValueError("All variables must have finite bounds for Borg.")
            bounds.append([float(lo), float(hi)])
        borg.setBounds(*bounds)

    def run(self, max_evaluations: int):
        """
        Serial run for Borg (no MPI). Converts results to Platypus Solution objects.
        """
        try:
            from solvers.moea.borg import Borg, Configuration
        except ImportError:  # running from inside solvers/moea
            from borg import Borg, Configuration

        if self.borg_library_path:
            Configuration.setBorgLibrary(self.borg_library_path)
        if self.seed is not None:
            Configuration.seed(self.seed)

        nvars = self.problem.nvars
        nobjs = self.problem.nobjs
        nconstr = getattr(self.problem, "nconstr", 0)
        callback = self._make_callback()
        borg = Borg(nvars, nobjs, nconstr, callback)

        self._set_bounds(borg)
        borg.setEpsilons(*self.epsilons)

        settings = dict(self.solve_settings)
        settings["maxEvaluations"] = int(max_evaluations)
        if self.population_size is not None:
            settings.setdefault("initialPopulationSize", int(self.population_size))
            settings.setdefault("minimumPopulationSize", int(self.population_size))

        borg_result = borg.solve(settings)

        self.result = []
        if borg_result is not None:
            for s_borg in borg_result:
                sol = Solution(self.problem)
                sol.variables = list(s_borg.getVariables())
                sol.objectives = self._to_natural(s_borg.getObjectives())
                if nconstr:
                    sol.constraints = list(s_borg.getConstraints())
                self.result.append(sol)
            self.nfe = settings["maxEvaluations"]
        else:
            self.nfe = 0

        # Refresh stub so EMA convergence diagnostics still work
        self.archive = _ArchiveView(self.result, improvements=len(self.result))
        self.algorithm = _AlgorithmStub(self.archive)

    def step(self):
        """Newer Platypus requires a concrete step() method even if run() is used."""
        return
