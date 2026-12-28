"""Base classes of the benchmark problems (not part of the public API)."""

from abc import ABC, abstractmethod
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core.environment import Environment

Bound = Union[float, int, Sequence[float]]


class _Benchmark(ABC):
    """Base class of every benchmark problem.

    A benchmark is a callable that can be handed directly to
    `opytimizer.core.Function`. It accepts a single solution, of shape
    (n_variables,) or (n_variables, 1), or a batch of solutions, of shape
    (N, n_variables) or (N, n_variables, n_dimensions), and computes on the
    array module (numpy / cupy) of its `env`.

    """

    def __init__(
        self,
        n_variables: int,
        n_objectives: int,
        lower_bound: Bound,
        upper_bound: Bound,
        env: Optional[Environment] = None,
    ) -> None:
        """Initialization method.

        Args:
            n_variables: Number of decision variables.
            n_objectives: Number of objectives.
            lower_bound: Lower bound of each variable (or a scalar shared by all).
            upper_bound: Upper bound of each variable (or a scalar shared by all).
            env: Environment that runs the problem. Defaults to numpy / float64.

        """

        if not isinstance(n_variables, (int, np.integer)) or n_variables <= 0:
            raise e.ValueError("`n_variables` should be a positive integer")
        if not isinstance(n_objectives, (int, np.integer)) or n_objectives <= 0:
            raise e.ValueError("`n_objectives` should be a positive integer")

        self.n_variables = int(n_variables)
        self.n_objectives = int(n_objectives)
        self.env = env if env is not None else Environment("numpy", "float64")

        lb = np.broadcast_to(np.asarray(lower_bound, dtype=float), (self.n_variables,))
        ub = np.broadcast_to(np.asarray(upper_bound, dtype=float), (self.n_variables,))
        if np.any(lb > ub):
            raise e.ValueError(
                "`lower_bound` should be lower or equal to `upper_bound`"
            )

        # Host copies feed `SearchSpace`; device copies are used by `_evaluate`
        self.lower_bound: List[float] = lb.tolist()
        self.upper_bound: List[float] = ub.tolist()
        self._lb = self.xp.asarray(lb, dtype=self.dtype)
        self._ub = self.xp.asarray(ub, dtype=self.dtype)

    @property
    def name(self) -> str:
        """Name of the problem."""
        return self.__class__.__name__

    @property
    def xp(self) -> Any:
        """Concrete array module (numpy / cupy) of the environment."""
        # Resolved lazily, so CuPy is only imported when a CuPy env is used
        return self.env.xp.__wrapped__

    @property
    def dtype(self) -> Any:
        """Floating dtype of the computations."""
        return self.xp.dtype(self.env.dtype)

    def __call__(self, x: Any) -> Any:
        """Evaluates the problem (see `evaluate`)."""
        return self.evaluate(x)

    def __repr__(self) -> str:
        return (
            f"{self.name}(n_variables={self.n_variables}, "
            f"n_objectives={self.n_objectives}, env={self.env!r})"
        )

    def evaluate(self, x: Any) -> Any:
        """Evaluates one or several solutions.

        Args:
            x: A solution of shape (n_variables,) or (n_variables, 1), or a batch of
                shape (N, n_variables) or (N, n_variables, n_dimensions).

        Returns:
            (Any): For a single solution, a scalar (single-objective) or an array of
                shape (n_objectives,); for a batch, an array of shape (N,) or
                (N, n_objectives). Arrays live on the environment's backend.

        """

        X = self._to_backend(x)
        X, single = self._as_batch(X)

        F = self._evaluate(X, self.xp)

        return F[0] if single else F

    def _to_backend(self, x: Any) -> Any:
        """Moves `x` to the environment's backend, cast to its dtype."""
        if not self.env.use_cuda and hasattr(x, "__cuda_array_interface__"):
            # CuPy forbids implicit device -> host conversions
            x = x.get()

        return self.xp.asarray(x, dtype=self.dtype)

    def _as_batch(self, X: Any):
        """Reshapes the input to (N, n_variables).

        Returns:
            (Tuple[Any, bool]): The batch and whether the input was a single solution.

        """

        n = self.n_variables

        if X.ndim == 1 and X.shape[0] == n:
            return X[None, :], True
        if X.ndim == 2 and X.shape[1] == n:
            return X, False
        # Position of a non-tensorized agent: (n_variables, 1)
        if X.ndim == 2 and X.shape == (n, 1):
            return X.reshape(1, n), True
        # Tensorized population: (N, n_variables, n_dimensions)
        if X.ndim == 3 and X.shape[1] * X.shape[2] == n:
            return X.reshape(X.shape[0], n), False

        raise e.SizeError(
            f"`x` with shape {tuple(X.shape)} is not compatible with "
            f"n_variables={n} of {self.name}"
        )

    def _normalize(self, X: Any) -> Any:
        """Maps the decision variables from [lower_bound, upper_bound] to [0, 1]."""
        return (X - self._lb) / (self._ub - self._lb)

    @abstractmethod
    def _evaluate(self, X: Any, xp: Any) -> Any:
        """Evaluates a batch of shape (N, n_variables).

        Args:
            X: Decision variables on the environment's backend.
            xp: Array module (numpy / cupy).

        Returns:
            (Any): Objective values of shape (N,) or (N, n_objectives).

        """


class _SingleObjectiveBenchmark(_Benchmark):
    """Base class of the single-objective problems.

    Subclasses define the standard search domain (`_default_bounds`), the optimal
    value and `_optimal_solution`.

    """

    # (lower, upper) bound shared by every variable in the literature
    _default_bounds = (-100.0, 100.0)

    def __init__(
        self,
        n_variables: int = 30,
        lower_bound: Optional[Bound] = None,
        upper_bound: Optional[Bound] = None,
        env: Optional[Environment] = None,
    ) -> None:
        """Initialization method.

        Args:
            n_variables: Number of decision variables.
            lower_bound: Lower bound(s). Defaults to the standard domain of the problem.
            upper_bound: Upper bound(s). Defaults to the standard domain of the problem.
            env: Environment that runs the problem. Defaults to numpy / float64.

        """

        lb = self._default_bounds[0] if lower_bound is None else lower_bound
        ub = self._default_bounds[1] if upper_bound is None else upper_bound

        super().__init__(n_variables, 1, lb, ub, env)

    @property
    def optimal_value(self) -> float:
        """Value of the global minimum."""
        return 0.0

    def optimal_solution(self) -> Any:
        """Returns a global minimizer, of shape (n_variables,), on the env's backend."""
        x = np.broadcast_to(
            np.asarray(self._optimal_solution(), dtype=float), (self.n_variables,)
        )

        return self.xp.asarray(x, dtype=self.dtype)

    def _optimal_solution(self) -> Union[float, np.ndarray]:
        """Global minimizer on the host (a scalar is shared by every variable)."""
        return 0.0


class _RealWorldBenchmark(_Benchmark):
    """Base class of the single-objective real-world problems.

    Their number of variables and search domain are part of the definition, so only
    the environment can be chosen. The global optimum is generally unknown, so the
    problems expose the best value reported for them (when there is one).

    """

    # Subclasses define the (lower, upper) bounds, one value per variable
    _bounds = ()

    # Best objective value known for the problem
    _best_known_value: Optional[float] = None

    def __init__(self, env: Optional[Environment] = None) -> None:
        """Initialization method.

        Args:
            env: Environment that runs the problem. Defaults to numpy / float64.

        """

        lb, ub = self._bounds

        super().__init__(len(lb), 1, lb, ub, env)

    @property
    def best_known_value(self) -> Optional[float]:
        """Best objective value known for the problem (`None` when not available)."""
        return self._best_known_value


class _ConstrainedBenchmark(_RealWorldBenchmark):
    """Base class of the constrained real-world problems.

    Constraints follow the convention g(x) <= 0 and h(x) = 0. A call returns the
    objective plus a static penalty, so any single-objective optimizer can be used:

        f(x) + penalty * (sum_i max(g_i(x), 0) + sum_j max(|h_j(x)| - tolerance, 0))

    With the default penalty, solutions are effectively compared by feasibility
    first: feasible solutions by objective and infeasible ones by violation.

    """

    # Replaces constraint values that are undefined (e.g., division by zero)
    _undefined = 1e6

    def __init__(
        self,
        penalty: Union[float, int] = 1e10,
        tolerance: Union[float, int] = 1e-4,
        env: Optional[Environment] = None,
    ) -> None:
        """Initialization method.

        Args:
            penalty: Penalty coefficient of the constraint violation. Use 0 to ignore
                the constraints.
            tolerance: Tolerance of the equality constraints.
            env: Environment that runs the problem. Defaults to numpy / float64.

        """

        for name, value in (("penalty", penalty), ("tolerance", tolerance)):
            if not isinstance(value, (float, int)):
                raise e.TypeError(f"`{name}` should be a float or integer")
            if value < 0:
                raise e.ValueError(f"`{name}` should be >= 0")

        super().__init__(env)

        self.penalty = penalty
        self.tolerance = tolerance

    def objective(self, x: Any) -> Any:
        """Evaluates the objective without penalties (see `evaluate` for the shapes)."""
        f, _, _, single = self._solve(x)

        return f[0] if single else f

    def constraints(self, x: Any) -> Tuple[Any, Any]:
        """Evaluates the constraints.

        Args:
            x: One or several solutions (see `evaluate` for the shapes).

        Returns:
            (Tuple[Any, Any]): Inequality constraints g(x) <= 0 and equality
                constraints h(x) = 0, with one column per constraint.

        """

        _, g, h, single = self._solve(x)

        return (g[0], h[0]) if single else (g, h)

    def violation(self, x: Any) -> Any:
        """Evaluates the mean constraint violation, which is zero if `x` is feasible."""
        _, g, h, single = self._solve(x)
        v = self._total_violation(g, h) / max(1, g.shape[1] + h.shape[1])

        return v[0] if single else v

    def _total_violation(self, g: Any, h: Any) -> Any:
        """Sum of the violations of every constraint, with shape (N,)."""
        xp = self.xp

        return xp.sum(xp.maximum(g, 0.0), axis=1) + xp.sum(
            xp.maximum(xp.abs(h) - self.tolerance, 0.0), axis=1
        )

    def _solve(self, x: Any) -> Tuple[Any, Any, Any, bool]:
        """Objective (N,), constraints (N, p) and (N, q), and if `x` was single."""
        X, single = self._as_batch(self._to_backend(x))

        return (*self._evaluate_all(X), single)

    def _evaluate_all(self, X: Any) -> Tuple[Any, Any, Any]:
        """Evaluates a batch, replacing the undefined constraint values."""
        xp = self.xp

        # Divisions by zero and roots of negative numbers are handled below
        with np.errstate(all="ignore"):
            f, g, h = self._problem(X, xp)

        columns = []
        for c in (g, h):
            c = xp.stack(c, axis=1) if isinstance(c, (list, tuple)) and c else c
            if c is None or len(c) == 0:
                c = xp.zeros((X.shape[0], 0), dtype=X.dtype)
            c = xp.nan_to_num(c, nan=self._undefined, posinf=self._undefined)
            columns.append(c)

        return (f, *columns)

    def _evaluate(self, X, xp):
        f, g, h = self._evaluate_all(X)

        return f + self.penalty * self._total_violation(g, h) if self.penalty else f

    @abstractmethod
    def _problem(self, X: Any, xp: Any) -> Tuple[Any, Any, Any]:
        """Evaluates the objective and the constraints of a batch (N, n_variables).

        Returns:
            (Tuple[Any, Any, Any]): Objective of shape (N,), inequality constraints and
                equality constraints. Constraints are lists of columns of shape (N,),
                arrays of shape (N, p) or None.

        """


class _MultiObjectiveBenchmark(_Benchmark):
    """Base class of the multi- and many-objective problems."""

    def pareto_front(self, n_points: int = 1000) -> Any:
        """Returns a sample of the true Pareto front.

        Linear and spherical fronts are sampled on a Das-Dennis lattice. Fronts with
        dominated parts (disconnected, mixed, ...) are oversampled, filtered and
        reduced to well-spread points; with many objectives (M > 5) their position
        space is sampled sparsely, so a few of these points may be slightly dominated.

        Args:
            n_points: Maximum number of points. Lattice-based fronts return the
                largest lattice that fits, so they may return fewer points.

        Returns:
            (Any): Points of shape (P, n_objectives) on the environment's backend.

        """

        if not isinstance(n_points, (int, np.integer)) or n_points <= 0:
            raise e.ValueError("`n_points` should be a positive integer")

        front = self._pareto_front(int(n_points))

        return self.xp.asarray(front, dtype=self.dtype)

    @abstractmethod
    def _pareto_front(self, n_points: int) -> np.ndarray:
        """Computes the front on the host, in float64, with shape (P, n_objectives)."""
