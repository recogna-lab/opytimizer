"""Single- and Multi-objective functions.
"""

import inspect
from typing import Any, Callable, List, Union

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class Function:
    """A Function class used to hold single-objective or multi-objective functions."""

    def __init__(self, pointer: callable, budget: int = None) -> None:
        """Initialization method.

        Args:
            pointer: Pointer to a function or list of functions that will return the fitness value(s).
            budget: Maximum number of evaluations. A call that would exceed it raises `BudgetExhausted`
                    without evaluating.

        """

        logger.info("Creating class: Function.")

        self.pointer = pointer

        if hasattr(pointer, "__name__"):
            self.name = pointer.__name__
        else:
            self.name = pointer.__class__.__name__

        self.n_calls = 0
        self.budget = budget  # None = unlimited

        # Callables that receive (x, fitness, n_calls) after every call
        self.observers = []

        self.built = True

        logger.debug("Function: %s | Built: %s.", self.name, self.built)
        logger.info("Class created.")

    def __call__(self, x: Any, xp: Any = None) -> np.ndarray:
        """Callable to avoid using the `pointer` property.

        Args:
            x: Array of positions.
            xp: numpy or cupy object

        Returns:
            (np.ndarray): Function fitness value(s).

        """

        tensorized = xp is not None
        self._register_calls(x, tensorized)

        if xp is None:
            xp = np

        result = self.pointer(x)
        result = xp.asarray(result)

        # Keep fitness in the same floating dtype as the population.
        if (
            tensorized
            and hasattr(x, "dtype")
            and x.dtype.kind == "f"
            and result.dtype.kind == "f"
            and result.dtype != x.dtype
        ):
            result = result.astype(x.dtype, copy=False)

        self._notify(x, result)

        return result

    def _register_calls(self, x: Any, tensorized: bool = False) -> None:
        """Adds the candidate solutions held by `x` to `n_calls`.

        Args:
            x: A single solution, of shape (n_variables,) or (n_variables, n_dimensions),
                a tree, or a batch of solutions stacked along the first axis.
            tensorized: Whether `x` comes from a tensorized optimizer.

        """

        ndim = getattr(x, "ndim", 0)
        is_batch = ndim == 3 or (tensorized and ndim == 2)
        n_solutions = x.shape[0] if is_batch else 1

        if self.budget is not None and self.n_calls + n_solutions > self.budget:
            raise e.BudgetExhausted(
                f"{self.n_calls} of {self.budget} evaluations used, "
                f"{n_solutions} more requested"
            )

        self.n_calls += n_solutions

    def _notify(self, x: Any, fitness: Any) -> None:
        """Hands an evaluated solution (or batch) and its fitness to the observers."""
        for observer in self.observers:
            observer(x, fitness, self.n_calls)

    def _accepts_one_arg(self, fn: Callable) -> bool:
        try:
            sig = inspect.signature(fn)
        except (e.ValueError, e.TypeError):
            return False

        try:
            sig.bind(None)  # accepts 1 positional argument
        except e.TypeError:
            return False

        return True

    @property
    def budget(self):
        return self._budget

    @budget.setter
    def budget(self, budget):
        if budget is not None:
            if not isinstance(budget, int):
                raise e.TypeError("`budget` should be an integer")
            if budget <= 0:
                raise e.ValueError("`budget` should be > 0")

        self._budget = budget

    @property
    def pointer(self) -> callable:
        """callable: Points to the actual function."""

        return self._pointer

    @pointer.setter
    def pointer(self, pointer: Union[Callable, List[Callable]]) -> None:
        items = pointer if isinstance(pointer, list) else [pointer]

        if not items or not all(callable(p) for p in items):
            raise e.TypeError("`pointer` should be a callable or a list of callables")

        if not all(self._accepts_one_arg(p) for p in items):
            raise e.TypeError("`pointer` callables should receive exactly one argument")

        if isinstance(pointer, list):
            funcs = list(pointer)

            def multi_objective(x):
                return np.array([f(x) for f in funcs])

            multi_objective.functions = funcs
            # Callable instances (e.g., benchmark classes) do not have `__name__`
            multi_objective.__name__ = ", ".join(
                getattr(f, "__name__", f.__class__.__name__) for f in funcs
            )

            self._pointer = multi_objective
        else:
            self._pointer = pointer

    @property
    def name(self) -> str:
        """Name of the function."""

        return self._name

    @name.setter
    def name(self, name: str) -> None:
        if not isinstance(name, str):
            raise e.TypeError("`name` should be a string")

        self._name = name

    @property
    def built(self) -> bool:
        """Indicates whether the function is built."""

        return self._built

    @built.setter
    def built(self, built: bool) -> None:
        self._built = built
