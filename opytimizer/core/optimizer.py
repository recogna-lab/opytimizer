"""Optimizer.
"""

import copy
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core.agent import Agent
from opytimizer.core.function import Function
from opytimizer.core.space import (
    _MultiObjectiveSpace,
    _MultiObjectiveTensorSpace,
    _SingleObjectiveSpace,
    _SingleObjectiveTensorSpace,
)
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


def _to_host(array: Any) -> np.ndarray:
    """Returns `array` as a host numpy array"""
    return array.get() if hasattr(array, "get") else np.asarray(array)


class Optimizer:
    """An Optimizer class that holds meta-heuristics-related properties
    and methods.

    """

    def __init__(self) -> None:
        """Initialization method."""

        self.algorithm = self.__class__.__name__
        self.params = {}

        self.built = False

    @property
    def algorithm(self) -> str:
        """str: Algorithm's name."""

        return self._algorithm

    @algorithm.setter
    def algorithm(self, algorithm: str) -> None:
        if not isinstance(algorithm, str):
            raise e.TypeError("`algorithm` should be a string")

        self._algorithm = algorithm

    @property
    def built(self) -> bool:
        """Indicates whether the optimizer is built."""

        return self._built

    @built.setter
    def built(self, built: bool) -> None:
        if not isinstance(built, bool):
            raise e.TypeError("`built` should be a boolean")

        self._built = built

    @property
    def params(self) -> Dict[str, Any]:
        """Key-value parameters."""

        return self._params

    @params.setter
    def params(self, params: Dict[str, Any]) -> None:
        if not isinstance(params, dict):
            raise e.TypeError("`params` should be a dictionary")

        self._params = params

    def build(self, params: Dict[str, Any]) -> None:
        """Builds the object by creating its parameters.

        Args:
            params: Key-value parameters to the meta-heuristic.

        """

        if params:
            self.params = params

            for k, v in params.items():
                setattr(self, k, v)

        self.built = True

        logger.debug(
            "Algorithm: %s | Custom Parameters: %s | Built: %s.",
            self.algorithm,
            str(params),
            self.built,
        )

    def compile(
        self,
        space: Union[
            _SingleObjectiveSpace,
            _SingleObjectiveTensorSpace,
            _MultiObjectiveSpace,
            _MultiObjectiveTensorSpace,
        ],
    ) -> None:
        """Compiles additional information that is used by this optimizer.

        This method is called before the optimization procedure and makes sure
        that the additional variable is available as a property.

        """

        pass

    def _mark_evaluated(
        self,
        space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace],
        function: Function,
        agents: Optional[List[Agent]] = None,
    ) -> None:
        """Declares that the fitness of the agents matches their positions.

        It should be called at the end of an `update` that already evaluates the
        agents, so that the next `evaluate` does not spend evaluations on them again.
        Marked positions should lie within the bounds, as agents are clipped
        after `update`.

        Args:
            space: Space containing the agents.
            function: Function that was used to evaluate them.
            agents: Agents that are up to date. Defaults to the whole population.

        """

        # An update without any evaluation is not marked, otherwise a run that stops
        # on evaluations could never end
        n_calls = getattr(function, "n_calls", None)
        if n_calls is not None and n_calls == space._evaluated_calls:
            return

        agents = space.agents if agents is None else agents
        space._evaluated = (function, {id(agent): agent for agent in agents})

    def _is_evaluated(
        self,
        space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace],
        function: Function,
        agent: Agent,
    ) -> bool:
        """Checks whether the fitness of an agent is already up to date."""

        if space._evaluated is None:
            return False

        last_function, agents = space._evaluated

        return last_function is function and id(agent) in agents

    def _finish_evaluation(
        self,
        space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace],
        function: Function,
    ) -> None:
        """Discards the marks, which are only valid for a single `evaluate`."""

        space._evaluated = None
        space._evaluated_calls = getattr(function, "n_calls", None)

    def evaluate(
        self,
        space: Union[_SingleObjectiveSpace, _SingleObjectiveTensorSpace],
        function: Function,
    ) -> None:
        """Evaluates the search space according to the objective function.

        Agents that were already evaluated by `update` are not evaluated again
        (see `_mark_evaluated`).

        If you need a specific evaluate method, please re-implement
        it on child's class.

        Also, note that function only accept arguments that are
        found on Opytimizer class.

        Args:
            space: A Space object that will be evaluated.
            function: A Function object serving as an objective function.

        """

        for agent in space.agents:
            if not self._is_evaluated(space, function, agent):
                agent.fit = function(agent.position)

            if agent.fit < space.best_agent.fit:
                space.best_agent.position = copy.deepcopy(agent.position)
                space.best_agent.fit = copy.deepcopy(agent.fit)
                space.best_agent.ts = int(time.time())

        self._finish_evaluation(space, function)

    def update(
        self,
        space: Union[
            _SingleObjectiveSpace,
            _SingleObjectiveTensorSpace,
            _MultiObjectiveSpace,
            _MultiObjectiveTensorSpace,
        ],
        function: Function,
    ) -> None:
        """Updates the agents' position array.

        As each child has a different procedure of update, you will need
        to implement it directly on its class.


        """

        pass


class MultiObjectiveOptimizer(Optimizer):
    """A MultiObjectiveOptimizer class that holds multi-objective meta-heuristics-related
    properties and methods.

    """

    def __init__(self) -> None:
        """Initialization method."""

        super().__init__()

    def evaluate(
        self,
        space: Union[_MultiObjectiveSpace, _MultiObjectiveTensorSpace],
        function: Function,
    ) -> None:
        """Evaluates the search space according to the objective function.

        Args:
            space: A Space object that will be evaluated.
            function: A Function object serving as an objective function.

        """

        for agent in space.agents:
            if not self._is_evaluated(space, function, agent):
                agent.fit = function(agent.position).flatten()

        self._finish_evaluation(space, function)


class TensorizedOptimizer:
    def sync(self, space: _SingleObjectiveTensorSpace) -> None:
        """
        Converts tensorized population to Opytimizer's default structure.
        """
        xp = space.env.xp
        X_host = _to_host(space.X)
        F_host = _to_host(space.F)

        for i, agent in enumerate(space.agents):
            agent.position[:] = X_host[i].reshape(agent.position.shape)
            agent.fit = float(F_host[i])

        best_position = _to_host(self.global_best_position).reshape(
            space.best_agent.position.shape
        )

        if xp.__name__ == "cupy":
            space.best_agent.position = best_position

            # `best_agent.fit` is a device scalar on the CuPy path.
            fit = space.best_agent.fit
            space.best_agent.fit = fit.get() if hasattr(fit, "get") else fit

        else:
            space.best_agent.position[:] = best_position


class TensorizedMultiObjectiveOptimizer:
    def _compute_fit(
        self, space: _MultiObjectiveTensorSpace, function: Function, X: Any
    ) -> Any:
        """Evaluates the solutions `X` in the precision of the space."""
        xp = space.env.xp.__wrapped__
        fit = xp.asarray(function(X, xp=xp), dtype=space.env.dtype)

        expected_shape = (X.shape[0], space.n_objectives)
        if fit.shape != expected_shape:
            raise e.SizeError(
                f"The objective function should return the shape {expected_shape} "
                f"(n_agents, n_objectives), but it returned {fit.shape}"
            )

        return fit

    def sync(self, space: _MultiObjectiveTensorSpace):
        """
        Converts tensorized population to Opytimizer's default structure.
        """
        X_host = _to_host(space.X)
        F_host = _to_host(space.F)

        for i, agent in enumerate(space.agents):
            agent.position[:] = X_host[i].reshape(agent.position.shape)
            agent.fit[:] = F_host[i]
