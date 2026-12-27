"""Optimization entry point.
"""

import copy
import time
from abc import abstractmethod
from inspect import signature
from typing import Any, Dict, List, Optional, Tuple, Union

import dill
import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core.function import Function
from opytimizer.core.optimizer import (
    MultiObjectiveOptimizer,
    Optimizer,
    TensorizedMultiObjectiveOptimizer,
    TensorizedOptimizer,
)
from opytimizer.core.space import (
    _MultiObjectiveSpace,
    _MultiObjectiveTensorSpace,
    _SingleObjectiveSpace,
    _SingleObjectiveTensorSpace,
)
from opytimizer.core.stopping import MaxIterations, _StoppingCriterion, _StoppingVessel
from opytimizer.math.metrics import _BaseMetric
from opytimizer.utils import logging
from opytimizer.utils.callback import Callback, CallbackVessel
from opytimizer.utils.exception import BudgetExhausted
from opytimizer.utils.history import History

logger = logging.get_logger(__name__)

# Callback hooks that run between `evaluate` and `update`, and the other way around
_HOOKS_BEFORE_UPDATE = (
    "on_evaluate_after",
    "on_iteration_end",
    "on_iteration_begin",
    "on_update_before",
)
_HOOKS_BEFORE_EVALUATE = ("on_update_after", "on_evaluate_before")


class _BaseRunner:
    """Shared pipeline: evaluate -> loop(update -> evaluate -> dump) -> finalize."""

    def __init__(
        self,
        space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace],
        optimizer: Optimizer,
        function: Function,
        save_agents: bool = False,
        save_history: bool = False,
        enable_logging: bool = True,
        show_progress: bool = True,
    ) -> None:
        """Initialization method.

        Args:
            space: Space object that holds the agents.
            optimizer: Optimizer object that updates the agents.
            function: Function object that evaluates the agents.
            save_agents: Whether every agent should be stored in the history.
            save_history: Whether the history should be dumped every iteration.
            enable_logging: Whether the library logs (console and file) during the
                creation of the runner and `start`. Disabling it avoids the disk
                writes of the log file inside the optimization loop.
            show_progress: Whether progress bars are drawn during `start`. Disabling
                it also avoids the device -> host copies made to draw the postfix.

        """

        self.enable_logging = enable_logging
        self._tracked_agents = None
        self.show_progress = show_progress

        with logging.disabled(not enable_logging):
            logger.info("Creating class: %s.", self.__class__.__name__)
            self._ensure_space(space, optimizer)

            self.space = space
            self.optimizer = optimizer
            sync_method = getattr(optimizer, "sync", None)
            self.sync_optimizer = (
                sync_method if callable(sync_method) else (lambda *args, **kwargs: None)
            )
            self.optimizer.compile(space=space)
            self.function = function
            self.save_history = save_history
            self.history = History(save_agents=save_agents)
            self.iteration = 0
            self.total_iterations = 0

            logger.debug(
                "Space: %s | Optimizer: %s | Function: %s.",
                self.space,
                self.optimizer,
                self.function,
            )
            logger.info("Class created.")

    @property
    def space(
        self,
    ) -> Union[
        _SingleObjectiveSpace,
        _MultiObjectiveSpace,
        _SingleObjectiveTensorSpace,
        _MultiObjectiveTensorSpace,
    ]:
        return self._space

    @space.setter
    def space(self, space):
        if not space.built:
            raise e.BuildError("`space` should be built before using Opytimizer")
        self._space = space

    @property
    def optimizer(self) -> Optimizer:
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer: Optimizer) -> None:
        if not optimizer.built:
            raise e.BuildError("`optimizer` should be built before using Opytimizer")
        self._optimizer = optimizer

    @property
    def function(self) -> Function:
        return self._function

    @function.setter
    def function(self, function: Function) -> None:
        if not function.built:
            raise e.BuildError("`function` should be built before using Opytimizer")
        self._function = function

    @property
    def history(self) -> History:
        return self._history

    @history.setter
    def history(self, history: History) -> None:
        if not isinstance(history, History):
            raise e.TypeError("`history` should be a History")
        self._history = history

    @property
    def iteration(self) -> int:
        return self._iteration

    @iteration.setter
    def iteration(self, iteration: int) -> None:
        if not isinstance(iteration, int):
            raise e.TypeError("`iteration` should be an integer")
        if iteration < 0:
            raise e.ValueError("`iteration` should be >= 0")
        self._iteration = iteration

    @property
    def total_iterations(self) -> int:
        return self._total_iterations

    @total_iterations.setter
    def total_iterations(self, total_iterations: int) -> None:
        if not isinstance(total_iterations, int):
            raise e.TypeError("`total_iterations` should be an integer")
        if total_iterations < 0:
            raise e.ValueError("`total_iterations` should be >= 0")
        self._total_iterations = total_iterations

    @property
    def n_evals(self) -> int:
        """Evaluations of the current task."""
        return self.function.n_calls

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_signature_cache", None)
        return state

    def _arg_names(self, method) -> Tuple[str, ...]:
        """Parameter names of `method`, memoized."""
        cache = self.__dict__.setdefault("_signature_cache", {})
        key = getattr(method, "__func__", method)
        names = cache.get(key)
        if names is None:
            names = tuple(signature(method).parameters)
            cache[key] = names

        return names

    @property
    def evaluate_args(self) -> List[Any]:
        return [getattr(self, v) for v in self._arg_names(self.optimizer.evaluate)]

    @property
    def update_args(self) -> List[Any]:
        return [getattr(self, v) for v in self._arg_names(self.optimizer.update)]

    @property
    def metrics(self) -> Optional[Union[List[_BaseMetric], _BaseMetric]]:
        return self._metrics

    @metrics.setter
    def metrics(self, m: Optional[Union[List[_BaseMetric], _BaseMetric]]) -> None:
        if isinstance(m, _BaseMetric):
            self._metrics = [m]
        elif isinstance(m, List):
            if all(isinstance(m_i, _BaseMetric) for m_i in m):
                self._metrics = m
        elif m is None:
            self._metrics = None
        else:
            raise e.TypeError(
                "`metrics` should be an instance or a list of `BaseMetric` instances."
            )

    def _ensure_space(
        self,
        space: Union[
            _SingleObjectiveSpace,
            _SingleObjectiveTensorSpace,
            _MultiObjectiveSpace,
            _MultiObjectiveTensorSpace,
        ],
        optimizer: Union[
            Optimizer,
            MultiObjectiveOptimizer,
            TensorizedOptimizer,
            TensorizedMultiObjectiveOptimizer,
        ],
    ):
        """Ensure that the chosen space configuration is valid."""
        is_tensorized_optimizer = isinstance(
            optimizer, (TensorizedOptimizer, TensorizedMultiObjectiveOptimizer)
        )
        is_tensorized_space = isinstance(
            space, (_SingleObjectiveTensorSpace, _MultiObjectiveTensorSpace)
        )

        if is_tensorized_optimizer and not is_tensorized_space:
            msg = "The optimizer requires a tensorized space. Please set tensorized=True in the space configuration."
            logger.error(msg)
            raise TypeError(msg)

        if not is_tensorized_optimizer and is_tensorized_space:
            msg = "Standard optimizers cannot process a tensorized space. Use a TensorizedOptimizer or set tensorized=False."
            logger.error(msg)
            raise TypeError(msg)

    def evaluate(self, callbacks: CallbackVessel) -> None:
        """Runs the optimizer's `evaluate` surrounded by the callback hooks."""
        # Arguments are resolved once per phase (they used to be re-resolved for
        # the before-hook, the call itself and the after-hook).
        args = self.evaluate_args
        callbacks.on_evaluate_before(*args)
        self._discard_changed_agents()
        self.optimizer.evaluate(*args)
        self._track_agents(callbacks, _HOOKS_BEFORE_UPDATE)
        callbacks.on_evaluate_after(*args)

    def update(self, callbacks: CallbackVessel) -> None:
        """Runs the optimizer's `update` (with hooks) and clips agents to the bounds."""
        args = self.update_args
        callbacks.on_update_before(*args)
        is_changed = len(self._changed_agents()) > 0
        # An optimizer with its own `evaluate` may leave marks of a previous update
        self.space._evaluated = None
        self.optimizer.update(*args)
        if is_changed:
            # The update started from outdated fitness values
            self.space._evaluated = None
        self._track_agents(callbacks, _HOOKS_BEFORE_EVALUATE)
        callbacks.on_update_after(*args)
        self.space.clip_by_bound()

    def _track_agents(self, callbacks: CallbackVessel, hooks: Tuple[str, ...]) -> None:
        """Copies the population if a callback is able to change it in the given hooks.

        Nothing is read back from the device: tensorized optimizers evaluate `space.X`
        by themselves, and agents stored on the device are always evaluated again.
        """
        self._tracked_agents = None
        if isinstance(
            self.space, (_SingleObjectiveTensorSpace, _MultiObjectiveTensorSpace)
        ) or not callbacks.overrides(*hooks):
            return

        if self.space.env.use_cuda:
            self.space._evaluated = None
            return

        self._tracked_agents = {
            id(agent): (agent, agent.position.copy(), copy.copy(agent.fit))
            for agent in self.space.agents
        }

    def _changed_agents(self) -> List[Any]:
        """Agents that were replaced or modified since `_track_agents`."""
        if self._tracked_agents is None:
            return []

        changed = []
        for agent in self.space.agents:
            _, position, fit = self._tracked_agents.get(id(agent), (None, None, None))
            if (
                position is None
                or not np.array_equal(agent.position, position)
                or not np.array_equal(agent.fit, fit)
            ):
                changed.append(agent)

        return changed

    def _discard_changed_agents(self) -> None:
        """Makes `evaluate` run again on the agents changed after `update`."""
        if self.space._evaluated is not None:
            for agent in self._changed_agents():
                self.space._evaluated[1].pop(id(agent), None)

    def _synchronize_device(self) -> None:
        """Blocks until all queued GPU work has finished (no-op on the CPU)."""
        env = getattr(self.space, "env", None)
        if env is not None and env.use_cuda:
            env.xp.cuda.Device().synchronize()

    def _compute_metrics(self) -> Optional[Dict]:
        """Computes the iteration metrics (None means nothing was refreshed)."""
        pass

    def _finalize_after_loop(self) -> None:
        """Hook executed once after the main loop ends normally."""
        pass

    @abstractmethod
    def _dump_history(self, **kwargs) -> None:
        """Persist the iteration state to ``self.history``."""

    @abstractmethod
    def _set_postfix(self, stopping_vessel: _StoppingVessel, **kwargs) -> None:
        """Update the progress-bar postfix for this iteration."""

    @abstractmethod
    def _finalize_after_budget_exhaustion(self) -> None:
        """Ensure consistent state when the evaluation budget is exhausted."""

    def start(
        self,
        stopping_criteria=None,
        callbacks: Optional[List[Callback]] = None,
        metrics: Optional[Union[List[_BaseMetric], _BaseMetric]] = None,
        metrics_every: int = 1,
    ) -> None:
        """Start the optimization task.

        Args:
            stopping_criteria: Stopping criterion or list of criteria.
            callbacks: Optional callbacks.
            metrics: Multi-objective metrics, computed on the Pareto front.
            metrics_every: Refresh the Pareto front and the metrics only every
                this many iterations (multi-objective runs). With `metrics_every=1`
                behaviour is unchanged. The final front is always computed at the end.
        """

        # `getattr` keeps runners pickled before these flags existed loadable
        with logging.disabled(not getattr(self, "enable_logging", True)):
            self._start(stopping_criteria, callbacks, metrics, metrics_every)

    def _start(
        self,
        stopping_criteria,
        callbacks: Optional[List[Callback]],
        metrics: Optional[Union[List[_BaseMetric], _BaseMetric]],
        metrics_every: int,
    ) -> None:
        """Runs the optimization task (see `start` for the arguments)."""

        logger.info("Starting optimization task.")
        self.n_iterations = getattr(stopping_criteria, "n", None)

        if stopping_criteria is None:
            stopping_criteria = [MaxIterations(250)]
        elif isinstance(stopping_criteria, _StoppingCriterion):
            stopping_criteria = [stopping_criteria]

        stopping_vessel = _StoppingVessel(stopping_criteria)
        callbacks = CallbackVessel(callbacks)
        self.metrics = metrics
        self.metrics_every = max(1, int(metrics_every))
        start = time.time()

        self.function.n_calls = 0
        self.function.observers = []
        self.space._evaluated = None
        self.space._evaluated_calls = None
        self._tracked_agents = None
        callbacks.on_task_begin(self)
        self.evaluate(callbacks)
        # Without progress bars, `set_postfix` / `update_pbars` become no-ops, so
        # the displayed values are never copied back from the device
        if getattr(self, "show_progress", True):
            stopping_vessel.init_pbars()
        try:
            while not stopping_vessel.should_stop(self):
                self.total_iterations += 1
                callbacks.on_iteration_begin(self.total_iterations, self)

                self.update(callbacks)
                self.evaluate(callbacks)

                stopping_vessel.update_pbars(self)
                metric_values = self._compute_metrics()

                self._set_postfix(stopping_vessel, metric_values=metric_values)
                self._dump_history(metric_values=metric_values)

                callbacks.on_iteration_end(self.total_iterations, self)

            stopping_vessel.update_pbars(self)
            self._finalize_after_loop()

        except BudgetExhausted:
            logger.info(
                "Evaluation budget exhausted at %d calls. "
                "Finalizing with current population.",
                self.n_evals,
            )
            self._finalize_after_budget_exhaustion()

        finally:
            stopping_vessel.close_pbars()

        # Drain the GPU queue BEFORE stopping the clock
        self._synchronize_device()
        opt_time = time.time() - start
        self.sync_optimizer(self.space)
        callbacks.on_task_end(self)

        self.history.dump(time=opt_time)

        logger.info("Optimization task ended.")
        logger.info("It took %s seconds.", opt_time)

    def save(self, file_path: str) -> None:
        """Serializes the whole runner (space, optimizer, history) with dill."""
        with open(file_path, "wb") as f:
            dill.dump(self, f)

    @classmethod
    def load(cls, file_path: str) -> "_BaseRunner":
        """Loads a runner previously saved with `save`."""
        with open(file_path, "rb") as f:
            return dill.load(f)


class _SingleObjectiveRunner(_BaseRunner):
    """Pipeline for problems with a single objective function."""

    def _dump_history(self, **kwargs) -> None:
        if self.save_history:

            self.history.dump(
                agents=self.space.agents,
                best_agent=self.space.best_agent,
            )

    def _display_fitness(self) -> Any:
        """Best fitness as a host float, for the progress bar only."""
        fit = self.space.best_agent.fit
        if hasattr(fit, "get"):
            # CuPy scalar: this is a blocking device -> host copy.
            fit = fit.get()

        arr = np.asarray(fit)
        return float(arr.reshape(-1)[0]) if arr.size == 1 else fit

    def _set_postfix(self, stopping_vessel: _StoppingVessel, **kwargs) -> None:
        # Passed as a callable: it is only evaluated when the postfix is really
        # drawn (time-throttled), so a GPU run does not synchronize every iteration.
        stopping_vessel.set_postfix(fitness=self._display_fitness)

    def _finalize_after_budget_exhaustion(self) -> None:
        # Nothing extra needed — history already has the latest state.
        pass


class _MultiObjectiveRunner(_BaseRunner):
    """Pipeline for problems with multiple objective functions."""

    def _refresh_pareto_front(self) -> None:
        """Recomputes the Pareto front and records the iteration it refers to."""
        self.space.update_pareto_front(_xp=self.space.env.xp)
        self._front_iteration = self.total_iterations

    def _pareto_front_size(self) -> int:
        front = self.space.pareto_front
        # Tensorized spaces store the front as an (X, F) tuple, so `len(front)`
        # would always be 2 there; the number of solutions is `len(X)`.
        return len(front[0]) if isinstance(front, tuple) else len(front)

    def _compute_metrics(self) -> Optional[Dict]:
        """Refreshes the front and computes the metrics every `metrics_every` iterations.

        Returns:
            (Optional[Dict]): Metric values ({} without metrics), or None when the
                front was not refreshed in this iteration.

        """

        needs_front = bool(self.metrics) or self.save_history
        if not needs_front or self.total_iterations % self.metrics_every:
            return None

        self._refresh_pareto_front()
        if not self.metrics:
            return {}

        return {
            metric.name.lower(): metric(self.space.pareto_front)
            for metric in self.metrics
        }

    def _finalize_after_loop(self) -> None:
        if getattr(self, "_front_iteration", None) != self.total_iterations:
            self._refresh_pareto_front()

    def _dump_history(self, metric_values: Optional[Dict], **kwargs) -> None:
        if metric_values is None:
            # Front/metrics were not refreshed in this iteration.
            return

        if self.save_history:
            self.history.dump(
                agents=self.space.agents,
                pareto_front=self.space.pareto_front,
                **metric_values,
            )
        # Formatting a metric held on the GPU forces a device -> host copy, so it
        # is skipped altogether when the logging system is disabled
        if logger.disabled:
            return

        logger.to_file(f"Pareto front size: {self._pareto_front_size()}")

        for name, value in metric_values.items():
            logger.to_file(f"{name}: {value}")

    def _set_postfix(
        self, stopping_vessel: _StoppingVessel, metric_values: Dict, **kwargs
    ) -> None:
        if metric_values:
            stopping_vessel.set_postfix(**metric_values)

    def _finalize_after_budget_exhaustion(self) -> None:
        self.space.update_pareto_front(_xp=self.space.env.xp)
        self.history.dump(
            agents=self.space.agents,
            pareto_front=self.space.pareto_front,
        )


class Opytimizer:
    """Factory that builds the runner matching the number of objectives."""

    def __new__(
        cls,
        space: Union[_SingleObjectiveSpace, _MultiObjectiveSpace],
        optimizer: Optimizer,
        function: Function,
        save_agents: bool = False,
        save_history: bool = False,
        enable_logging: bool = True,
        show_progress: bool = True,
    ) -> _BaseRunner:
        """Creates a single- or multi-objective runner.

        Args:
            space: Space object that holds the agents.
            optimizer: Optimizer object that updates the agents.
            function: Function object that evaluates the agents.
            save_agents: Whether every agent should be stored in the history.
            save_history: Whether the history should be dumped every iteration.
            enable_logging: Whether the library logs (console and file) while the
                runner is created and during `start`.
            show_progress: Whether progress bars are drawn during `start`.

        Returns:
            (_BaseRunner): The runner that executes the optimization task.

        """

        runner_cls = (
            _SingleObjectiveRunner if space.n_objectives == 1 else _MultiObjectiveRunner
        )
        return runner_cls(
            space,
            optimizer,
            function,
            save_agents,
            save_history,
            enable_logging,
            show_progress,
        )

    @classmethod
    def load(cls, file_path: str) -> _BaseRunner:
        """Loads a runner previously saved with `save`."""
        with open(file_path, "rb") as f:
            return dill.load(f)
