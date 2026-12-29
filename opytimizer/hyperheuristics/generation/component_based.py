"""Component-Based Hyperheuristic implementation.
"""

import copy
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import opytimizer.utils.exception as e
from opytimizer.core.function import Function
from opytimizer.core.hyperheuristic import HyperHeuristic
from opytimizer.core.optimizer import Optimizer
from opytimizer.core.space import _Space
from opytimizer.utils import logging

logger = logging.get_logger(__name__)


class ComponentBasedHyperHeuristic(HyperHeuristic):
    """A Component-Based Hyperheuristic that combines different
    components from various optimization algorithms.

    This hyperheuristic generates new algorithms by selecting and
    combining different components (initialization, selection,
    variation, etc.) from existing algorithms.

    At every iteration, each generated algorithm runs for a few generations from the
    current agents, and the agents of the best algorithm are kept. Hence, an iteration
    uses `population_size * N_GENERATIONS * n_agents` evaluations of the function. The
    first one also evaluates the agents created by the initialization components.

    The components have the following signatures, and any of them can be omitted:

    - `initialization(space)`: changes the positions of `space.agents` (it is only used
      in the first iteration, as the next ones continue from the current agents);
    - `selection(agents)`: returns a list of agents to be used as parents;
    - `crossover(parent1, parent2)`: returns the positions of two offspring;
    - `mutation(agent)`: changes the position of an offspring;
    - `replacement(parents, offspring)`: returns the agents of the next generation.

    It only supports single-objective problems.
    """

    # Generations performed by each algorithm in a single iteration
    N_GENERATIONS = 5

    def __init__(
        self,
        components: Optional[Dict[str, List[Callable]]] = None,
        population_size: int = 30,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.2,
        performance_metric=None,
    ) -> None:
        """Initialization method.

        Args:
            components: Dictionary of algorithm components.
            population_size: Size of the population.
            crossover_rate: Probability of crossover.
            mutation_rate: Probability of mutation.
            performance_metric: Function to evaluate the agents produced by an algorithm
                (lower is better). Defaults to their best fitness.
        """
        super().__init__(performance_metric=performance_metric)

        self.components = components or self._default_components()
        self.population_size = population_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate

        self.population = []
        self.fitness_history = []
        self.best_algorithm = None
        self.best_fitness = float("inf")

    def _default_components(self) -> Dict[str, List[Callable]]:
        """Default components for algorithm generation."""
        return {
            "initialization": [
                self._random_initialization,
                self._uniform_initialization,
                self._gaussian_initialization,
            ],
            "selection": [
                self._tournament_selection,
                self._roulette_selection,
                self._rank_selection,
            ],
            "crossover": [
                self._uniform_crossover,
                self._single_point_crossover,
                self._arithmetic_crossover,
            ],
            "mutation": [
                self._gaussian_mutation,
                self._uniform_mutation,
                self._swap_mutation,
            ],
            "replacement": [
                self._generational_replacement,
                self._elitist_replacement,
                self._steady_state_replacement,
            ],
        }

    def _random_initialization(self, space: _Space) -> None:
        """Random initialization component."""
        for agent in space.agents:
            agent.position = np.random.uniform(
                space.lb[:, np.newaxis],
                space.ub[:, np.newaxis],
                size=agent.position.shape,
            )

    def _uniform_initialization(self, space: _Space) -> None:
        """Uniform initialization component."""
        for agent in space.agents:
            agent.position = np.random.uniform(
                space.lb[:, np.newaxis],
                space.ub[:, np.newaxis],
                size=agent.position.shape,
            )

    def _gaussian_initialization(self, space: _Space) -> None:
        """Gaussian initialization component."""
        for agent in space.agents:
            mean = (space.lb + space.ub)[:, np.newaxis] / 2
            std = (space.ub - space.lb)[:, np.newaxis] / 4
            agent.position = np.random.normal(mean, std, size=agent.position.shape)
            agent.clip_by_bound()

    def _tournament_selection(
        self, agents: List[Any], tournament_size: int = 3
    ) -> List[Any]:
        """Tournament selection component."""
        selected = []
        for _ in range(len(agents)):
            tournament = random.sample(agents, min(tournament_size, len(agents)))
            winner = min(tournament, key=lambda x: x.fit)
            selected.append(winner)
        return selected

    def _roulette_selection(self, agents: List[Any]) -> List[Any]:
        """Roulette wheel selection component."""
        # The lower the fitness, the higher the probability of being selected
        worst_fitness = max(agent.fit for agent in agents)
        weights = [worst_fitness - agent.fit for agent in agents]
        total_weight = sum(weights)

        if total_weight == 0 or not np.isfinite(total_weight):
            return random.sample(agents, len(agents))

        probabilities = [weight / total_weight for weight in weights]
        selected = []
        for _ in range(len(agents)):
            selected.append(random.choices(agents, weights=probabilities)[0])
        return selected

    def _rank_selection(self, agents: List[Any]) -> List[Any]:
        """Rank-based selection component."""
        sorted_agents = sorted(agents, key=lambda x: x.fit)
        ranks = list(range(len(agents), 0, -1))
        total_rank = sum(ranks)
        probabilities = [rank / total_rank for rank in ranks]

        selected = []
        for _ in range(len(agents)):
            selected.append(random.choices(sorted_agents, weights=probabilities)[0])
        return selected

    def _uniform_crossover(self, parent1: Any, parent2: Any) -> Tuple[Any, Any]:
        """Uniform crossover component."""
        mask = np.random.random(parent1.position.shape) < 0.5
        child1 = parent1.position.copy()
        child2 = parent2.position.copy()

        child1[mask] = parent2.position[mask]
        child2[mask] = parent1.position[mask]

        return child1, child2

    def _single_point_crossover(self, parent1: Any, parent2: Any) -> Tuple[Any, Any]:
        """Single-point crossover component."""
        if len(parent1.position) < 2:
            return parent1.position.copy(), parent2.position.copy()

        point = random.randint(1, len(parent1.position) - 1)
        child1 = np.concatenate([parent1.position[:point], parent2.position[point:]])
        child2 = np.concatenate([parent2.position[:point], parent1.position[point:]])

        return child1, child2

    def _arithmetic_crossover(self, parent1: Any, parent2: Any) -> Tuple[Any, Any]:
        """Arithmetic crossover component."""
        alpha = random.random()
        child1 = alpha * parent1.position + (1 - alpha) * parent2.position
        child2 = (1 - alpha) * parent1.position + alpha * parent2.position

        return child1, child2

    def _gaussian_mutation(self, agent: Any, mutation_rate: float = 0.1) -> None:
        """Gaussian mutation component."""
        mask = np.random.random(agent.position.shape) < mutation_rate
        noise = np.random.normal(0, 0.1, agent.position.shape)
        agent.position[mask] += noise[mask]

    def _uniform_mutation(self, agent: Any, mutation_rate: float = 0.1) -> None:
        """Uniform mutation component."""
        mask = np.random.random(agent.position.shape) < mutation_rate
        values = np.random.uniform(
            agent.lb[:, np.newaxis], agent.ub[:, np.newaxis], agent.position.shape
        )
        agent.position[mask] = values[mask]

    def _swap_mutation(self, agent: Any, mutation_rate: float = 0.1) -> None:
        """Swap mutation component."""
        if len(agent.position) > 1 and random.random() < mutation_rate:
            indices = random.sample(range(len(agent.position)), 2)
            agent.position[indices] = agent.position[indices[::-1]]

    def _generational_replacement(
        self, parents: List[Any], offspring: List[Any]
    ) -> List[Any]:
        """Generational replacement component."""
        return offspring

    def _elitist_replacement(
        self, parents: List[Any], offspring: List[Any]
    ) -> List[Any]:
        """Elitist replacement component."""
        best_parent = min(parents, key=lambda x: x.fit)
        offspring[0] = best_parent
        return offspring

    def _steady_state_replacement(
        self, parents: List[Any], offspring: List[Any]
    ) -> List[Any]:
        """Steady-state replacement component."""
        all_individuals = parents + offspring
        return sorted(all_individuals, key=lambda x: x.fit)[: len(parents)]

    def _create_random_algorithm(self) -> Dict[str, Any]:
        """Create a random algorithm by combining components.

        Returns:
            (Dict[str, Any]): Algorithm configuration.
        """
        algorithm = {}
        for component_type, component_list in self.components.items():
            algorithm[component_type] = random.choice(component_list)
        return algorithm

    def _measure(self, agents: List[Any]) -> float:
        """Measure a list of agents, where lower is better.

        Args:
            agents: Evaluated agents.

        Returns:
            (float): Value of the performance metric or, by default, the best fitness.
        """
        if self.performance_metric is not None:
            return float(self.performance_metric(agents))
        return float(min(agent.fit for agent in agents))

    def _evaluate_agents(
        self, agents: List[Any], space: _Space, function: Function
    ) -> None:
        """Evaluate new agents and update the best agent of the space.

        Args:
            agents: Agents to be evaluated.
            space: Search space.
            function: Objective function.
        """
        for agent in agents:
            agent.clip_by_bound()
            agent.fit = function(agent.position)

            if agent.fit < space.best_agent.fit:
                space.best_agent.position = copy.deepcopy(agent.position)
                space.best_agent.fit = copy.deepcopy(agent.fit)
                space.best_agent.ts = int(time.time())

    def _create_agent(self, agent: Any, position: np.ndarray) -> Any:
        """Create an agent similar to another one, but with its own position.

        Args:
            agent: Agent to be copied.
            position: Position of the new agent.

        Returns:
            (Any): New agent.
        """
        new_agent = copy.copy(agent)
        new_agent.position = position.copy()
        return new_agent

    def _initialize_agents(
        self, algorithm: Dict[str, Any], space: _Space, function: Function
    ) -> List[Any]:
        """Create the initial agents of an algorithm with its initialization component.

        Args:
            algorithm: Algorithm configuration.
            space: Search space, whose agents are not modified.
            function: Objective function.

        Returns:
            (List[Any]): Evaluated agents.
        """
        original_agents = space.agents
        space.agents = [self._create_agent(a, a.position) for a in original_agents]
        try:
            algorithm["initialization"](space)
            agents = space.agents
        finally:
            space.agents = original_agents

        self._evaluate_agents(agents, space, function)
        return agents

    def _create_offspring(
        self, algorithm: Dict[str, Any], parents: List[Any]
    ) -> List[Any]:
        """Create one offspring per parent with the components of an algorithm.

        Args:
            algorithm: Algorithm configuration.
            parents: Current agents of the algorithm.

        Returns:
            (List[Any]): Offspring that still have to be evaluated.
        """
        selected = parents
        if "selection" in algorithm:
            selected = algorithm["selection"](parents)

        offspring = []
        for i in range(0, len(parents), 2):
            # The selection is allowed to return fewer agents
            pair = [selected[(i + k) % len(selected)] for k in range(2)]
            positions = [agent.position for agent in pair]
            if "crossover" in algorithm:
                positions = algorithm["crossover"](*pair)
            offspring.extend(map(self._create_agent, pair, positions))
        offspring = offspring[: len(parents)]

        if "mutation" in algorithm:
            for agent in offspring:
                algorithm["mutation"](agent)

        return offspring

    def _evaluate_algorithm(
        self, algorithm: Dict[str, Any], space: _Space, function: Function
    ) -> Tuple[float, List[Any]]:
        """Run a generated algorithm from the current agents, which are not modified.

        Args:
            algorithm: Algorithm configuration.
            space: Search space.
            function: Objective function.

        Returns:
            (Tuple[float, List[Any]]): Fitness of the algorithm, i.e., the change of the
                performance (negative when it improves), and its final agents.
        """
        agents = space.agents
        if self.iteration == 0 and "initialization" in algorithm:
            agents = self._initialize_agents(algorithm, space, function)

        for _ in range(self.N_GENERATIONS):
            offspring = self._create_offspring(algorithm, agents)
            self._evaluate_agents(offspring, space, function)

            if "replacement" in algorithm:
                agents = algorithm["replacement"](agents, offspring)
            else:
                agents = offspring

            if len(agents) != space.n_agents:
                raise e.SizeError("`replacement` should return `n_agents` agents")

        return self._measure(agents) - self._measure(space.agents), agents

    def _initialize_population(self) -> None:
        """Initialize the population with random algorithms."""
        self.population = []
        for _ in range(self.population_size):
            algorithm = self._create_random_algorithm()
            self.population.append(
                {"algorithm": algorithm, "fitness": float("inf"), "age": 0}
            )

    def _select_tournament(self) -> Dict[str, Any]:
        """Perform tournament selection.

        Returns:
            (Dict[str, Any]): Selected individual.
        """
        tournament = random.sample(self.population, min(3, len(self.population)))
        return min(tournament, key=lambda x: x["fitness"])

    def _crossover(
        self, parent1: Dict[str, Any], parent2: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Perform crossover between two parents.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            (Tuple[Dict[str, Any], Dict[str, Any]]): Two offspring.
        """
        if random.random() < self.crossover_rate:
            # Uniform crossover for algorithm components
            offspring1 = {}
            offspring2 = {}

            for component_type in self.components.keys():
                if random.random() < 0.5:
                    offspring1[component_type] = parent1["algorithm"][component_type]
                    offspring2[component_type] = parent2["algorithm"][component_type]
                else:
                    offspring1[component_type] = parent2["algorithm"][component_type]
                    offspring2[component_type] = parent1["algorithm"][component_type]

            return (
                {"algorithm": offspring1, "fitness": float("inf"), "age": 0},
                {"algorithm": offspring2, "fitness": float("inf"), "age": 0},
            )
        else:
            return parent1.copy(), parent2.copy()

    def _mutation(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        """Perform mutation on an individual.

        Args:
            individual: Individual to mutate.

        Returns:
            (Dict[str, Any]): Mutated individual.
        """
        if random.random() < self.mutation_rate:
            algorithm = individual["algorithm"].copy()

            # Mutate a random component
            component_type = random.choice(list(self.components.keys()))
            algorithm[component_type] = random.choice(self.components[component_type])

            return {
                "algorithm": algorithm,
                "fitness": float("inf"),
                "age": individual["age"] + 1,
            }
        return individual.copy()

    def compile(self, space: _Space) -> None:
        """Compile the component-based hyperheuristic.

        Args:
            space: A Space object containing meta-information.
        """
        if space.n_objectives > 1:
            raise e.ValueError(
                "`ComponentBasedHyperHeuristic` only supports single-objective spaces"
            )

        self.iteration = 0
        self.fitness_history = []
        self.best_algorithm = None
        self.best_fitness = float("inf")
        self._initialize_population()
        logger.debug(
            "Initialized component-based population with %d individuals.",
            self.population_size,
        )

    def evaluate(self, space: _Space, function: Function) -> None:
        """Evaluate the agents that were not evaluated by `update`.

        Args:
            space: A Space object that will be evaluated.
            function: A Function object serving as an objective function.
        """
        Optimizer.evaluate(self, space, function)

    def _evolve_population(self) -> None:
        """Replace the algorithms through selection, crossover, and mutation."""
        # Elitism: keep best individual
        best_individual = min(self.population, key=lambda x: x["fitness"])
        new_population = [best_individual.copy()]

        # Generate rest of population
        while len(new_population) < self.population_size:
            parent1 = self._select_tournament()
            parent2 = self._select_tournament()
            for offspring in self._crossover(parent1, parent2):
                new_population.append(self._mutation(offspring))

        # Trim population to size
        self.population = new_population[: self.population_size]

    def update(self, space: _Space, function: Function) -> None:
        """Evolve the algorithms, run them, and keep the agents of the best one.

        Args:
            space: A Space object containing agents and update-related information.
            function: A Function object serving as an objective function.
        """
        if self.iteration > 0:
            self._evolve_population()

        best_individual, best_agents = None, None
        for individual in self.population:
            individual["fitness"], agents = self._evaluate_algorithm(
                individual["algorithm"], space, function
            )
            if (
                best_individual is None
                or individual["fitness"] < best_individual["fitness"]
            ):
                best_individual, best_agents = individual, agents

        # Update best individual
        if best_individual["fitness"] < self.best_fitness:
            self.best_fitness = best_individual["fitness"]
            self.best_algorithm = best_individual.copy()

        # Record fitness history
        avg_fitness = np.mean([ind["fitness"] for ind in self.population])
        self.fitness_history.append(avg_fitness)

        # The current agents are kept when every algorithm makes them worse
        if best_individual["fitness"] <= 0:
            space.agents = best_agents
        self._mark_evaluated(space, function)

        # Increment iteration
        self.iteration += 1

    def get_component_statistics(self) -> Dict[str, Any]:
        """Get statistics about the component-based evolution.

        Returns:
            (Dict[str, Any]): Dictionary containing component statistics.
        """
        stats = super().get_statistics()
        stats.update(
            {
                "population_size": self.population_size,
                "best_fitness": self.best_fitness,
                "average_fitness": np.mean([ind["fitness"] for ind in self.population]),
                "fitness_history": self.fitness_history,
                "best_algorithm": self.best_algorithm,
                "component_types": list(self.components.keys()),
            }
        )
        return stats
