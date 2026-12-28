import numpy as np

from opytimizer import Opytimizer
from opytimizer.benchmarks import DTLZ2
from opytimizer.core import Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2, RVEA
from opytimizer.spaces import SearchSpace
from opytimizer.utils.reference_vectors import das_dennis
from opytimizer.visualization import (
    plot_agents,
    plot_pareto_front_comparison,
    plot_pareto_front_evolution,
)

N_GENERATIONS = 100
N_OBJECTIVES = 5

# With more than 3 objectives, the plots use parallel coordinates: each objective is a
# vertical axis and each solution is a line
problem = DTLZ2(n_objectives=N_OBJECTIVES)
reference_vectors, n_agents = das_dennis(n_objectives=N_OBJECTIVES, n_partitions=5)

results = []
for optimizer in [
    NSGA2(),
    RVEA(reference_vectors=reference_vectors, max_generations=N_GENERATIONS),
]:
    np.random.seed(0)

    space = SearchSpace(
        n_agents,
        problem.n_variables,
        problem.n_objectives,
        problem.lower_bound,
        problem.upper_bound,
    )
    opt = Opytimizer(space, optimizer, Function(problem), save_history=True)
    opt.start(MaxIterations(N_GENERATIONS))
    results.append(opt)

nsga2, rvea = results

# Final Pareto front
plot_agents(rvea.space.pareto_front, title="RVEA - DTLZ2 (5 objectives)").show()

# Pareto front at specific iterations
plot_pareto_front_evolution(
    rvea.history.pareto_front,
    title="RVEA - Pareto Front Evolution",
    iterations=[1, 50, 100],
).show()

# Pareto fronts of both optimizers, with all objectives in the same scale
plot_pareto_front_comparison(
    nsga2.space.pareto_front,
    rvea.space.pareto_front,
    title="NSGA-II x RVEA - DTLZ2 (5 objectives)",
    labels=["NSGA-II", "RVEA"],
    normalize=False,
).show()
