import random

import numpy as np
from opytimark.markers.n_dimensional import Sphere

from opytimizer import Opytimizer
from opytimizer.core import Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.hyperheuristics.generation import ComponentBasedHyperHeuristic
from opytimizer.spaces import SearchSpace

# Random seed for experimental consistency
random.seed(0)
np.random.seed(0)

# Creates a Function object
function = Function(Sphere())

# Creates a SearchSpace object
space = SearchSpace(
    n_agents=20,
    n_variables=2,
    n_objectives=1,
    lower_bound=[-10, -10],
    upper_bound=[10, 10],
)

# Creates a ComponentBasedHyperHeuristic with the default components
# Note that each one of the 10 algorithms runs for 5 generations per iteration, i.e.,
# an iteration uses 10 * 5 * 20 = 1000 evaluations
h = ComponentBasedHyperHeuristic(
    population_size=10, crossover_rate=0.8, mutation_rate=0.2
)

# Creates an Opytimizer object
opt = Opytimizer(space, h, function)

# Runs the hyperheuristic optimization
opt.start(MaxIterations(20))

# Prints out the best agent found
print(f"Best agent position: {opt.space.best_agent.position}")
print(f"Best agent fitness: {opt.space.best_agent.fit}")
print(f"Function evaluations: {opt.n_evals}")

# Prints out the components of the best algorithm
stats = h.get_component_statistics()
print("Best algorithm:")
for component_type, component in stats["best_algorithm"]["algorithm"].items():
    print(f"  - {component_type}: {component.__name__}")
