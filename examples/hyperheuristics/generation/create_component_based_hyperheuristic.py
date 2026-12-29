import numpy as np

from opytimizer.hyperheuristics.generation import ComponentBasedHyperHeuristic


# One should declare available components
def custom_selection(agents):
    """Custom selection component."""
    return sorted(agents, key=lambda x: x.fit)[: len(agents) // 2]


def custom_crossover(parent1, parent2):
    """Custom crossover component."""
    alpha = 0.5
    child1 = alpha * parent1.position + (1 - alpha) * parent2.position
    child2 = (1 - alpha) * parent1.position + alpha * parent2.position
    return child1, child2


def custom_mutation(agent):
    """Custom mutation component."""
    noise = np.random.normal(0, 0.1, agent.position.shape)
    agent.position += noise


components = {
    "selection": [custom_selection],
    "crossover": [custom_crossover],
    "mutation": [custom_mutation],
}

# Creates a ComponentBasedHyperHeuristic
h = ComponentBasedHyperHeuristic(
    components=components, population_size=40, crossover_rate=0.7, mutation_rate=0.15
)
