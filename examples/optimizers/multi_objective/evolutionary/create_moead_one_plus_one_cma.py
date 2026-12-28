from opytimizer.optimizers.multi_objective.evolutionary import MOEAD_OnePlusOneCMA
from opytimizer.utils.reference_vectors import das_dennis

# Generates one weight vector per agent
weights, n_agents = das_dennis(n_objectives=2, n_partitions=99)

# One should declare a hyperparameters object based
# on the desired algorithm that will be used
params = {"penalty": 1e-6}

# Creates a (1+1)-MOEA/D-CMA optimizer
o = MOEAD_OnePlusOneCMA(params=params, weight_vectors=weights)
