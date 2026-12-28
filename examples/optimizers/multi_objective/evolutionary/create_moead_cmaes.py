from opytimizer.optimizers.multi_objective.evolutionary import MOEAD_CMAES
from opytimizer.utils.reference_vectors import das_dennis

# Generates one weight vector per agent
weights, n_agents = das_dennis(n_objectives=2, n_partitions=99)

# One should declare a hyperparameters object based
# on the desired algorithm that will be used
params = {"mu": 10, "sigma": 0.3, "nr": 2, "neighborhood_prob": 0.9}

# Creates a MOEA/D-CMAES optimizer
o = MOEAD_CMAES(params=params, weight_vectors=weights)
