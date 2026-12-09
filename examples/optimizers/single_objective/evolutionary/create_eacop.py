from opytimizer.optimizers.single_objective.evolutionary import (
    BEACOP,
    IEACOP,
    BEACOPTensor,
    IEACOPTensor,
)

params = {"n_change": 20, "epsilon": 1e-3, "balance": 0.5, "n1": 1, "n2": 10}

# Creates an iEACOP optimizer (Powell / L-BFGS-B switching local search)
o = IEACOP(params=params)

# Creates a bEACOP optimizer (Powell local search)
b = BEACOP(params=params)

# Tensorized versions run the population steps as array operations (NumPy / CuPy)
o_tensor = IEACOPTensor(params=params)
b_tensor = BEACOPTensor(params=params)

n_agents = IEACOP.population_size(30)
