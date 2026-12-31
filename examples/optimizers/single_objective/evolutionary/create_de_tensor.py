from opytimizer.optimizers.single_objective.evolutionary import DECuda, DETensor

# One should declare a hyperparameters object based
# on the desired algorithm that will be used
params = {"CR": 0.9, "F": 0.7}

# Creates a DETensor optimizer, which runs on both NumPy and CuPy
o = DETensor(params=params)

# Creates a DECuda optimizer, which is faster but requires CuPy
o = DECuda(params=params)
