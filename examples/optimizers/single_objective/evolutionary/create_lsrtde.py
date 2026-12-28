from opytimizer.optimizers.single_objective.evolutionary import LSRTDE

# One should declare a hyperparameters object based
# on the desired algorithm that will be used
params = {"MAX_NFE": 10000, "H": 5, "k_p": 3.0, "N_min": 4}

# Creates a LSRTDE optimizer
o = LSRTDE(params=params)
