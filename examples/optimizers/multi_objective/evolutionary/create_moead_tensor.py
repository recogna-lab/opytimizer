from opytimizer.optimizers.multi_objective.evolutionary import MOEADCuda, MOEADTensor
from opytimizer.utils.reference_vectors import das_dennis

# Creates the weight vectors, one per subproblem
weights, n_agents = das_dennis(3, 12)

# Creates a MOEADTensor optimizer, which runs on both NumPy and CuPy
o = MOEADTensor(weight_vectors=weights, neighborhood_size=20)

# Creates a MOEADCuda optimizer, which is faster but requires CuPy
o = MOEADCuda(weight_vectors=weights, neighborhood_size=20)
