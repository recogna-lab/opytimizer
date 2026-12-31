from opytimizer.optimizers.multi_objective.evolutionary import NSGA2Cuda, NSGA2Tensor

# Creates a NSGA2Tensor optimizer, which runs on both NumPy and CuPy
o = NSGA2Tensor()

# Creates a NSGA2Cuda optimizer, which is faster but requires CuPy
o = NSGA2Cuda()
