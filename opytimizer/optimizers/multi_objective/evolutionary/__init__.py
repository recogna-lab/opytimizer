"""An evolutionary package for all common opytimizer modules.
It contains implementations of evolutionary-based optimizers.
"""

from opytimizer.optimizers.multi_objective.evolutionary.knea import KnEA
from opytimizer.optimizers.multi_objective.evolutionary.moce import MOCE, OBMOCE
from opytimizer.optimizers.multi_objective.evolutionary.moead import (
    MOEAD,
    MOEAD_CMAES,
    MOEAD_DE,
    MOEAD_OnePlusOneCMA,
    MOEADCuda,
    MOEADTensor,
)
from opytimizer.optimizers.multi_objective.evolutionary.nsga2 import (
    NSGA2,
    NSGA2Cuda,
    NSGA2Tensor,
)
from opytimizer.optimizers.multi_objective.evolutionary.nsga3 import NSGA3
from opytimizer.optimizers.multi_objective.evolutionary.rvea import (
    RVEA,
    RVEACuda,
    RVEATensor,
)
from opytimizer.optimizers.multi_objective.evolutionary.spea2 import SPEA2
