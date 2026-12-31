"""An evolutionary package for all common opytimizer modules.
It contains implementations of evolutionary-based optimizers.
"""

from opytimizer.optimizers.single_objective.evolutionary.aggea import AGGEA, AGGEATensor
from opytimizer.optimizers.single_objective.evolutionary.bea import BEA, BEATensor
from opytimizer.optimizers.single_objective.evolutionary.bsa import BSA
from opytimizer.optimizers.single_objective.evolutionary.ce import CE, OBCE
from opytimizer.optimizers.single_objective.evolutionary.cmaes import (
    CMAES,
    CMAESCuda,
    CMAESTensor,
)
from opytimizer.optimizers.single_objective.evolutionary.de import DE, DECuda, DETensor
from opytimizer.optimizers.single_objective.evolutionary.eacop import (
    BEACOP,
    IEACOP,
    BEACOPTensor,
    IEACOPTensor,
)
from opytimizer.optimizers.single_objective.evolutionary.ep import EP
from opytimizer.optimizers.single_objective.evolutionary.es import ES
from opytimizer.optimizers.single_objective.evolutionary.foa import FOA
from opytimizer.optimizers.single_objective.evolutionary.ga import GA
from opytimizer.optimizers.single_objective.evolutionary.gp import GP
from opytimizer.optimizers.single_objective.evolutionary.gsgp import GSGP
from opytimizer.optimizers.single_objective.evolutionary.hs import (
    GHS,
    GOGHS,
    HS,
    IHS,
    NGHS,
    SGHS,
)
from opytimizer.optimizers.single_objective.evolutionary.iwo import IWO
from opytimizer.optimizers.single_objective.evolutionary.lshade import (
    LSHADE,
    LSHADETensor,
)
from opytimizer.optimizers.single_objective.evolutionary.lsrtde import (
    LSRTDE,
    LSRTDETensor,
)
from opytimizer.optimizers.single_objective.evolutionary.rra import RRA
