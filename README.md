<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
  <img src="assets/logo.png" width="180" alt="Opytimizer logo">
</picture>

# Opytimizer

**From evolution strategies to many-objective optimization. One API, from CPU to GPU.**

[![Latest release](https://img.shields.io/github/release/recogna-lab/opytimizer.svg)](https://github.com/recogna-lab/opytimizer/releases)
[![DOI](http://img.shields.io/badge/DOI-10.5281/zenodo.4594294-006DB9.svg)](https://doi.org/10.5281/zenodo.4594294)
[![Build status](https://img.shields.io/github/actions/workflow/status/recogna-lab/opytimizer/build-publish-to-pypi.yml?branch=main)](https://github.com/recogna-lab/opytimizer/actions/workflows/build-publish-to-pypi.yml)
[![Open issues](https://img.shields.io/github/issues/recogna-lab/opytimizer.svg)](https://github.com/recogna-lab/opytimizer/issues)
[![License](https://img.shields.io/github/license/recogna-lab/opytimizer.svg)](https://github.com/recogna-lab/opytimizer/blob/main/LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

[Documentation](https://recogna-lab.github.io/opytimizer/docs) ·
[Quick start](#quick-start) ·
[Choosing a method](#which-optimizer-should-i-use) ·
[Benchmarks](https://recogna-lab.github.io/opytimizer/docs/benchmarks) ·
[Examples](examples)

<img src="assets/showcase.gif" width="820" alt="PSO searching for the minimum of the Rastrigin function, and RVEA converging to the Pareto front of DTLZ2">

</div>

Opytimizer is a Python library to **solve, compare and create** metaheuristics. It is made for those who need to optimize a function without gradients, for researchers who need a fair experiment, and for anyone with an idea for a new algorithm.

```bash
pip install opytimizer
```

It requires Python 3.10+. The GPU is optional, and needs [CuPy](https://docs.cupy.dev/en/stable/install.html).

## Quick start

A task has three pieces: a **space** (where to search), an **optimizer** (how to search) and a **function** (what to minimize).

```python
import numpy as np

from opytimizer import Opytimizer
from opytimizer.core import Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace


def sphere(x):
    return np.sum(x**2)


# 20 agents, 2 variables and 1 objective, between -10 and 10
space = SearchSpace(20, 2, 1, [-10, -10], [10, 10])

opt = Opytimizer(space, PSO(), Function(sphere))
opt.start(MaxIterations(100))

print(opt.space.best_agent.position, opt.space.best_agent.fit)
```

Opytimizer always **minimizes**. To maximize a function, return its negative value.

## What's inside

| Family | Some of the methods |
| --- | --- |
| Evolutionary | GA, ES, EP, DE, CMA-ES, L-SHADE, L-SRTDE |
| Swarm intelligence | PSO and its variants, ACO |
| Probabilistic models | UMDA, Cross-Entropy Method |
| Local and exhaustive search | Simulated Annealing, Hill Climbing, Grid Search |
| Genetic Programming | Typed trees, for formulas and programs |
| Multi and many objectives | NSGA-II, NSGA-III, SPEA2, MOEA/D (with DE and CMA-ES), RVEA, KnEA |
| Hyper-heuristics | Selection, adaptive, hybrid and component-based |

The [taxonomy](https://recogna-lab.github.io/opytimizer/docs/concepts/optimizers-taxonomy) lists them all. Around them, you will find:

- **161 benchmark problems**, in 10 suites: classic functions, CEC 2017, CEC 2022, ZDT, DTLZ, WFG, ZCAT, and the real-world CEC 2011, CEC 2020 RC and RE. Each one is [documented with its equations](https://recogna-lab.github.io/opytimizer/docs/benchmarks), and the multi-objective ones have interactive Pareto fronts.
- **6 types of search space**: real vectors, [boolean](https://recogna-lab.github.io/opytimizer/docs/guides/boolean-optimization), grids, [hypercomplex numbers](https://recogna-lab.github.io/opytimizer/docs/guides/hyper-complex-optimization), trees and graphs.
- **CPU and GPU**: [tensorized optimizers](https://recogna-lab.github.io/opytimizer/docs/guides/gpu-acceleration) and benchmarks run on NumPy or CuPy, according to the `Environment`.
- **Tools for experiments**: [quality metrics](https://recogna-lab.github.io/opytimizer/docs/guides/multi-objective-metrics) (exact hypervolume, IGD and others), histories, callbacks, [checkpoints](https://recogna-lab.github.io/opytimizer/docs/guides/checkpoints-and-resuming) and export to [IOHprofiler](https://recogna-lab.github.io/opytimizer/docs/guides/exporting-to-iohprofiler).
- **Plots** in [Matplotlib or Plotly](https://recogna-lab.github.io/opytimizer/docs/guides/visualization), from convergence to parallel coordinates.

## Compare algorithms fairly

Stop by number of **evaluations**, instead of iterations, and every algorithm has the same budget, whatever its population size. Here, three of them run 10 times on a CEC 2022 function:

```python
import numpy as np

from opytimizer import Opytimizer
from opytimizer.benchmarks import CEC2022F4
from opytimizer.core import Function
from opytimizer.core.stopping import MaxEvaluations
from opytimizer.optimizers.single_objective.evolutionary import CMAES, LSHADE
from opytimizer.optimizers.single_objective.swarm import PSO
from opytimizer.spaces import SearchSpace

BUDGET = 20_000
problem = CEC2022F4(10)

# Number of agents and constructor of each algorithm
algorithms = {
    "PSO": (50, PSO),
    "CMA-ES": (50, CMAES),
    "L-SHADE": (180, lambda: LSHADE(MAX_NFE=BUDGET)),
}

for name, (n_agents, create) in algorithms.items():
    errors = []
    for seed in range(10):
        np.random.seed(seed)
        space = SearchSpace(n_agents, 10, 1, problem.lower_bound, problem.upper_bound)
        opt = Opytimizer(
            space, create(), Function(problem), enable_logging=False, show_progress=False
        )
        opt.start(MaxEvaluations(BUDGET))
        errors.append(opt.space.best_agent.fit.item() - problem.optimal_value)

    print(f"{name:8} median error: {np.median(errors):.2f}")
```

```text
PSO      median error: 15.92
CMA-ES   median error: 2.98
L-SHADE  median error: 4.66
```

One function and default parameters are enough for an example, not for a conclusion: use a whole suite and a statistical test in your study.

## Create your own optimizer

Inherit from `Optimizer` and write how the agents move. Evaluations, bounds, histories, plots and stopping criteria already work:

```python
import numpy as np

from opytimizer.core import Optimizer


class LocalSampling(Optimizer):
    """Samples around the best solution, with steps that shrink over time."""

    def __init__(self, params=None):
        super().__init__()
        self.sigma = 1.0
        self.decay = 0.95
        self.build(params)

    def update(self, space):
        for agent in space.agents:
            noise = np.random.normal(0, self.sigma, agent.position.shape)
            agent.position = space.best_agent.position + noise
        self.sigma *= self.decay
```

Use it as any other: `Opytimizer(space, LocalSampling({"sigma": 2.0}), function)`. The [complete guide](https://recogna-lab.github.io/opytimizer/docs/guides/custom-optimizer) explains the other methods that you can override.

## Gallery

| | |
| :---: | :---: |
| <img src="assets/gallery_front.png" width="400" alt="Pareto front with 3 objectives"><br>Pareto front in 3D | <img src="assets/gallery_many.png" width="400" alt="Fronts with 6 objectives in parallel coordinates"><br>Six objectives in parallel coordinates |
| <img src="assets/gallery_convergence.png" width="400" alt="Convergence of PSO, DE and CMA-ES"><br>Convergence of several optimizers | <img src="assets/gallery_tree.png" width="400" alt="Expression tree"><br>Formula found by Genetic Programming |

These images, and the animation at the top, come from [this script](website/scripts/generate_showcase.py).

## Which optimizer should I use?

No optimizer is the best one for every problem, but these are reasonable starting points:

| Your problem | Try first | Guide |
| --- | --- | --- |
| Continuous variables | `DE`, `PSO`, `CMAES` | [Standard optimization](https://recogna-lab.github.io/opytimizer/docs/guides/standard-optimization) |
| Continuous, limited number of evaluations | `LSHADE`, `LSRTDE` | [Stopping criteria](https://recogna-lab.github.io/opytimizer/docs/concepts/stopping-criteria) |
| Binary variables | `UMDA`, `BPSO` | [Boolean optimization](https://recogna-lab.github.io/opytimizer/docs/guides/boolean-optimization) |
| Constraints | Any optimizer, with `ConstrainedFunction` | [Constrained optimization](https://recogna-lab.github.io/opytimizer/docs/guides/constrained-optimization) |
| 2 or 3 objectives | `NSGA2`, `SPEA2`, `MOEAD` | [Multi-objective optimization](https://recogna-lab.github.io/opytimizer/docs/guides/multi-objective-optimization) |
| More than 3 objectives | `NSGA3`, `RVEA`, `KnEA` | [Decomposition](https://recogna-lab.github.io/opytimizer/docs/guides/multi-objective-decomposition) |
| Formulas and programs | `GP`, `GSGP` | [Genetic Programming](https://recogna-lab.github.io/opytimizer/docs/guides/genetic-programming) |
| Large populations on the GPU | `PSOTensor`, `DECuda`, `LSHADETensor`, `NSGA2Tensor` | [GPU acceleration](https://recogna-lab.github.io/opytimizer/docs/guides/gpu-acceleration) |

## A note on metaphor-based algorithms

> **The presence of an algorithm in Opytimizer is neither an endorsement nor a recommendation.**

The literature has a large number of algorithms described by metaphors of animals, physical phenomena and social behavior, cataloged by the [Evolutionary Computation Bestiary](https://fcampelo.github.io/EC-Bestiary/). The metaphor itself is not the problem: PSO also came from one, and is now established and studied mathematically. The problem is when it hides known ideas behind a new vocabulary, or replaces the evidence that the method works.

Many of the original papers have ambiguous formulations and no public code, and an executable version makes it easier to recognize a known method in disguise and to compare it with established ones. Where a paper is ambiguous, our code is one interpretation of it.

If you are choosing a method, prefer the ones in [the table above](#which-optimizer-should-i-use). If you are studying a metaphor-based one, compare it with them under the same budget. We recommend reading:

* K. Sörensen. *Metaheuristics—the metaphor exposed*. International Transactions in Operational Research (2015). [doi:10.1111/itor.12001](https://doi.org/10.1111/itor.12001)
* C. Aranha et al. *Metaphor-based metaheuristics, a call for action: the elephant in the room*. Swarm Intelligence (2022). [doi:10.1007/s11721-021-00202-9](https://doi.org/10.1007/s11721-021-00202-9)
* C. L. Camacho-Villalón, M. Dorigo and T. Stützle. *Exposing the grey wolf, moth-flame, whale, firefly, bat, and antlion algorithms: six misleading optimization techniques inspired by bestial metaphors*. International Transactions in Operational Research (2023). [doi:10.1111/itor.13176](https://doi.org/10.1111/itor.13176)
* F. Campelo and C. Aranha. *Lessons from the Evolutionary Computation Bestiary*. Artificial Life (2023). [doi:10.1162/artl_a_00402](https://doi.org/10.1162/artl_a_00402)

## More examples

<details>
<summary><b>Multi-objective optimization, with metrics and plots</b></summary>

```python
from opytimizer import Opytimizer
from opytimizer.benchmarks import ZDT1
from opytimizer.core import Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.math.metrics import IGD
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2
from opytimizer.spaces import SearchSpace
from opytimizer.utils.operators import PolynomialMutation
from opytimizer.visualization import plot_agents, plot_pareto_front_evolution

problem = ZDT1(n_variables=30)

space = SearchSpace(
    n_agents=100,
    n_variables=problem.n_variables,
    n_objectives=problem.n_objectives,
    lower_bound=problem.lower_bound,
    upper_bound=problem.upper_bound,
)
optimizer = NSGA2(mutation_operator=PolynomialMutation(rate=1 / problem.n_variables))

opt = Opytimizer(space, optimizer, Function(problem), save_history=True)
opt.start(MaxIterations(250), metrics=[IGD(problem.pareto_front(500))])

print(f"IGD: {opt.history.igd[-1]:.4f}")

plot_agents(opt.space.pareto_front, title="NSGA-II: ZDT1").show()
plot_pareto_front_evolution(
    opt.history.pareto_front, iterations=[50, 100, 150, 200, 250]
).show()
```

<img src="assets/pareto_front.png" width="400" alt="Final Pareto front"> <img src="assets/pareto_front_evolution.png" width="400" alt="Evolution of the Pareto front">

</details>

<details>
<summary><b>The whole population on the GPU</b></summary>

It requires an NVIDIA GPU and [CuPy](https://docs.cupy.dev/en/stable/install.html). Use `Environment("numpy", "float32")` to run the same code on the CPU.

```python
from opytimizer import Opytimizer
from opytimizer.benchmarks import DTLZ2
from opytimizer.core import Environment, Function
from opytimizer.core.stopping import MaxIterations
from opytimizer.math.metrics import HV, IGD
from opytimizer.optimizers.multi_objective.evolutionary import NSGA2Tensor
from opytimizer.spaces import SearchSpace

env = Environment("cupy", "float32")
problem = DTLZ2(n_objectives=3, env=env)

space = SearchSpace(
    300,
    problem.n_variables,
    problem.n_objectives,
    problem.lower_bound,
    problem.upper_bound,
    env=env,
    tensorized=True,
)

opt = Opytimizer(space, NSGA2Tensor(), Function(problem), save_history=True)
opt.start(
    MaxIterations(250),
    metrics=[IGD(problem.pareto_front(1000)), HV(reference_point=[1.1] * 3)],
    metrics_every=25,
)
```

</details>

<details>
<summary><b>Integrations with machine learning libraries</b></summary>

The [`examples/integrations`](examples/integrations) folder tunes models of [PyTorch](https://github.com/pytorch/pytorch), [Scikit-Learn](https://github.com/scikit-learn/scikit-learn), [TensorFlow](https://github.com/tensorflow/tensorflow), [Learnergy](https://github.com/gugarosa/learnergy), [NALP](https://github.com/gugarosa/NALP) and [OPFython](https://github.com/gugarosa/OPFython).

</details>

The [guides](https://recogna-lab.github.io/opytimizer/docs) cover the other features, and the [`examples`](examples) folder has scripts for most of them.

## Citation

If Opytimizer helps your research, please cite us:

```bibtex
@misc{rosa2019opytimizer,
    title={Opytimizer: A Nature-Inspired Python Optimizer},
    author={Gustavo H. de Rosa and Douglas Rodrigues and João P. Papa},
    year={2019},
    eprint={1912.13002},
    archivePrefix={arXiv},
    primaryClass={cs.NE}
}
```

## Contributing

Found a bug, or an implementation that differs from its paper? [Open an issue](https://github.com/recogna-lab/opytimizer/issues). To work on the code, clone the repository and run:

```bash
pip install -e .
pytest tests
```

If Opytimizer is useful to you, consider leaving a ⭐ on [GitHub](https://github.com/recogna-lab/opytimizer): it makes the library better known and helps it reach more people who may need it.

Opytimizer is maintained by [Recogna](https://recogna.tech/) and released under the [Apache 2.0 license](LICENSE).
