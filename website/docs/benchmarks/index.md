---
sidebar_position: 0
sidebar_label: Overview
title: Benchmark Definitions
---

# Benchmark Definitions

This section has the mathematical definition of every problem of `opytimizer.benchmarks`. All of them are minimized. To learn how to use them in an optimization task, see [Benchmark Problems](../concepts/benchmarks.md) and the [guide](../guides/benchmark-problems.md).

## Synthetic Problems

| Suite | Classes | Objectives | Problems |
| --- | --- | --- | --- |
| [Classic](./classic.md) | `Sphere`, `Rastrigin`, `Ackley`, ... | 1 | 24 |
| [CEC 2017](./cec2017.md) | `CEC2017F1`, `CEC2017F3`-`CEC2017F30` | 1 | 29 |
| [CEC 2022](./cec2022.md) | `CEC2022F1`-`CEC2022F12` | 1 | 12 |
| [ZDT](./zdt.md) | `ZDT1`-`ZDT4`, `ZDT6` | 2 | 5 |
| [DTLZ](./dtlz.md) | `DTLZ1`-`DTLZ7` | $M \geq 2$ | 7 |
| [WFG](./wfg.md) | `WFG1`-`WFG9` | $M \geq 2$ | 9 |
| [ZCAT](./zcat.md) | `ZCAT1`-`ZCAT20` | $M \geq 2$ | 20 |

The functions of the CEC suites share the operations and base functions described in [CEC Building Blocks](./cec-building-blocks.md).

## Real-World Problems

| Suite | Classes | Objectives | Problems |
| --- | --- | --- | --- |
| [RE](./re.md) | `RE21`-`RE91` | 2 to 9 | 16 |
| [CEC 2011](./cec2011.md) | `CEC2011F1`-`CEC2011F20` | 1 | 20 |
| [CEC 2020 RC](./cec2020-rc.md) | `CEC2020RC15`-`CEC2020RC33` | 1, constrained | 19 |

The number of variables and the domain are part of each real-world problem, so only the environment is chosen by the user. Their optima are generally unknown, and the best values or approximations reported in the literature are provided instead.

## Pareto Fronts

Every multi-objective problem is shown with its ideal Pareto front, as in this example:

<ParetoFront problem="DTLZ7" />

* **Rotate or move:** drag the chart, or use the arrow keys after clicking on it.
* **Zoom:** scroll after clicking on the chart, pinch it, or use the `+` and `-` buttons. **Reset** goes back to the initial view.
* **Read a point:** hover it to see the values of its objectives.
* **Number of objectives:** the scalable problems have their fronts with $M = 2$ and $M = 3$.
* **More than three objectives:** choose the objective of each axis, or see all of them at once, with one line per solution.

The fronts of the synthetic problems are samples of the true front, and those of the RE suite are the approximations published by its authors. The points are those returned by `pareto_front()`, and can be downloaded from the link below each chart. The same call provides the front with any number of points and, in the scalable problems, of objectives:

```python
from opytimizer.benchmarks import DTLZ7

DTLZ7(n_objectives=5).pareto_front(n_points=2000)
```
