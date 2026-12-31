---
title: NSGA2Cuda
description: API reference for NSGA2Cuda.
---

# `NSGA2Cuda`

**Module:** `opytimizer.optimizers.multi_objective.evolutionary.nsga2`

NSGA-II with CuPy RawKernels.

The tournaments, the crossover and the mutation run in a single kernel, which also
generates its own random numbers. The survivors are the same of `NSGA2Tensor` for
the same offspring. Operators other than the SBX and the polynomial mutation of the
library run as in `NSGA2Tensor`.

References:
    J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
    Parallel random numbers: As easy as 1, 2, 3.
    International Conference for High Performance Computing (2011).

## Constructor

```python
NSGA2Cuda(params: 'dict' = None, crossover_operator=None, mutation_operator=None) -> 'None'
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `dict` | `None` | Contains key-value parameters to the meta-heuristics. |
| `crossover_operator` |  | `None` | Tensorized crossover operator applied to the parents. |
| `mutation_operator` |  | `None` | Tensorized mutation operator applied to the children. |

## Methods

### `compile`

```python
compile(self, space: '_MultiObjectiveTensorSpace') -> 'None'
```

Binds the optimizer to the space and compiles the kernels.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_MultiObjectiveTensorSpace` |  | A tensorized MultiObjectiveSpace object. |

### `evaluate`

```python
evaluate(self, space: '_MultiObjectiveTensorSpace', function: 'Function') -> 'None'
```

Evaluates the initial population and computes its ranks and crowding.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_MultiObjectiveTensorSpace` |  | A tensorized MultiObjectiveSpace object. |
| `function` | `Function` |  | A Function object that will be used as the objective function. |
