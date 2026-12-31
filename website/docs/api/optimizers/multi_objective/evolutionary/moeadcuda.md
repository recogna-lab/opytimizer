---
title: MOEADCuda
description: API reference for MOEADCuda.
---

# `MOEADCuda`

**Module:** `opytimizer.optimizers.multi_objective.evolutionary.moead`

MOEA/D with CuPy RawKernels. The mating selection, the crossover and the mutation
run in a single kernel, which also generates its own random numbers, and the
replacement of the neighbors runs in two others.

The kernels cover the SBX, the polynomial mutation and the aggregation functions of
the library. Any other operator or aggregation function runs as in `MOEADTensor`.

References:
    J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
    Parallel random numbers: As easy as 1, 2, 3.
    International Conference for High Performance Computing (2011).

## Constructor

```python
MOEADCuda(params: Optional[Dict[str, Any]] = None, crossover_operator=None, mutation_operator=None, weight_vectors=None, decomposition_method: opytimizer.math.aggregation._BaseAggregation = None, neighborhood_size: int = None) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | — |
| `crossover_operator` |  | `None` | — |
| `mutation_operator` |  | `None` | — |
| `weight_vectors` |  | `None` | — |
| `decomposition_method` | `opytimizer.math.aggregation._BaseAggregation` | `None` | — |
| `neighborhood_size` | `int` | `None` | — |

## Methods

### `compile`

```python
compile(self, space: opytimizer.core.space._MultiObjectiveTensorSpace, **kwargs) -> None
```

Compiles additional information that is used by this optimizer.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._MultiObjectiveTensorSpace` |  | — |
| `kwargs` |  |  | — |
