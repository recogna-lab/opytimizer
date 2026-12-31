---
title: MOEADCuda
description: API reference for MOEADCuda.
---

# `MOEADCuda`

**Module:** `opytimizer.optimizers.multi_objective.evolutionary.moead`

MOEA/D with CuPy RawKernels.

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
