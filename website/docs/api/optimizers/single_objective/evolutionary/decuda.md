---
title: DECuda
description: API reference for DECuda.
---

# `DECuda`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.de`

A DECuda class, inherited from DETensor.

DE/rand/1/bin with CuPy RawKernels. The parents, the crossover and the mutation
run in a single kernel, which also generates its own random numbers, so no
random array is stored or read. The replacement runs in a second one.

Nothing is copied to the host during the optimization, and `cupy.random.seed`
makes the runs reproducible.

References:
    J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
    Parallel random numbers: As easy as 1, 2, 3.
    International Conference for High Performance Computing (2011).

## Constructor

```python
DECuda(params: Optional[Dict[str, Any]] = None) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |

## Methods

### `compile`

```python
compile(self, space: opytimizer.core.space._SingleObjectiveTensorSpace) -> None
```

Compiles additional information that is used by this optimizer.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | A TensorSpace object containing meta-information. |

### `evaluate`

```python
evaluate(self, space: opytimizer.core.space._SingleObjectiveTensorSpace, function: opytimizer.core.function.Function) -> None
```

Evaluates the initial population or the trials created by `update`,
which replace the agents that they improve.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | Space containing the population. |
| `function` | `opytimizer.core.function.Function` |  | A Function object that will be used as the objective function. |
