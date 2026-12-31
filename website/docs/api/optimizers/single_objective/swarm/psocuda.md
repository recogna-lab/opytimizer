---
title: PSOCuda
description: API reference for PSOCuda.
---

# `PSOCuda`

**Module:** `opytimizer.optimizers.single_objective.swarm.pso`

A PSOCuda class, inherited from Optimizer and TensorizedOptimizer.

PSO with CuPy RawKernels. The velocities and the positions are updated by a single
kernel, which also generates its own random numbers, so no random array is stored
or read. A second one updates the personal bests, and a third one the global best.

Nothing is copied to the host during the optimization, and `cupy.random.seed`
makes the runs reproducible.

References:
    J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
    Parallel random numbers: As easy as 1, 2, 3.
    International Conference for High Performance Computing (2011).

## Constructor

```python
PSOCuda(params: Optional[Dict[str, Any]] = None, **kwargs) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | — |
| `kwargs` |  |  | — |

## Methods

### `compile`

```python
compile(self, space: opytimizer.core.space._SingleObjectiveTensorSpace) -> None
```

Compiles additional information that is used by this optimizer.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | — |

### `evaluate`

```python
evaluate(self, space: opytimizer.core.space._SingleObjectiveTensorSpace, function: opytimizer.core.function.Function) -> None
```

Evaluates the search space according to the objective function.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | A Space object that will be evaluated. |
| `function` | `opytimizer.core.function.Function` |  | A Function object serving as an objective function. |

### `update`

```python
update(self, space: opytimizer.core.space._SingleObjectiveTensorSpace) -> None
```

Wraps Particle Swarm Optimization over all agents and variables.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | — |
