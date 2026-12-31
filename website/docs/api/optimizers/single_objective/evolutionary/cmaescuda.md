---
title: CMAESCuda
description: API reference for CMAESCuda.
---

# `CMAESCuda`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.cmaes`

A CMAESCuda class, inherited from CMAESTensor.

CMA-ES for speed on the GPU. The covariance matrix is factorized by a Cholesky
decomposition, which is much cheaper than the eigendecomposition of `CMAESTensor`.
Its triangular factor replaces the square root of the matrix, both to sample the
population and to update the evolution path of the step size. The remaining
products are cuBLAS calls, and everything else runs in a few CuPy RawKernels, which
also generate their own random numbers.

If the covariance matrix is not numerically positive definite, the previous factor is
kept for that iteration and the diagonal of the matrix is slightly increased.

Nothing is copied to the host during the optimization, and `cupy.random.seed`
makes the runs reproducible.

References:
    O. Krause, D. R. Arbones and C. Igel.
    CMA-ES with optimal covariance update and storage complexity.
    Advances in Neural Information Processing Systems (2016).

    J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw.
    Parallel random numbers: As easy as 1, 2, 3.
    International Conference for High Performance Computing (2011).

## Constructor

```python
CMAESCuda(params: Optional[Dict[str, Any]] = None, **kwargs) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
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
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | A TensorSpace object containing meta-information. |

### `evaluate`

```python
evaluate(self, space: opytimizer.core.space._SingleObjectiveTensorSpace, function: opytimizer.core.function.Function) -> None
```

Evaluates the search space according to the objective function.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | A TensorSpace object that will be evaluated. |
| `function` | `opytimizer.core.function.Function` |  | A Function object that will be used as the objective function. |
