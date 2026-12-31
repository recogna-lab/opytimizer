---
title: NSGA2Tensor
description: API reference for NSGA2Tensor.
---

# `NSGA2Tensor`

**Module:** `opytimizer.optimizers.multi_objective.evolutionary.nsga2`

Tensorized NSGA-II, following the general tensorization methodology of:

Z. Liang, H. Li, N. Yu, K. Sun, and R. Cheng, "Bridging Evolutionary
Multiobjective Optimization and GPU Acceleration via Tensorization,"
IEEE Trans. Evol. Comput., vol. 30, no. 1, pp. 420-434, Feb. 2026.

The non-dominated sorting stops as soon as the ranked fronts hold enough survivors.

## Constructor

```python
NSGA2Tensor(params: 'dict' = None, crossover_operator=None, mutation_operator=None) -> 'None'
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

Binds the optimizer to the backend of the space.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_MultiObjectiveTensorSpace` |  | A tensorized MultiObjectiveSpace object. |

### `evaluate`

```python
evaluate(self, space: '_MultiObjectiveTensorSpace', function: 'Function') -> 'None'
```

Evaluates the initial population and computes its ranks and crowding.

Offspring are evaluated inside `update`, so this method replaces itself
with a no-op after its first call.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_MultiObjectiveTensorSpace` |  | A tensorized MultiObjectiveSpace object. |
| `function` | `Function` |  | A Function object that will be used as the objective function. |

### `update`

```python
update(self, space: '_MultiObjectiveTensorSpace', function: 'Function') -> 'None'
```

Performs one generation: creates, evaluates and selects the offspring.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_MultiObjectiveTensorSpace` |  | A tensorized MultiObjectiveSpace object. |
| `function` | `Function` |  | A Function object that will be used as the objective function. |
