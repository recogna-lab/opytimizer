---
title: LSRTDETensor
description: API reference for LSRTDETensor.
---

# `LSRTDETensor`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.lsrtde`

Agnostic Tensorized L-SRTDE Implementation (NumPy/CuPy).

All trials of a generation are built and evaluated at once, i.e., the newest
population is only updated at the end of the generation.

## Constructor

```python
LSRTDETensor(params: 'Dict' = None, MAX_NFE: 'int' = 100, H: 'int' = 5, k_p: 'float' = 3.0, N_min: 'int' = 4)
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Dict` | `None` | — |
| `MAX_NFE` | `int` | `100` | — |
| `H` | `int` | `5` | — |
| `k_p` | `float` | `3.0` | — |
| `N_min` | `int` | `4` | — |

## Methods

### `compile`

```python
compile(self, space: '_SingleObjectiveTensorSpace', **kwargs)
```

Compiles additional information that is used by this optimizer.

This method is called before the optimization procedure and makes sure
that the additional variable is available as a property.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_SingleObjectiveTensorSpace` |  | — |
| `kwargs` |  |  | — |

### `evaluate`

```python
evaluate(self, space: '_SingleObjectiveTensorSpace', function: 'Function')
```

Evaluates the search space according to the objective function.

Agents that were already evaluated by `update` are not evaluated again
(see `_mark_evaluated`).

If you need a specific evaluate method, please re-implement
it on child's class.

Also, note that function only accept arguments that are
found on Opytimizer class.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_SingleObjectiveTensorSpace` |  | A Space object that will be evaluated. |
| `function` | `Function` |  | A Function object serving as an objective function. |

### `update`

```python
update(self, space: '_SingleObjectiveTensorSpace', function: 'Function')
```

Updates the agents' position array.

As each child has a different procedure of update, you will need
to implement it directly on its class.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_SingleObjectiveTensorSpace` |  | — |
| `function` | `Function` |  | — |
