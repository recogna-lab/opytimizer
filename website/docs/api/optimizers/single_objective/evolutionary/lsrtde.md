---
title: LSRTDE
description: API reference for LSRTDE.
---

# `LSRTDE`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.lsrtde`

References:
    V. Stanovov and E. Semenkin, "Success Rate-based Adaptive Differential Evolution L-SRTDE for CEC 2024 Competition,"
    2024 IEEE Congress on Evolutionary Computation (CEC), Yokohama, Japan, 2024.

## Constructor

```python
LSRTDE(params: 'Dict' = None, MAX_NFE: 'int' = 100, H: 'int' = 5, k_p: 'float' = 3.0, N_min: 'int' = 4)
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
compile(self, space: '_SingleObjectiveSpace', **kwargs)
```

Compiles additional information that is used by this optimizer.

This method is called before the optimization procedure and makes sure
that the additional variable is available as a property.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_SingleObjectiveSpace` |  | — |
| `kwargs` |  |  | — |

### `update`

```python
update(self, space: '_SingleObjectiveSpace', function: 'Function')
```

Updates the agents' position array.

As each child has a different procedure of update, you will need
to implement it directly on its class.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `_SingleObjectiveSpace` |  | — |
| `function` | `Function` |  | — |
