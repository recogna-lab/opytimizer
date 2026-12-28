---
title: MOEAD_OnePlusOneCMA
description: API reference for MOEAD_OnePlusOneCMA.
---

# `MOEAD_OnePlusOneCMA`

**Module:** `opytimizer.optimizers.multi_objective.evolutionary.moead`

(1+1)-MOEA/D-CMA class, inherited from MultiObjectiveOptimizer.

Each subproblem is solved by its own (1+1)-CMA-ES, whose mean is the position of
the corresponding agent. Subproblems collaborate by elitist injection: each mean
may be replaced by the best offspring that belongs to its subproblem.

References:
    C. Lu, Y. Liu, and Q. Zhang. MOEA/D-CMA made better with (1+1)-CMA-ES.
    IEEE Congress on Evolutionary Computation (2024).

    C. Igel, N. Hansen, and S. Roth. Covariance matrix adaptation for
    multi-objective optimization. Evolutionary Computation (2007).

    T. Suttorp, N. Hansen, and C. Igel. Efficient covariance matrix update for
    variable metric evolution strategies. Machine Learning (2009).

## Constructor

```python
MOEAD_OnePlusOneCMA(params: Optional[Dict[str, Any]] = None, penalty: Union[float, int] = 1e-06, weight_vectors=None, decomposition_function: opytimizer.math.aggregation._BaseAggregation = None) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
| `penalty` | `Union[float, int]` | `1e-06` | Penalty coefficient for offspring sampled out of the bounds. |
| `weight_vectors` |  | `None` | Weights vector to be used, one per agent. |
| `decomposition_function` | `opytimizer.math.aggregation._BaseAggregation` | `None` | Decomposition function to be used. |

## Methods

### `compile`

```python
compile(self, space: opytimizer.core.space._MultiObjectiveSpace, **kwargs) -> None
```

Compiles additional information that is used by this optimizer.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._MultiObjectiveSpace` |  | A Space object containing meta-information. |
| `kwargs` |  |  | — |

### `update`

```python
update(self, space: opytimizer.core.space._MultiObjectiveSpace, function: opytimizer.core.function.Function) -> None
```

Updates the population using (1+1)-MOEA/D-CMA.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._MultiObjectiveSpace` |  | Space containing agents and update-related information. |
| `function` | `opytimizer.core.function.Function` |  | Function to evaluate the fitness of the agents. |
