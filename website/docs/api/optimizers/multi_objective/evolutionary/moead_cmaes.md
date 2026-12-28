---
title: MOEAD_CMAES
description: API reference for MOEAD_CMAES.
---

# `MOEAD_CMAES`

**Module:** `opytimizer.optimizers.multi_objective.evolutionary.moead`

MOEA/D-CMAES class, inherited from MOEAD_DE.

It keeps the framework of MOEA/D-DE (neighborhood, global or local update and
limited replacement), but samples the offspring of each subproblem from its own
CMA-ES. Every CMA-ES is updated with the best offspring of all subproblems, so
only one evaluation per subproblem is spent in each generation.

The initial position of each agent is the initial mean of its subproblem.

References:
    T.-C. Wang, R.-T. Liaw, and C.-K. Ting. MOEA/D using covariance matrix adaptation
    evolution strategy for complex multi-objective optimization problems.
    IEEE Congress on Evolutionary Computation (2016).

    N. Hansen. The CMA evolution strategy: a comparing review.
    Towards a new evolutionary computation (2006).

## Constructor

```python
MOEAD_CMAES(params: Optional[Dict[str, Any]] = None, mu: int = 10, sigma: Union[float, int] = 0.3, nr: int = 2, neighborhood_prob: float = 0.9, weight_vectors=None, decomposition_function: opytimizer.math.aggregation._BaseAggregation = None) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
| `mu` | `int` | `10` | Number of offspring used to update each distribution. |
| `sigma` | `Union[float, int]` | `0.3` | Initial step size, relative to the range of each variable. |
| `nr` | `int` | `2` | Maximum number of solutions replaced by each offspring. |
| `neighborhood_prob` | `float` | `0.9` | Probability of a local update. |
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

### `evaluate`

```python
evaluate(self, space: opytimizer.core.space._MultiObjectiveSpace, function: opytimizer.core.function.Function) -> None
```

Samples and evaluates the initial population.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._MultiObjectiveSpace` |  | Space containing agents and evaluation-related information. |
| `function` | `opytimizer.core.function.Function` |  | Function to evaluate the fitness of the agents. |

### `update`

```python
update(self, space: opytimizer.core.space._MultiObjectiveSpace, function: opytimizer.core.function.Function) -> None
```

Updates the population using MOEA/D-CMAES.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._MultiObjectiveSpace` |  | Space containing agents and update-related information. |
| `function` | `opytimizer.core.function.Function` |  | Function to evaluate the fitness of the agents. |
