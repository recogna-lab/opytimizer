---
title: ComponentBasedHyperHeuristic
description: API reference for ComponentBasedHyperHeuristic.
---

# `ComponentBasedHyperHeuristic`

**Module:** `opytimizer.hyperheuristics.generation.component_based`

A Component-Based Hyperheuristic that combines different
components from various optimization algorithms.

This hyperheuristic generates new algorithms by selecting and
combining different components (initialization, selection,
variation, etc.) from existing algorithms.

At every iteration, each generated algorithm runs for a few generations from the
current agents, and the agents of the best algorithm are kept. Hence, an iteration
uses `population_size * N_GENERATIONS * n_agents` evaluations of the function. The
first one also evaluates the agents created by the initialization components.

The components have the following signatures, and any of them can be omitted:

- `initialization(space)`: changes the positions of `space.agents` (it is only used
  in the first iteration, as the next ones continue from the current agents);
- `selection(agents)`: returns a list of agents to be used as parents;
- `crossover(parent1, parent2)`: returns the positions of two offspring;
- `mutation(agent)`: changes the position of an offspring;
- `replacement(parents, offspring)`: returns the agents of the next generation.

It only supports single-objective problems.

## Constructor

```python
ComponentBasedHyperHeuristic(components: Optional[Dict[str, List[Callable]]] = None, population_size: int = 30, crossover_rate: float = 0.8, mutation_rate: float = 0.2, performance_metric=None) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `components` | `Optional[Dict[str, List[Callable]]]` | `None` | Dictionary of algorithm components. |
| `population_size` | `int` | `30` | Size of the population. |
| `crossover_rate` | `float` | `0.8` | Probability of crossover. |
| `mutation_rate` | `float` | `0.2` | Probability of mutation. |
| `performance_metric` |  | `None` | Function to evaluate the agents produced by an algorithm (lower is better). Defaults to their best fitness. |

## Methods

### `compile`

```python
compile(self, space: opytimizer.core.space._Space) -> None
```

Compile the component-based hyperheuristic.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._Space` |  | A Space object containing meta-information. |

### `evaluate`

```python
evaluate(self, space: opytimizer.core.space._Space, function: opytimizer.core.function.Function) -> None
```

Evaluate the agents that were not evaluated by `update`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._Space` |  | A Space object that will be evaluated. |
| `function` | `opytimizer.core.function.Function` |  | A Function object serving as an objective function. |

### `get_component_statistics`

```python
get_component_statistics(self) -> Dict[str, Any]
```

Get statistics about the component-based evolution.

Returns:
    (Dict[str, Any]): Dictionary containing component statistics.

### `update`

```python
update(self, space: opytimizer.core.space._Space, function: opytimizer.core.function.Function) -> None
```

Evolve the algorithms, run them, and keep the agents of the best one.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._Space` |  | A Space object containing agents and update-related information. |
| `function` | `opytimizer.core.function.Function` |  | A Function object serving as an objective function. |
