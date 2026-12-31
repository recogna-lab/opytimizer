---
title: DETensor
description: API reference for DETensor.
---

# `DETensor`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.de`

A DETensor class, inherited from DE.

Fully tensorized DE/rand/1/bin, which runs on both NumPy and CuPy.

Unlike `DE`, whose agents are replaced one by one, the whole population is
replaced at once: every trial of a generation is created from the population
of the previous one. `update` writes the trials to `space.X`, and `evaluate`
evaluates them and keeps the better of each agent and its trial. Hence, a
generation spends exactly one evaluation per agent.

## Constructor

```python
DETensor(params: Optional[Dict[str, Any]] = None) -> None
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

### `update`

```python
update(self, space: opytimizer.core.space._SingleObjectiveTensorSpace) -> None
```

Wraps Differential Evolution over the whole population (eq. 1-4).

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `space` | `opytimizer.core.space._SingleObjectiveTensorSpace` |  | Space containing the population. |
