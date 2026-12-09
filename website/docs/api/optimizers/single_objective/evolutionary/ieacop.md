---
title: IEACOP
description: API reference for IEACOP.
---

# `IEACOP`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.eacop`

iEACOP: improved EACOP, as in the reference `iEACOP.py`.

Compared with bEACOP, it clips both bounds of each hyper-rectangle, inserts the
local-search optima into the population, switches between Powell and L-BFGS-B
when a local search fails (if `optimization_method` is None), and deactivates
the local search for n_change to 2 n_change iterations after a failure.

## Constructor

```python
IEACOP(params: Optional[Dict[str, Any]] = None, **kwargs) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
| `kwargs` |  |  | Hyperparameters of `_EACOP` (`n_change`, `epsilon`, ...). |
