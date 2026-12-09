---
title: BEACOP
description: API reference for BEACOP.
---

# `BEACOP`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.eacop`

bEACOP: base EACOP, as in the reference `bEACOP.py`.

Local searches start from the best solution whenever it changed and, otherwise,
from offspring chosen by quality and diversity. The default local search
method is Powell. As in the reference code, the second bound of each
hyper-rectangle is not clipped (relevant only for parents out of bounds).

## Constructor

```python
BEACOP(params: Optional[Dict[str, Any]] = None, **kwargs) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
| `kwargs` |  |  | Hyperparameters of `_EACOP` (`n_change`, `epsilon`, ...). |
