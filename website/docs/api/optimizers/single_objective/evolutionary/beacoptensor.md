---
title: BEACOPTensor
description: API reference for BEACOPTensor.
---

# `BEACOPTensor`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.eacop`

Tensorized bEACOP (NumPy / CuPy); see `BEACOP` and `_EACOPTensor`.

## Constructor

```python
BEACOPTensor(params: Optional[Dict[str, Any]] = None, **kwargs) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
| `kwargs` |  |  | Hyperparameters of `_EACOP` (`n_change`, `epsilon`, ...). |
