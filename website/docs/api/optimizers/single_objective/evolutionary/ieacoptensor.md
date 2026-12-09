---
title: IEACOPTensor
description: API reference for IEACOPTensor.
---

# `IEACOPTensor`

**Module:** `opytimizer.optimizers.single_objective.evolutionary.eacop`

Tensorized iEACOP (NumPy / CuPy); see `IEACOP` and `_EACOPTensor`.

## Constructor

```python
IEACOPTensor(params: Optional[Dict[str, Any]] = None, **kwargs) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, Any]]` | `None` | Contains key-value parameters to the meta-heuristics. |
| `kwargs` |  |  | Hyperparameters of `_EACOP` (`n_change`, `epsilon`, ...). |
