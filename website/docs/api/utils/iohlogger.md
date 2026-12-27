---
title: IOHLogger
description: API reference for IOHLogger.
---

# `IOHLogger`

**Module:** `opytimizer.utils.ioh`

Writes single-objective runs in the IOHprofiler format. Create one logger per algorithm and pass `logger.run(...)` to the callbacks of each `start`.

## Constructor

```python
IOHLogger(root: str | os.PathLike, algorithm: str, suite: str = 'opytimizer', algorithm_info: str = '', folder: str = None, relative_to_optimum: bool = False, store_positions: bool = False) -> None
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `root` | `str \| os.PathLike` |  | Directory that receives the folder of this logger. |
| `algorithm` | `str` |  | Name of the algorithm, used to group the runs in the analysis. |
| `suite` | `str` | `'opytimizer'` | Name of the benchmark suite. |
| `algorithm_info` | `str` | `''` | Additional information about the algorithm. |
| `folder` | `str` | `None` | Name of the folder. Defaults to the name of the algorithm. |
| `relative_to_optimum` | `bool` | `False` | Whether f(x) - f* is stored instead of f(x). |
| `store_positions` | `bool` | `False` | Whether the positions of the stored rows are also written. |

## Methods

### `run`

```python
run(self, instance: int = 1, function_id: int = None, function_name: str = None, **attributes: float) -> Callback
```

Creates the callback that records one run.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `instance` | `int` | `1` | Instance of the problem. |
| `function_id` | `int` | `None` | Number of the function in its suite. It is only optional for the CEC benchmarks, which define it. |
| `function_name` | `str` | `None` | Name of the function. Defaults to the name of the `Function`. |
| `attributes` | `float` |  | Numeric attributes of the run, such as `seed=0`. |
