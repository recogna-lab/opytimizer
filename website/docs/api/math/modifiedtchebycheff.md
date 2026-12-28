---
title: ModifiedTchebycheff
description: API reference for ModifiedTchebycheff.
---

# `ModifiedTchebycheff`

**Module:** `opytimizer.math.aggregation`

Tchebycheff approach that divides by the weights instead of multiplying.

The optimum of each subproblem lies along its own weight vector, so uniform
weights lead to a more uniform front.

References:
    K. Li, Q. Zhang, S. Kwong, M. Li, and R. Wang. Stable matching-based selection
    in evolutionary multiobjective optimization.
    IEEE Transactions on Evolutionary Computation (2014).

## Constructor

```python
ModifiedTchebycheff()
```
