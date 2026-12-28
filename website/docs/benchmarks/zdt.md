---
sidebar_position: 5
title: ZDT Suite
---

# ZDT Suite

Bi-objective problems with a common structure: $f_1$ only depends on $x_1$, which sets the position on the front, and $g$ only depends on the other variables, which set the distance to it. The front is reached when $g = 1$. ZDT5 is not included, since it is defined over binary strings.

```python
from opytimizer.benchmarks import ZDT1

problem = ZDT1(n_variables=30)
reference = problem.pareto_front(n_points=500)  # (500, 2)
```

| Class | Front | Variables $n$ (default) |
| --- | --- | --- |
| [`ZDT1`](#zdt1) | Convex | 30 |
| [`ZDT2`](#zdt2) | Concave | 30 |
| [`ZDT3`](#zdt3) | Disconnected, five convex parts | 30 |
| [`ZDT4`](#zdt4) | Convex, with many local fronts | 10 |
| [`ZDT6`](#zdt6) | Concave, with a non-uniform density | 10 |

## ZDT1

Problem with a convex front.

$$
\begin{aligned}
f_1(\mathbf{x}) &= x_1 \\
f_2(\mathbf{x}) &= g \left(1 - \sqrt{\frac{f_1}{g}}\right) \\
g(\mathbf{x}) &= 1 + \frac{9}{n-1} \sum_{i=2}^{n} x_i
\end{aligned}
$$

**Domain:** $x_i \in [0, 1]$. **Pareto set:** $x_1^* \in [0, 1]$ and $x_i^* = 0$ for $i \geq 2$.

**Pareto front:** $f_2 = 1 - \sqrt{f_1}$, with $f_1 \in [0, 1]$.

<ParetoFront problem="ZDT1" objectives={[2]} />

## ZDT2

Problem with a concave front, the counterpart of ZDT1.

$$
\begin{aligned}
f_1(\mathbf{x}) &= x_1 \\
f_2(\mathbf{x}) &= g \left(1 - \left(\frac{f_1}{g}\right)^2\right) \\
g(\mathbf{x}) &= 1 + \frac{9}{n-1} \sum_{i=2}^{n} x_i
\end{aligned}
$$

**Domain:** $x_i \in [0, 1]$. **Pareto set:** $x_1^* \in [0, 1]$ and $x_i^* = 0$ for $i \geq 2$.

**Pareto front:** $f_2 = 1 - f_1^2$, with $f_1 \in [0, 1]$.

<ParetoFront problem="ZDT2" objectives={[2]} />

## ZDT3

The sine makes the front disconnected, but not the space of variables.

$$
\begin{aligned}
f_1(\mathbf{x}) &= x_1 \\
f_2(\mathbf{x}) &= g \left(1 - \sqrt{\frac{f_1}{g}} - \frac{f_1}{g} \sin(10 \pi f_1)\right) \\
g(\mathbf{x}) &= 1 + \frac{9}{n-1} \sum_{i=2}^{n} x_i
\end{aligned}
$$

**Domain:** $x_i \in [0, 1]$. **Pareto set:** $x_1^*$ in five intervals of $[0, 1]$ and $x_i^* = 0$ for $i \geq 2$.

**Pareto front:** the non-dominated parts of $f_2 = 1 - \sqrt{f_1} - f_1 \sin(10 \pi f_1)$.

<ParetoFront problem="ZDT3" objectives={[2]} />

## ZDT4

The multimodal $g$ creates $21^9$ local fronts (with $n = 10$).

$$
\begin{aligned}
f_1(\mathbf{x}) &= x_1 \\
f_2(\mathbf{x}) &= g \left(1 - \sqrt{\frac{f_1}{g}}\right) \\
g(\mathbf{x}) &= 1 + 10 (n - 1) + \sum_{i=2}^{n} \left(x_i^2 - 10 \cos(4 \pi x_i)\right)
\end{aligned}
$$

**Domain:** $x_1 \in [0, 1]$ and $x_i \in [-5, 5]$ for $i \geq 2$. **Pareto set:** $x_1^* \in [0, 1]$ and $x_i^* = 0$ for $i \geq 2$.

**Pareto front:** $f_2 = 1 - \sqrt{f_1}$, with $f_1 \in [0, 1]$.

<ParetoFront problem="ZDT4" objectives={[2]} />

## ZDT6

The solutions are not uniformly distributed along the front, and their density decreases near it.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 1 - \exp(-4 x_1) \sin^6(6 \pi x_1) \\
f_2(\mathbf{x}) &= g \left(1 - \left(\frac{f_1}{g}\right)^2\right) \\
g(\mathbf{x}) &= 1 + 9 \left(\frac{1}{n-1} \sum_{i=2}^{n} x_i\right)^{0.25}
\end{aligned}
$$

**Domain:** $x_i \in [0, 1]$. **Pareto set:** $x_1^* \in [0, 1]$ and $x_i^* = 0$ for $i \geq 2$.

**Pareto front:** $f_2 = 1 - f_1^2$, with $f_1 \in [0.2807753, 1]$.

<ParetoFront problem="ZDT6" objectives={[2]} />

## References

* E. Zitzler, K. Deb, and L. Thiele, "Comparison of multiobjective evolutionary algorithms: Empirical results," *Evolutionary Computation*, vol. 8, no. 2, pp. 173-195, 2000. [doi:10.1162/106365600568202](https://doi.org/10.1162/106365600568202)
