---
sidebar_position: 6
title: DTLZ Suite
---

# DTLZ Suite

Problems that scale to any number of objectives $M \geq 2$. The first $M - 1$ variables set the position on the front, and the last $k = n - M + 1$ variables set the distance $g$ to it. In the formulations, $m = 2, \dots, M$, and an empty product is 1.

```python
from opytimizer.benchmarks import DTLZ2

problem = DTLZ2(n_objectives=3)
reference = problem.pareto_front(n_points=500)  # At most 500 points
```

| Class | Front | $k$ (default) |
| --- | --- | --- |
| [`DTLZ1`](#dtlz1) | Linear, with many local fronts | 5 |
| [`DTLZ2`](#dtlz2) | Concave (sphere) | 10 |
| [`DTLZ3`](#dtlz3) | Concave (sphere), with many local fronts | 10 |
| [`DTLZ4`](#dtlz4) | Concave (sphere), with a biased density | 10 |
| [`DTLZ5`](#dtlz5) | Degenerate (curve) | 10 |
| [`DTLZ6`](#dtlz6) | Degenerate (curve), with a biased distance | 10 |
| [`DTLZ7`](#dtlz7) | Disconnected | 20 |

The domain of all variables is $x_i \in [0, 1]$. By default, $n = M + k - 1$.

## DTLZ1

The front is a hyperplane, and $g$ creates $11^k - 1$ local fronts parallel to it.

$$
\begin{aligned}
f_1(\mathbf{x}) &= \frac{1}{2} (1 + g) \prod_{i=1}^{M-1} x_i \\
f_m(\mathbf{x}) &= \frac{1}{2} (1 + g) (1 - x_{M-m+1}) \prod_{i=1}^{M-m} x_i \\
g(\mathbf{x}) &= 100 \left(k + \sum_{i=M}^{n} \left((x_i - 0.5)^2 - \cos(20 \pi (x_i - 0.5))\right)\right)
\end{aligned}
$$

**Pareto set:** $x_i^* = 0.5$ for $i \geq M$.

**Pareto front:** $\sum_{m=1}^{M} f_m = 0.5$, with $f_m \geq 0$.

<ParetoFront problem="DTLZ1" />

## DTLZ2

The front is the positive part of the unit sphere.

$$
\begin{aligned}
f_1(\mathbf{x}) &= (1 + g) \prod_{i=1}^{M-1} \cos(\theta_i) \\
f_m(\mathbf{x}) &= (1 + g) \sin(\theta_{M-m+1}) \prod_{i=1}^{M-m} \cos(\theta_i) \\
\theta_i &= \frac{\pi}{2} x_i \\
g(\mathbf{x}) &= \sum_{i=M}^{n} (x_i - 0.5)^2
\end{aligned}
$$

**Pareto set:** $x_i^* = 0.5$ for $i \geq M$.

**Pareto front:** $\sum_{m=1}^{M} f_m^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="DTLZ2" />

## DTLZ3

DTLZ2 with the distance function of DTLZ1, which creates $3^k - 1$ local fronts.

$$
\begin{aligned}
f_1(\mathbf{x}) &= (1 + g) \prod_{i=1}^{M-1} \cos(\theta_i) \\
f_m(\mathbf{x}) &= (1 + g) \sin(\theta_{M-m+1}) \prod_{i=1}^{M-m} \cos(\theta_i) \\
\theta_i &= \frac{\pi}{2} x_i \\
g(\mathbf{x}) &= 100 \left(k + \sum_{i=M}^{n} \left((x_i - 0.5)^2 - \cos(20 \pi (x_i - 0.5))\right)\right)
\end{aligned}
$$

**Pareto set:** $x_i^* = 0.5$ for $i \geq M$.

**Pareto front:** $\sum_{m=1}^{M} f_m^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="DTLZ3" />

## DTLZ4

DTLZ2 with a biased position: most of the solutions are close to the planes $f_M$-$f_1$.

$$
\begin{aligned}
f_1(\mathbf{x}) &= (1 + g) \prod_{i=1}^{M-1} \cos(\theta_i) \\
f_m(\mathbf{x}) &= (1 + g) \sin(\theta_{M-m+1}) \prod_{i=1}^{M-m} \cos(\theta_i) \\
\theta_i &= \frac{\pi}{2} x_i^{100} \\
g(\mathbf{x}) &= \sum_{i=M}^{n} (x_i - 0.5)^2
\end{aligned}
$$

**Pareto set:** $x_i^* = 0.5$ for $i \geq M$.

**Pareto front:** $\sum_{m=1}^{M} f_m^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="DTLZ4" />

## DTLZ5

With $g = 0$, all angles but the first one are constant, so the front is a curve.

$$
\begin{aligned}
f_1(\mathbf{x}) &= (1 + g) \prod_{i=1}^{M-1} \cos(\theta_i) \\
f_m(\mathbf{x}) &= (1 + g) \sin(\theta_{M-m+1}) \prod_{i=1}^{M-m} \cos(\theta_i) \\
\theta_1 &= \frac{\pi}{2} x_1 \\
\theta_i &= \frac{\pi}{4 (1 + g)} (1 + 2 g x_i) \\
g(\mathbf{x}) &= \sum_{i=M}^{n} (x_i - 0.5)^2
\end{aligned}
$$

**Pareto set:** $x_i^* = 0.5$ for $i \geq M$.

**Pareto front:** the curve of the unit sphere with $\theta_1 \in [0, \pi / 2]$ and $\theta_i = \pi / 4$ for $i \geq 2$. With more than three objectives, the problem also has non-dominated solutions outside this curve, which are not part of `pareto_front()` (Ishibuchi et al., 2016).

<ParetoFront problem="DTLZ5" />

## DTLZ6

DTLZ5 with a distance function that makes the convergence harder.

$$
\begin{aligned}
f_1(\mathbf{x}) &= (1 + g) \prod_{i=1}^{M-1} \cos(\theta_i) \\
f_m(\mathbf{x}) &= (1 + g) \sin(\theta_{M-m+1}) \prod_{i=1}^{M-m} \cos(\theta_i) \\
\theta_1 &= \frac{\pi}{2} x_1 \\
\theta_i &= \frac{\pi}{4 (1 + g)} (1 + 2 g x_i) \\
g(\mathbf{x}) &= \sum_{i=M}^{n} x_i^{0.1}
\end{aligned}
$$

**Pareto set:** $x_i^* = 0$ for $i \geq M$.

**Pareto front:** the curve of the unit sphere with $\theta_1 \in [0, \pi / 2]$ and $\theta_i = \pi / 4$ for $i \geq 2$. With more than three objectives, the problem also has non-dominated solutions outside this curve, which are not part of `pareto_front()` (Ishibuchi et al., 2016).

<ParetoFront problem="DTLZ6" />

## DTLZ7

The front has $2^{M-1}$ disconnected regions.

$$
\begin{aligned}
f_m(\mathbf{x}) &= x_m, \qquad m = 1, \dots, M - 1 \\
f_M(\mathbf{x}) &= (1 + g) \left(M - \sum_{i=1}^{M-1} \frac{f_i}{1 + g} (1 + \sin(3 \pi f_i))\right) \\
g(\mathbf{x}) &= 1 + \frac{9}{k} \sum_{i=M}^{n} x_i
\end{aligned}
$$

**Pareto set:** $x_i^* = 0$ for $i \geq M$.

**Pareto front:** the non-dominated regions of $f_M = 2 M - \sum_{i=1}^{M-1} f_i (1 + \sin(3 \pi f_i))$.

<ParetoFront problem="DTLZ7" />

## References

* K. Deb, L. Thiele, M. Laumanns, and E. Zitzler, "Scalable test problems for evolutionary multiobjective optimization," in *Evolutionary Multiobjective Optimization*, Springer, 2005, pp. 105-145. [doi:10.1007/1-84628-137-7_6](https://doi.org/10.1007/1-84628-137-7_6)
* H. Ishibuchi, H. Masuda, and Y. Nojima, "Pareto fronts of many-objective degenerate test problems," *IEEE Transactions on Evolutionary Computation*, vol. 20, no. 5, pp. 807-813, 2016. [doi:10.1109/TEVC.2015.2505784](https://doi.org/10.1109/TEVC.2015.2505784)
