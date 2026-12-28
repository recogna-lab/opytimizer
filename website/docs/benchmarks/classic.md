---
sidebar_position: 1
title: Classic Functions
---

# Classic Functions

Single-objective functions with any number of variables $n$ (`n_variables`, 30 by default), in their standard form: neither shifted nor rotated. Every function is minimized over a box, the same for all variables, which can be replaced through `lower_bound` and `upper_bound`.

```python
from opytimizer.benchmarks import Ackley

problem = Ackley(n_variables=10)

problem.optimal_value       # 0.0
problem.optimal_solution()  # array of zeros
```

The functions are divided here into [unimodal](#unimodal-functions), [valley-shaped](#valley-shaped-functions) and [multimodal](#multimodal-functions). Many of them are also the building blocks of the [CEC functions](./cec-building-blocks.md).

## Unimodal Functions

### Sphere

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} x_i^2
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### SumSquares

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} i x_i^2
\end{aligned}
$$

**Domain:** $x_i \in [-10, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### HighConditionedElliptic

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} (10^6)^{\frac{i-1}{n-1}} x_i^2
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$. The condition number is $10^6$.

### BentCigar

$$
\begin{aligned}
f(\mathbf{x}) &= x_1^2 + 10^6 \sum_{i=2}^{n} x_i^2
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Discus

$$
\begin{aligned}
f(\mathbf{x}) &= 10^6 x_1^2 + \sum_{i=2}^{n} x_i^2
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Quartic

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} i x_i^4
\end{aligned}
$$

**Domain:** $x_i \in [-1.28, 1.28]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$. The random noise found in some definitions of this function is not added.

### Step

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} \lfloor x_i + 0.5 \rfloor^2
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ for every $x_i^* \in [-0.5, 0.5)$. The function is made of plateaus.

### SchwefelProblem12

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} \left(\sum_{j=1}^{i} x_j\right)^2
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### SchwefelProblem222

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} |x_i| + \prod_{i=1}^{n} |x_i|
\end{aligned}
$$

**Domain:** $x_i \in [-10, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Zakharov

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} x_i^2 + \left(\sum_{i=1}^{n} 0.5 i x_i\right)^2 + \left(\sum_{i=1}^{n} 0.5 i x_i\right)^4
\end{aligned}
$$

**Domain:** $x_i \in [-5, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

## Valley-Shaped Functions

### Rosenbrock

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n-1} \left(100 \left(x_{i+1} - x_i^2\right)^2 + (x_i - 1)^2\right)
\end{aligned}
$$

**Domain:** $x_i \in [-5, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 1$, inside a narrow curved valley.

### DixonPrice

$$
\begin{aligned}
f(\mathbf{x}) &= (x_1 - 1)^2 + \sum_{i=2}^{n} i \left(2 x_i^2 - x_{i-1}\right)^2
\end{aligned}
$$

**Domain:** $x_i \in [-10, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 2^{-(2^i - 2) / 2^i}$.

## Multimodal Functions

### Rastrigin

$$
\begin{aligned}
f(\mathbf{x}) &= 10 n + \sum_{i=1}^{n} \left(x_i^2 - 10 \cos(2 \pi x_i)\right)
\end{aligned}
$$

**Domain:** $x_i \in [-5.12, 5.12]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Ackley

$$
\begin{aligned}
f(\mathbf{x}) &= -20 \exp\left(-0.2 \sqrt{\frac{1}{n} \sum_{i=1}^{n} x_i^2}\right) - \exp\left(\frac{1}{n} \sum_{i=1}^{n} \cos(2 \pi x_i)\right) + 20 + e
\end{aligned}
$$

**Domain:** $x_i \in [-32.768, 32.768]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Griewank

$$
\begin{aligned}
f(\mathbf{x}) &= 1 + \frac{1}{4000} \sum_{i=1}^{n} x_i^2 - \prod_{i=1}^{n} \cos\left(\frac{x_i}{\sqrt{i}}\right)
\end{aligned}
$$

**Domain:** $x_i \in [-600, 600]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Schwefel

Also known as Schwefel's problem 2.26.

$$
\begin{aligned}
f(\mathbf{x}) &= 418.9828872724338 n - \sum_{i=1}^{n} x_i \sin\left(\sqrt{|x_i|}\right)
\end{aligned}
$$

**Domain:** $x_i \in [-500, 500]$. **Optimum:** $f^* = 0$ (up to rounding) at $x_i^* = 420.968746$, far from the second best minimum.

### Levy

$$
\begin{aligned}
f(\mathbf{x}) &= \sin^2(\pi w_1) + \sum_{i=1}^{n-1} (w_i - 1)^2 \left(1 + 10 \sin^2(\pi w_i + 1)\right) + (w_n - 1)^2 \left(1 + \sin^2(2 \pi w_n)\right) \\
w_i &= 1 + \frac{x_i - 1}{4}
\end{aligned}
$$

**Domain:** $x_i \in [-10, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 1$.

### StyblinskiTang

$$
\begin{aligned}
f(\mathbf{x}) &= \frac{1}{2} \sum_{i=1}^{n} \left(x_i^4 - 16 x_i^2 + 5 x_i\right)
\end{aligned}
$$

**Domain:** $x_i \in [-5, 5]$. **Optimum:** $f^* = -39.166166\,n$ at $x_i^* = -2.903534$.

### Alpine

Also known as Alpine N. 1.

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} \left|x_i \sin(x_i) + 0.1 x_i\right|
\end{aligned}
$$

**Domain:** $x_i \in [-10, 10]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### Salomon

$$
\begin{aligned}
f(\mathbf{x}) &= 1 - \cos(2 \pi r) + 0.1 r \\
r &= \sqrt{\sum_{i=1}^{n} x_i^2}
\end{aligned}
$$

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$. The function only depends on the distance $r$ to the origin.

### Weierstrass

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} \left(\sum_{k=0}^{20} 0.5^k \cos\left(2 \pi 3^k (x_i + 0.5)\right)\right) - n \sum_{k=0}^{20} 0.5^k \cos\left(\pi 3^k\right)
\end{aligned}
$$

**Domain:** $x_i \in [-0.5, 0.5]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$. With infinitely many terms, the function would be continuous but nowhere differentiable.

### ExpandedSchafferF6

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{n} \left(0.5 + \frac{\sin^2\left(\sqrt{s_i}\right) - 0.5}{(1 + 0.001 s_i)^2}\right) \\
s_i &= x_i^2 + x_{i+1}^2
\end{aligned}
$$

with $x_{n+1} = x_1$.

**Domain:** $x_i \in [-100, 100]$. **Optimum:** $f^* = 0$ at $x_i^* = 0$.

### HappyCat

$$
\begin{aligned}
f(\mathbf{x}) &= \left|\sum_{i=1}^{n} x_i^2 - n\right|^{1/4} + \frac{1}{n} \left(0.5 \sum_{i=1}^{n} x_i^2 + \sum_{i=1}^{n} x_i\right) + 0.5
\end{aligned}
$$

**Domain:** $x_i \in [-2, 2]$. **Optimum:** $f^* = 0$ at $x_i^* = -1$.

### HGBat

$$
\begin{aligned}
f(\mathbf{x}) &= \left|\left(\sum_{i=1}^{n} x_i^2\right)^2 - \left(\sum_{i=1}^{n} x_i\right)^2\right|^{1/2} + \frac{1}{n} \left(0.5 \sum_{i=1}^{n} x_i^2 + \sum_{i=1}^{n} x_i\right) + 0.5
\end{aligned}
$$

**Domain:** $x_i \in [-2, 2]$. **Optimum:** $f^* = 0$ at $x_i^* = -1$.

## References

* M. Jamil and X.-S. Yang, "A literature survey of benchmark functions for global optimisation problems," *International Journal of Mathematical Modelling and Numerical Optimisation*, vol. 4, no. 2, pp. 150-194, 2013. [doi:10.1504/ijmmno.2013.055204](https://doi.org/10.1504/ijmmno.2013.055204)
* S. Surjanovic and D. Bingham, "Virtual Library of Simulation Experiments: Test Functions and Datasets," Simon Fraser University, 2013.
