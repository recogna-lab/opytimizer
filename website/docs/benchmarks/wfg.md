---
sidebar_position: 7
title: WFG Suite
---

# WFG Suite

The problems of the Walking Fish Group toolkit scale to any number of objectives $M \geq 2$. Each one applies a chain of [transformations](#transformations) to the normalized variables and maps the result to a front through its [shape functions](#structure).

```python
from opytimizer.benchmarks import WFG4

problem = WFG4(n_variables=24, n_objectives=3, k=4)
reference = problem.pareto_front(n_points=500)  # At most 500 points
```

| Class | Front | Landscape |
| --- | --- | --- |
| [`WFG1`](#wfg1) | Convex with a mixed last objective | Flat regions and polynomial bias |
| [`WFG2`](#wfg2) | Convex, disconnected | Non-separable |
| [`WFG3`](#wfg3) | Linear, degenerate (line) | Non-separable |
| [`WFG4`](#wfg4) | Concave | Multimodal |
| [`WFG5`](#wfg5) | Concave | Deceptive |
| [`WFG6`](#wfg6) | Concave | Non-separable |
| [`WFG7`](#wfg7) | Concave | Biased by the following variables |
| [`WFG8`](#wfg8) | Concave | Biased by the preceding variables, non-separable |
| [`WFG9`](#wfg9) | Concave | Biased, multimodal, deceptive and non-separable |

## Structure

The first $k$ variables are related to the position on the front, and the last $l = n - k$ to the distance to it, where $k$ is a multiple of $M - 1$. By default, $l = 20$ and $k = 2 (M - 1)$, or $k = 4$ with two objectives. WFG2 and WFG3 require an even $l$.

The variables $z_i \in [0, 2 i]$ are normalized, transformed into $M$ values $t_1, \dots, t_M$, and mapped to the objectives:

$$
\begin{aligned}
f_m(\mathbf{z}) &= x_M + 2 m h_m, \qquad m = 1, \dots, M \\
x_i &= \max\{t_M, A_i\} (t_i - 0.5) + 0.5, \qquad i = 1, \dots, M - 1 \\
x_M &= t_M \\
y_i &= \frac{z_i}{2 i}
\end{aligned}
$$

where $A_i = 1$, except in WFG3. The front is reached when $x_M = 0$, so its shape is given by the functions $h_m(x_1, \dots, x_{M-1})$. WFG4 to WFG9 have a concave front, with the shape functions:

$$
\begin{aligned}
h_1 &= \prod_{i=1}^{M-1} \sin\left(\frac{\pi}{2} x_i\right) \\
h_m &= \cos\left(\frac{\pi}{2} x_{M-m+1}\right) \prod_{i=1}^{M-m} \sin\left(\frac{\pi}{2} x_i\right), \qquad m = 2, \dots, M
\end{aligned}
$$

Each section below defines the values $t_i$ from the normalized variables $y_i$. The number of position variables in each of the $M - 1$ groups is $\kappa = k / (M - 1)$.

## Transformations

Shifts move the optimum of a variable, biases change the density of the solutions, and reductions combine several variables. All values lie in $[0, 1]$.

$$
\begin{aligned}
\operatorname{s\_linear}(y, A) &= \frac{|y - A|}{\left|\lfloor A - y \rfloor + A\right|} \\
\operatorname{s\_decept}(y, A, B, C) &= 1 + (|y - A| - B) \left(\frac{\lfloor y - A + B \rfloor \left(1 - C + \frac{A - B}{B}\right)}{A - B} + \frac{\lfloor A + B - y \rfloor \left(1 - C + \frac{1 - A - B}{B}\right)}{1 - A - B} + \frac{1}{B}\right) \\
\operatorname{s\_multi}(y, A, B, C) &= \frac{1}{B + 2} \left(1 + \cos\left((4 A + 2) \pi (0.5 - q(y, C))\right) + 4 B q(y, C)^2\right) \\
q(y, C) &= \frac{|y - C|}{2 (\lfloor C - y \rfloor + C)} \\
\operatorname{b\_poly}(y, \alpha) &= y^{\alpha} \\
\operatorname{b\_flat}(y, A, B, C) &= A + \min\{0, \lfloor y - B \rfloor\} \frac{A (B - y)}{B} - \min\{0, \lfloor C - y \rfloor\} \frac{(1 - A) (y - C)}{1 - C} \\
\operatorname{b\_param}(y, u, A, B, C) &= y^{B + (C - B) \left(A - (1 - 2 u) \left|\lfloor 0.5 - u \rfloor + A\right|\right)} \\
\operatorname{r\_nonsep}(\mathbf{y}, A) &= \frac{\sum_{i=1}^{|\mathbf{y}|} \left(y_i + \sum_{j=0}^{A-2} \left|y_i - y_{1 + (i + j) \bmod |\mathbf{y}|}\right|\right)}{\frac{|\mathbf{y}|}{A} \left\lceil \frac{A}{2} \right\rceil \left(1 + 2 A - 2 \left\lceil \frac{A}{2} \right\rceil\right)}
\end{aligned}
$$

where $|\mathbf{y}|$ is the number of elements of $\mathbf{y}$.

## WFG1

The distance variables have a flat region, all variables have a strong polynomial bias, and the reductions give more weight to the last variables.

$$
\begin{aligned}
y'_i &= \begin{cases}
y_i & i \leq k \\
\operatorname{b\_flat}\left(\operatorname{s\_linear}(y_i, 0.35), 0.8, 0.75, 0.85\right) & i > k
\end{cases} \\
y''_i &= \operatorname{b\_poly}(y'_i, 0.02) \\
t_i &= \frac{\sum_{j=(i-1)\kappa+1}^{i\kappa} 2 j y''_j}{\sum_{j=(i-1)\kappa+1}^{i\kappa} 2 j}, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{\sum_{j=k+1}^{n} 2 j y''_j}{\sum_{j=k+1}^{n} 2 j} \\
h_1 &= \prod_{i=1}^{M-1} \left(1 - \cos\left(\frac{\pi}{2} x_i\right)\right) \\
h_m &= \left(1 - \sin\left(\frac{\pi}{2} x_{M-m+1}\right)\right) \prod_{i=1}^{M-m} \left(1 - \cos\left(\frac{\pi}{2} x_i\right)\right), \qquad m = 2, \dots, M - 1 \\
h_M &= 1 - x_1 - \frac{\cos\left(10 \pi x_1 + \frac{\pi}{2}\right)}{10 \pi}
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** the non-dominated part of $f_m = 2 m h_m$, with $x_i \in [0, 1]$.

<ParetoFront problem="WFG1" />

## WFG2

The distance variables are reduced in pairs, which makes the problem non-separable. The last objective is multimodal and splits the front into disconnected parts.

$$
\begin{aligned}
y'_i &= \begin{cases}
y_i & i \leq k \\
\operatorname{s\_linear}(y_i, 0.35) & i > k
\end{cases} \\
y''_i &= \begin{cases}
y'_i & i \leq k \\
\operatorname{r\_nonsep}\left(\{y'_{2i-k-1}, \dots, y'_{2i-k}\}, 2\right) & i > k
\end{cases} \\
t_i &= \frac{1}{\kappa} \sum_{j=(i-1)\kappa+1}^{i\kappa} y''_j, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{2}{l} \sum_{j=k+1}^{k+l/2} y''_j \\
h_1 &= \prod_{i=1}^{M-1} \left(1 - \cos\left(\frac{\pi}{2} x_i\right)\right) \\
h_m &= \left(1 - \sin\left(\frac{\pi}{2} x_{M-m+1}\right)\right) \prod_{i=1}^{M-m} \left(1 - \cos\left(\frac{\pi}{2} x_i\right)\right), \qquad m = 2, \dots, M - 1 \\
h_M &= 1 - x_1 \cos^2(5 \pi x_1)
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** the non-dominated part of $f_m = 2 m h_m$, with $x_i \in [0, 1]$.

<ParetoFront problem="WFG2" />

## WFG3

WFG2 with a linear front, made degenerate by $A_1 = 1$ and $A_i = 0$ for $i \geq 2$.

$$
\begin{aligned}
y'_i &= \begin{cases}
y_i & i \leq k \\
\operatorname{s\_linear}(y_i, 0.35) & i > k
\end{cases} \\
y''_i &= \begin{cases}
y'_i & i \leq k \\
\operatorname{r\_nonsep}\left(\{y'_{2i-k-1}, \dots, y'_{2i-k}\}, 2\right) & i > k
\end{cases} \\
t_i &= \frac{1}{\kappa} \sum_{j=(i-1)\kappa+1}^{i\kappa} y''_j, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{2}{l} \sum_{j=k+1}^{k+l/2} y''_j \\
A_i &= \begin{cases}
1 & i = 1 \\
0 & i > 1
\end{cases} \\
h_1 &= \prod_{i=1}^{M-1} x_i \\
h_m &= (1 - x_{M-m+1}) \prod_{i=1}^{M-m} x_i, \qquad m = 2, \dots, M
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** the line $f_m = 2 m h_m$, with $x_1 \in [0, 1]$ and $x_i = 0.5$ for $i \geq 2$. With three or more objectives, the problem also has non-dominated solutions outside this line, which are not part of `pareto_front()` (Ishibuchi et al., 2016).

<ParetoFront problem="WFG3" />

## WFG4

Every variable has a multimodal landscape, with large hills.

$$
\begin{aligned}
y'_i &= \operatorname{s\_multi}(y_i, 30, 10, 0.35) \\
t_i &= \frac{1}{\kappa} \sum_{j=(i-1)\kappa+1}^{i\kappa} y'_j, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{1}{l} \sum_{j=k+1}^{n} y'_j
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** $\sum_{m=1}^{M} \left(\frac{f_m}{2 m}\right)^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="WFG4" />

## WFG5

Every variable has a deceptive landscape: its global optimum is narrow, and the wide basins around it lead to local optima.

$$
\begin{aligned}
y'_i &= \operatorname{s\_decept}(y_i, 0.35, 0.001, 0.05) \\
t_i &= \frac{1}{\kappa} \sum_{j=(i-1)\kappa+1}^{i\kappa} y'_j, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{1}{l} \sum_{j=k+1}^{n} y'_j
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** $\sum_{m=1}^{M} \left(\frac{f_m}{2 m}\right)^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="WFG5" />

## WFG6

The variables of each group are combined by a non-separable reduction.

$$
\begin{aligned}
y'_i &= \begin{cases}
y_i & i \leq k \\
\operatorname{s\_linear}(y_i, 0.35) & i > k
\end{cases} \\
t_i &= \operatorname{r\_nonsep}\left(\{y'_{(i-1)\kappa+1}, \dots, y'_{i\kappa}\}, \kappa\right), \qquad i = 1, \dots, M - 1 \\
t_M &= \operatorname{r\_nonsep}\left(\{y'_{k+1}, \dots, y'_{n}\}, l\right)
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** $\sum_{m=1}^{M} \left(\frac{f_m}{2 m}\right)^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="WFG6" />

## WFG7

The bias of each position variable depends on the mean of the variables that follow it.

$$
\begin{aligned}
y'_i &= \begin{cases}
\operatorname{b\_param}\left(y_i, u_i, \frac{0.98}{49.98}, 0.02, 50\right) & i \leq k \\
\operatorname{s\_linear}(y_i, 0.35) & i > k
\end{cases} \\
u_i &= \frac{1}{n - i} \sum_{j=i+1}^{n} y_j \\
t_i &= \frac{1}{\kappa} \sum_{j=(i-1)\kappa+1}^{i\kappa} y'_j, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{1}{l} \sum_{j=k+1}^{n} y'_j
\end{aligned}
$$

**Pareto set:** $z_i^* = 0.35 \times 2 i$ for $i > k$.

**Pareto front:** $\sum_{m=1}^{M} \left(\frac{f_m}{2 m}\right)^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="WFG7" />

## WFG8

The bias of each distance variable depends on the mean of the variables that precede it, so the Pareto set depends on the position variables.

$$
\begin{aligned}
y'_i &= \begin{cases}
y_i & i \leq k \\
\operatorname{s\_linear}\left(\operatorname{b\_param}\left(y_i, u_i, \frac{0.98}{49.98}, 0.02, 50\right), 0.35\right) & i > k
\end{cases} \\
u_i &= \frac{1}{i - 1} \sum_{j=1}^{i-1} y_j \\
t_i &= \frac{1}{\kappa} \sum_{j=(i-1)\kappa+1}^{i\kappa} y'_j, \qquad i = 1, \dots, M - 1 \\
t_M &= \frac{1}{l} \sum_{j=k+1}^{n} y'_j
\end{aligned}
$$

**Pareto set:** the solutions with $\operatorname{b\_param}\left(y_i, u_i, \frac{0.98}{49.98}, 0.02, 50\right) = 0.35$ for $i > k$.

**Pareto front:** $\sum_{m=1}^{M} \left(\frac{f_m}{2 m}\right)^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="WFG8" />

## WFG9

The bias of each variable depends on the variables that follow it. The position variables are deceptive, the distance variables are multimodal, and the reductions are non-separable.

$$
\begin{aligned}
y'_i &= \operatorname{b\_param}\left(y_i, u_i, \frac{0.98}{49.98}, 0.02, 50\right), \qquad i = 1, \dots, n - 1 \\
y'_n &= y_n \\
u_i &= \frac{1}{n - i} \sum_{j=i+1}^{n} y_j \\
y''_i &= \begin{cases}
\operatorname{s\_decept}(y'_i, 0.35, 0.001, 0.05) & i \leq k \\
\operatorname{s\_multi}(y'_i, 30, 95, 0.35) & i > k
\end{cases} \\
t_i &= \operatorname{r\_nonsep}\left(\{y''_{(i-1)\kappa+1}, \dots, y''_{i\kappa}\}, \kappa\right), \qquad i = 1, \dots, M - 1 \\
t_M &= \operatorname{r\_nonsep}\left(\{y''_{k+1}, \dots, y''_{n}\}, l\right)
\end{aligned}
$$

**Pareto set:** the solutions with $y'_i = 0.35$ for $i > k$.

**Pareto front:** $\sum_{m=1}^{M} \left(\frac{f_m}{2 m}\right)^2 = 1$, with $f_m \geq 0$.

<ParetoFront problem="WFG9" />

## References

* S. Huband, P. Hingston, L. Barone, and L. While, "A review of multiobjective test problems and a scalable test problem toolkit," *IEEE Transactions on Evolutionary Computation*, vol. 10, no. 5, pp. 477-506, 2006. [doi:10.1109/TEVC.2005.861417](https://doi.org/10.1109/TEVC.2005.861417)
* H. Ishibuchi, H. Masuda, and Y. Nojima, "Pareto fronts of many-objective degenerate test problems," *IEEE Transactions on Evolutionary Computation*, vol. 20, no. 5, pp. 807-813, 2016. [doi:10.1109/TEVC.2015.2505784](https://doi.org/10.1109/TEVC.2015.2505784)
