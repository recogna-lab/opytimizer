---
sidebar_position: 8
title: ZCAT Suite
---

# ZCAT Suite

Problems that scale to any number of objectives $M \geq 2$, with difficulties that can be turned on and off. Each problem defines the shape of the front, and the [arguments of the class](#options) choose the landscape of the distance to it.

```python
from opytimizer.benchmarks import ZCAT12

problem = ZCAT12(n_variables=30, n_objectives=3, level=4, complicated_pareto_set=True)
reference = problem.pareto_front(n_points=500)  # At most 500 points
```

| Class | Front |
| --- | --- |
| [`ZCAT1`](#zcat1) | Concave |
| [`ZCAT2`](#zcat2) | Convex |
| [`ZCAT3`](#zcat3) | Linear |
| [`ZCAT4`](#zcat4) | Linear |
| [`ZCAT5`](#zcat5) | Convex |
| [`ZCAT6`](#zcat6) | Mixed |
| [`ZCAT7`](#zcat7) | Mixed |
| [`ZCAT8`](#zcat8) | Concave |
| [`ZCAT9`](#zcat9) | Concave |
| [`ZCAT10`](#zcat10) | Concave |
| [`ZCAT11`](#zcat11) | Disconnected |
| [`ZCAT12`](#zcat12) | Disconnected |
| [`ZCAT13`](#zcat13) | Disconnected |
| [`ZCAT14`](#zcat14) | Degenerate (curve) |
| [`ZCAT15`](#zcat15) | Degenerate (curve), disconnected |
| [`ZCAT16`](#zcat16) | Degenerate (curve), disconnected |
| [`ZCAT17`](#zcat17) | Convex, partly degenerate |
| [`ZCAT18`](#zcat18) | Mixed, partly degenerate |
| [`ZCAT19`](#zcat19) | Mixed, partly degenerate |
| [`ZCAT20`](#zcat20) | Mixed, partly degenerate |

## Structure

The variables $x_i \in [-i/2, i/2]$ are normalized to $y_i \in [0, 1]$. The first $d$ set the position on the front, and the remaining $n - d$ the distance to it, with $d = M - 1$ unless stated otherwise:

$$
\begin{aligned}
f_i(\mathbf{x}) &= i^2 \left(F_i(y_1, \dots, y_d) + Z(J_i)\right), \qquad i = 1, \dots, M \\
y_i &= \frac{x_i}{i} + \frac{1}{2}
\end{aligned}
$$

The functions $F_i$ of each problem define the shape of the front. The function $Z \geq 0$ measures the distance to the Pareto set, which is given by the functions $g_j$:

$$
\begin{aligned}
J_i &= \{w_j : j \in \{i, i + M, i + 2 M, \dots\},\; j \leq n - d\} \\
w_j &= y_{d+j} - g_j(y_1, \dots, y_d), \qquad j = 1, \dots, n - d
\end{aligned}
$$

If $J_i$ is empty, $J_i = \{w_1\}$. The front is reached when $Z = 0$, i.e., $y_{d+j} = g_j(y_1, \dots, y_d)$ for all $j$. Therefore, the options of the problem do not change its Pareto front, $f_i = i^2 F_i$.

## Options

### Level

The argument `level` (1 by default) chooses the distance function $Z$, from the easiest to the hardest:

$$
\begin{aligned}
Z_1(J) &= \frac{10}{|J|} \sum_{j=1}^{|J|} J_j^2 \\
Z_2(J) &= 10 \max_{j} |J_j| \\
Z_3(J) &= \frac{10}{|J|} \sum_{j=1}^{|J|} \frac{1}{3} \left(J_j^2 - \cos(9 \pi J_j) + 1\right) \\
Z_4(J) &= \frac{10}{2 e - 2} \left(\exp\left(\sqrt{\max_{j} |J_j|}\right) - \exp\left(\frac{1}{|J|} \sum_{j=1}^{|J|} \frac{1}{2} (\cos(9 \pi J_j) + 1)\right) - 1 + e\right) \\
Z_5(J) &= -0.7 Z_3(J) + \frac{10}{|J|} \sum_{j=1}^{|J|} |J_j|^{0.002} \\
Z_6(J) &= -0.7 Z_4(J) + 10 \left(\frac{1}{|J|} \sum_{j=1}^{|J|} |J_j|\right)^{0.002}
\end{aligned}
$$

### Bias

With `bias=True`, $w_j$ is replaced by $|w_j|^{0.05}$, so most of the solutions are far from the front.

### Imbalance

With `imbalance=True`, the level is ignored: the objectives with an even index use $Z_4$ and the others use $Z_1$.

### Complicated Pareto Set

By default, the Pareto set is flat: $g_j = 0.2210$. With `complicated_pareto_set=True`, it is curved, and each problem uses one of the functions below, where $\theta_j = 2 \pi (j - 1) / (n - d)$ and $\mu$ is the mean of $y_1, \dots, y_d$:

$$
\begin{aligned}
g_{1,j} &= \frac{1}{2 d} \sum_{i=1}^{d} \sin(1.5 \pi y_i + \theta_j) + \frac{1}{2} \\
g_{2,j} &= \frac{1}{2 d} \sum_{i=1}^{d} y_i^2 \sin(4.5 \pi y_i + \theta_j) + \frac{1}{2} \\
g_{3,j} &= \frac{1}{d} \sum_{i=1}^{d} \cos^2(\pi y_i + \theta_j) \\
g_{4,j} &= \frac{\mu}{2} \cos(4 \pi \mu + \theta_j) + \frac{1}{2} \\
g_{5,j} &= \frac{1}{2 d} \sum_{i=1}^{d} \sin^3(2 \pi y_i - 1 + \theta_j) + \frac{1}{2} \\
g_{6,j} &= \frac{-10 \exp\left(-0.4 \sqrt{\frac{1}{d} \sum_{i=1}^{d} y_i^2}\right) - \exp\left(\frac{1}{d} \sum_{i=1}^{d} \cos^3(11 \pi y_i + \theta_j)\right) + 10 + e}{-10 \exp(-0.4) - \exp(-1) + 10 + e} \\
g_{7,j} &= \frac{\mu + \exp\left(\sin\left(7 \pi \mu - \frac{\pi}{2} + \theta_j\right)\right) - \exp(-1)}{1 + e - \exp(-1)} \\
g_{8,j} &= \frac{1}{d} \sum_{i=1}^{d} \left|\sin(2.5 \pi (y_i - 0.5) + \theta_j)\right| \\
g_{9,j} &= \frac{\mu}{2} - \frac{1}{2 d} \sum_{i=1}^{d} \left|\sin\left(2.5 \pi y_i - \frac{\pi}{2} + \theta_j\right)\right| + \frac{1}{2} \\
g_{10,j} &= \frac{1}{2 d^3} \left(\sum_{i=1}^{d} \sin((4 y_i - 2) \pi + \theta_j)\right)^3 + \frac{1}{2}
\end{aligned}
$$

| Function | $g_1$ | $g_2$ | $g_3$ | $g_4$ | $g_5$ | $g_6$ | $g_7$ | $g_8$ | $g_9$ | $g_{10}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZCAT problems | 13, 17 | 3, 8 | 11, 20 | 1, 6 | 2, 7 | 14, 19 | 4, 9 | 15, 18 | 5, 10 | 12, 16 |

## Problems

Some problems share the functions below. The first one oscillates $k$ times, and the second one is a polynomial of degree five:

$$
\begin{aligned}
\operatorname{D}(y, k) &= \frac{\cos((2 k - 1) \pi y) + 2 y + 4 k (1 - y) - 1}{4 k} \\
\operatorname{Q}(y) &= \frac{(0.5 - y)^5 + 0.5^5}{2 \times 0.5^5}
\end{aligned}
$$

In the fronts with dominated parts, only the non-dominated ones belong to the Pareto front.

### ZCAT1

Concave with three or more objectives, linear with two.

$$
\begin{aligned}
F_1 &= \prod_{i=1}^{M-1} \sin\left(\frac{\pi}{2} y_i\right) \\
F_j &= \cos\left(\frac{\pi}{2} y_{M-j+1}\right) \prod_{i=1}^{M-j} \sin\left(\frac{\pi}{2} y_i\right), \qquad j = 2, \dots, M - 1 \\
F_M &= 1 - \sin\left(\frac{\pi}{2} y_1\right)
\end{aligned}
$$

<ParetoFront problem="ZCAT1" />

### ZCAT2

Convex front.

$$
\begin{aligned}
F_1 &= \prod_{i=1}^{M-1} \left(1 - \cos\left(\frac{\pi}{2} y_i\right)\right) \\
F_j &= \left(1 - \sin\left(\frac{\pi}{2} y_{M-j+1}\right)\right) \prod_{i=1}^{M-j} \left(1 - \cos\left(\frac{\pi}{2} y_i\right)\right), \qquad j = 2, \dots, M
\end{aligned}
$$

<ParetoFront problem="ZCAT2" />

### ZCAT3

Linear front, whose objectives are means of the position variables.

$$
\begin{aligned}
F_1 &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i \\
F_j &= \frac{1}{M-j+1} \left(\sum_{i=1}^{M-j} y_i + 1 - y_{M-j+1}\right), \qquad j = 2, \dots, M
\end{aligned}
$$

<ParetoFront problem="ZCAT3" />

### ZCAT4

Linear front, whose first objectives are the position variables.

$$
\begin{aligned}
F_j &= y_j, \qquad j = 1, \dots, M - 1 \\
F_M &= 1 - \mu \\
\mu &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i
\end{aligned}
$$

<ParetoFront problem="ZCAT4" />

### ZCAT5

Convex front with an exponential last objective.

$$
\begin{aligned}
F_j &= y_j, \qquad j = 1, \dots, M - 1 \\
F_M &= \frac{\exp(8 (1 - \mu)) - 1}{\exp(8) - 1} \\
\mu &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i
\end{aligned}
$$

<ParetoFront problem="ZCAT5" />

### ZCAT6

The last objective is a logistic function, so the front has a concave and a convex part.

$$
\begin{aligned}
F_j &= y_j, \qquad j = 1, \dots, M - 1 \\
F_M &= \frac{(1 + \exp(80 \mu - 40))^{-1} - 0.05 \mu - (1 + \exp(40))^{-1} + 0.05}{(1 + \exp(-40))^{-1} - (1 + \exp(40))^{-1} + 0.05} \\
\mu &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i
\end{aligned}
$$

<ParetoFront problem="ZCAT6" />

### ZCAT7

The last objective is a polynomial of degree five, so the front has a convex and a concave part.

$$
\begin{aligned}
F_j &= y_j, \qquad j = 1, \dots, M - 1 \\
F_M &= \frac{1}{2 (M - 1) 0.5^5} \sum_{i=1}^{M-1} (0.5 - y_i)^5 + \frac{1}{2}
\end{aligned}
$$

<ParetoFront problem="ZCAT7" />

### ZCAT8

Concave front, whose shape is inverted: with three or more objectives, its extreme points minimize a single objective.

$$
\begin{aligned}
F_1 &= 1 - \prod_{i=1}^{M-1} \left(1 - \sin\left(\frac{\pi}{2} y_i\right)\right) \\
F_j &= 1 - \left(1 - \cos\left(\frac{\pi}{2} y_{M-j+1}\right)\right) \prod_{i=1}^{M-j} \left(1 - \sin\left(\frac{\pi}{2} y_i\right)\right), \qquad j = 2, \dots, M
\end{aligned}
$$

<ParetoFront problem="ZCAT8" />

### ZCAT9

Concave front, whose objectives are means of sines and cosines.

$$
\begin{aligned}
F_1 &= \frac{1}{M-1} \sum_{i=1}^{M-1} \sin\left(\frac{\pi}{2} y_i\right) \\
F_j &= \frac{1}{M-j+1} \left(\sum_{i=1}^{M-j} \sin\left(\frac{\pi}{2} y_i\right) + \cos\left(\frac{\pi}{2} y_{M-j+1}\right)\right), \qquad j = 2, \dots, M
\end{aligned}
$$

<ParetoFront problem="ZCAT9" />

### ZCAT10

Concave front with a reciprocal last objective, almost constant except close to its border.

$$
\begin{aligned}
F_j &= y_j, \qquad j = 1, \dots, M - 1 \\
F_M &= \frac{0.02^{-1} - (1 - \mu + 0.02)^{-1}}{0.02^{-1} - 1.02^{-1}} \\
\mu &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i
\end{aligned}
$$

<ParetoFront problem="ZCAT10" />

### ZCAT11

The shape of ZCAT3 with an oscillating last objective, which makes the front disconnected.

$$
\begin{aligned}
F_1 &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i \\
F_j &= \frac{1}{M-j+1} \left(\sum_{i=1}^{M-j} y_i + 1 - y_{M-j+1}\right), \qquad j = 2, \dots, M - 1 \\
F_M &= \operatorname{D}(y_1, 4)
\end{aligned}
$$

<ParetoFront problem="ZCAT11" />

### ZCAT12

Inverted product shape with an oscillating last objective, which makes the front disconnected.

$$
\begin{aligned}
F_1 &= 1 - \prod_{i=1}^{M-1} (1 - y_i) \\
F_j &= 1 - y_{M-j+1} \prod_{i=1}^{M-j} (1 - y_i), \qquad j = 2, \dots, M - 1 \\
F_M &= \operatorname{D}(y_1, 3)
\end{aligned}
$$

<ParetoFront problem="ZCAT12" />

### ZCAT13

Inverted version of the shape of ZCAT9 with an oscillating last objective, which makes the front disconnected.

$$
\begin{aligned}
F_1 &= 1 - \frac{1}{M-1} \sum_{i=1}^{M-1} \sin\left(\frac{\pi}{2} y_i\right) \\
F_j &= 1 - \frac{1}{M-j+1} \left(\sum_{i=1}^{M-j} \sin\left(\frac{\pi}{2} y_i\right) + \cos\left(\frac{\pi}{2} y_{M-j+1}\right)\right), \qquad j = 2, \dots, M - 1 \\
F_M &= 1 - \operatorname{D}(y_1, 3)
\end{aligned}
$$

<ParetoFront problem="ZCAT13" />

### ZCAT14

Degenerate front: only $y_1$ sets the position ($d = 1$).

$$
\begin{aligned}
F_1 &= \sin^2\left(\frac{\pi}{2} y_1\right) \\
F_j &= \left(\sin\left(\frac{\pi}{2} y_1\right)\right)^{2 + \frac{j-1}{M-2}}, \qquad j = 2, \dots, M - 2 \\
F_{M-1} &= \frac{1}{2} \left(1 + \sin\left(3 \pi y_1 - \frac{\pi}{2}\right)\right), \qquad M > 2 \\
F_M &= \cos\left(\frac{\pi}{2} y_1\right)
\end{aligned}
$$

<ParetoFront problem="ZCAT14" />

### ZCAT15

Degenerate and disconnected front: only $y_1$ sets the position ($d = 1$).

$$
\begin{aligned}
F_j &= y_1^{1 + \frac{j-1}{4 M}}, \qquad j = 1, \dots, M - 1 \\
F_M &= \operatorname{D}(y_1, 3)
\end{aligned}
$$

<ParetoFront problem="ZCAT15" />

### ZCAT16

Degenerate and disconnected front: only $y_1$ sets the position ($d = 1$).

$$
\begin{aligned}
F_1 &= \sin\left(\frac{\pi}{2} y_1\right) \\
F_j &= \left(\sin\left(\frac{\pi}{2} y_1\right)\right)^{1 + \frac{j-1}{M-2}}, \qquad j = 2, \dots, M - 2 \\
F_{M-1} &= \frac{1}{2} \left(1 + \sin\left(5 \pi y_1 - \frac{\pi}{2}\right)\right), \qquad M > 2 \\
F_M &= \operatorname{D}(y_1, 5)
\end{aligned}
$$

<ParetoFront problem="ZCAT16" />

### ZCAT17

Convex front that degenerates into a curve in the region $R$.

$$
\begin{aligned}
F_j &= \begin{cases}
y_1 & \mathbf{y} \in R \\
y_j & \mathbf{y} \notin R
\end{cases}, \qquad j = 1, \dots, M - 1 \\
F_M &= \begin{cases}
\frac{\exp(8 (1 - y_1)) - 1}{\exp(8) - 1} & \mathbf{y} \in R \\
\frac{\exp(8 (1 - \mu)) - 1}{\exp(8) - 1} & \mathbf{y} \notin R
\end{cases} \\
\mu &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i
\end{aligned}
$$

where $R = \{\mathbf{y} : y_i \in [0, 0.5] \text{ for all } i < M\}$.

<ParetoFront problem="ZCAT17" />

### ZCAT18

The front of ZCAT7, which degenerates into a curve in the two parts of the region $R$.

$$
\begin{aligned}
F_j &= \begin{cases}
y_1 & \mathbf{y} \in R \\
y_j & \mathbf{y} \notin R
\end{cases}, \qquad j = 1, \dots, M - 1 \\
F_M &= \begin{cases}
\operatorname{Q}(y_1) & \mathbf{y} \in R \\
\frac{1}{2 (M - 1) 0.5^5} \sum_{i=1}^{M-1} (0.5 - y_i)^5 + \frac{1}{2} & \mathbf{y} \notin R
\end{cases}
\end{aligned}
$$

where $R = \{\mathbf{y} : y_i \in [0, 0.4] \text{ for all } i < M\} \cup \{\mathbf{y} : y_i \in [0.6, 1] \text{ for all } i < M\}$.

<ParetoFront problem="ZCAT18" />

### ZCAT19

Front with an oscillating last objective, which degenerates into a curve in the region $R$. There, only $y_1$ sets the position ($d = 1$).

$$
\begin{aligned}
F_j &= \begin{cases}
y_1 & \mathbf{y} \in R \\
y_j & \mathbf{y} \notin R
\end{cases}, \qquad j = 1, \dots, M - 1 \\
F_M &= 1 - v - \frac{\cos\left(10 \pi v + \frac{\pi}{2}\right)}{10 \pi} \\
v &= \begin{cases}
y_1 & \mathbf{y} \in R \\
\mu & \mathbf{y} \notin R
\end{cases} \\
\mu &= \frac{1}{M-1} \sum_{i=1}^{M-1} y_i
\end{aligned}
$$

where $R = \{\mathbf{y} : y_1 \in [0, 0.2] \cup [0.4, 0.6]\}$.

<ParetoFront problem="ZCAT19" />

### ZCAT20

The front of ZCAT7, which degenerates into a curve in the region $R$. There, only $y_1$ sets the position ($d = 1$).

$$
\begin{aligned}
F_j &= \begin{cases}
y_1 & \mathbf{y} \in R \\
y_j & \mathbf{y} \notin R
\end{cases}, \qquad j = 1, \dots, M - 1 \\
F_M &= \begin{cases}
\operatorname{Q}(y_1) & \mathbf{y} \in R \\
\frac{1}{2 (M - 1) 0.5^5} \sum_{i=1}^{M-1} (0.5 - y_i)^5 + \frac{1}{2} & \mathbf{y} \notin R
\end{cases}
\end{aligned}
$$

where $R = \{\mathbf{y} : y_1 \in [0.1, 0.4] \cup [0.6, 0.9]\}$.

<ParetoFront problem="ZCAT20" />

## References

* S. Zapotecas-Martínez, C. A. Coello Coello, H. E. Aguirre, and K. Tanaka, "Challenging test problems for multi- and many-objective optimization," *Swarm and Evolutionary Computation*, vol. 81, art. 101350, 2023. [doi:10.1016/j.swevo.2023.101350](https://doi.org/10.1016/j.swevo.2023.101350)
