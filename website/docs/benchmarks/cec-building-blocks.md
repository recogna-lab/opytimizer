---
sidebar_position: 2
title: CEC Building Blocks
---

# CEC Building Blocks

The functions of the [CEC 2017](./cec2017.md) and [CEC 2022](./cec2022.md) suites combine a small set of base functions with shifts, rotations, shuffles and weighted sums. This page defines these operations, so that each function of the suites can be described by its components.

The shift vectors $\mathbf{o}$, the rotation matrices $\mathbf{M}$ and the shuffles $S$ are the official data of each competition. The formulations are those of the reference code of the organizers, which was used to compute the published results. In all of them, $n$ is the number of variables.

## Shift and Rotation

A shifted and rotated function evaluates a base function $g$ at

$$
F(\mathbf{x}) = g(\mathbf{z}) + f^*, \qquad \mathbf{z} = \mathbf{M}\, r\, (\mathbf{x} - \mathbf{o}) + c
$$

where $f^*$ is the bias of the function, which is also its optimal value. The rate $r$ takes the domain $[-100, 100]$ of the suites to the usual domain of the base function, and the offset $c$ takes the optimum of the base function to $\mathbf{x} = \mathbf{o}$. Both only depend on the base function:

| Base function $g$ | Definition | $r$ | $c$ |
| --- | --- | --- | --- |
| Ackley | [Classic](./classic.md#ackley) | 1 | 0 |
| Bent Cigar | [Classic](./classic.md#bentcigar) | 1 | 0 |
| Discus | [Classic](./classic.md#discus) | 1 | 0 |
| Elliptic | [Classic](./classic.md#highconditionedelliptic) | 1 | 0 |
| Expanded Schaffer's F6 | [Classic](./classic.md#expandedschafferf6) | 1 | 0 |
| Griewank | [Classic](./classic.md#griewank) | 600/100 | 0 |
| Griewank-Rosenbrock | [This page](#griewank-rosenbrock) | 5/100 | 0 |
| HappyCat | [Classic](./classic.md#happycat) | 5/100 | -1 |
| HGBat | [Classic](./classic.md#hgbat) | 5/100 | -1 |
| Katsuura | [This page](#katsuura) | 5/100 | 0 |
| Modified Schwefel | [This page](#modified-schwefel) | 1000/100 | 0 |
| Rastrigin | [Classic](./classic.md#rastrigin) | 5.12/100 | 0 |
| Rosenbrock | [Classic](./classic.md#rosenbrock) | 2.048/100 | 1 |
| Schaffer's F7 | [This page](#schaffers-f7) | 1 | 0 |
| Weierstrass | [Classic](./classic.md#weierstrass) | 0.5/100 | 0 |
| Zakharov | [Classic](./classic.md#zakharov) | 1 | 0 |

[Lunacek's bi-Rastrigin](#lunaceks-bi-rastrigin) has its own transformation, and the offset of Levy's function is given in each suite.

## Hybrid Functions

A hybrid function splits the variables into groups and evaluates each group with a different base function:

$$
F(\mathbf{x}) = \sum_{i=1}^{N} g_i(r_i \mathbf{y}_i + c_i) + f^*, \qquad [\mathbf{y}_1, \mathbf{y}_2, \dots, \mathbf{y}_N] = \mathbf{y}_{S}, \qquad \mathbf{y} = \mathbf{M} (\mathbf{x} - \mathbf{o})
$$

where $\mathbf{y}_S$ are the elements of $\mathbf{y}$ in the order of the shuffle $S$. The group $\mathbf{y}_i$ has $\lceil p_i n \rceil$ variables, and the last one has the remaining variables. A hybrid function is thus defined by its base functions $g_i$ and fractions $p_i$.

:::note
In the reference code, [Schaffer's F7](#schaffers-f7) does not read its own group when it is part of a hybrid function: it reads the first variables of $\mathbf{y}_S$, as many as the size of its group.
:::

## Composition Functions

A composition function is a weighted sum of functions with different optima $\mathbf{o}_i$:

$$
F(\mathbf{x}) = \sum_{i=1}^{N} \omega_i \left(\lambda_i\, g_i(\mathbf{z}_i) + b_i\right) + f^*, \qquad \mathbf{z}_i = \mathbf{M}_i\, r_i\, (\mathbf{x} - \mathbf{o}_i) + c_i
$$

$$
\omega_i = \frac{w_i}{\sum_{j=1}^{N} w_j}, \qquad w_i = \frac{1}{\lVert \mathbf{x} - \mathbf{o}_i \rVert} \exp\left(-\frac{\lVert \mathbf{x} - \mathbf{o}_i \rVert^2}{2 n \sigma_i^2}\right)
$$

Each component is defined by its base function $g_i$, the width $\sigma_i$ of its basin, its scale $\lambda_i$ and its bias $b_i$. At $\mathbf{x} = \mathbf{o}_i$, the weight of the component is $\omega_i = 1$. Since $b_1 = 0$, the global optimum is $\mathbf{o}_1$.

## Additional Base Functions

The base functions that are not available as [classic functions](./classic.md).

### Schaffer's F7

$$
\begin{aligned}
g(\mathbf{z}) &= \left(\frac{1}{n-1} \sum_{i=1}^{n-1} \sqrt{s_i} \left(1 + \sin^2\left(50 s_i^{0.2}\right)\right)\right)^2 \\
s_i &= \sqrt{z_i^2 + z_{i+1}^2}
\end{aligned}
$$

### Katsuura

$$
\begin{aligned}
g(\mathbf{z}) &= \frac{10}{n^2} \left(\prod_{i=1}^{n} \left(1 + i \sum_{j=1}^{32} \frac{\left|2^j z_i - \lfloor 2^j z_i + 0.5 \rfloor\right|}{2^j}\right)^{10 / n^{1.2}} - 1\right)
\end{aligned}
$$

### Modified Schwefel

$$
\begin{aligned}
g(\mathbf{z}) &= 418.9828872724338 n - \sum_{i=1}^{n} h_i \\
h_i &= \begin{cases}
t_i \sin\left(\sqrt{|t_i|}\right) & |t_i| \leq 500 \\
u_i \sin\left(\sqrt{|u_i|}\right) - \frac{(t_i - 500)^2}{10000 n} & t_i > 500 \\
-u_i \sin\left(\sqrt{|u_i|}\right) - \frac{(t_i + 500)^2}{10000 n} & t_i < -500
\end{cases} \\
u_i &= 500 - (|t_i| \bmod 500) \\
t_i &= z_i + 420.9687462275036
\end{aligned}
$$

### Griewank-Rosenbrock

$$
\begin{aligned}
g(\mathbf{z}) &= \sum_{i=1}^{n} \left(\frac{t_i^2}{4000} - \cos(t_i) + 1\right) \\
t_i &= 100 \left((z_i + 1)^2 - (z_{i+1} + 1)\right)^2 + z_i^2
\end{aligned}
$$

with $z_{n+1} = z_1$.

### Lunacek's Bi-Rastrigin

$$
\begin{aligned}
g(\mathbf{x}) &= \min\left\{\sum_{i=1}^{n} y_i^2,\; n + s \sum_{i=1}^{n} (y_i + 2.5 - \mu)^2\right\} + 10 \left(n - \sum_{i=1}^{n} \cos(2 \pi z_i)\right) \\
y_i &= 0.2 \operatorname{sgn}(o_i) (x_i - o_i) \\
\mu &= -\sqrt{\frac{2.5^2 - 1}{s}} \\
s &= 1 - \frac{1}{2 \sqrt{n + 20} - 8.2}
\end{aligned}
$$

where $\mathbf{z} = \mathbf{M} \mathbf{y}$ and $\operatorname{sgn}(0) = 1$. Inside a hybrid function, $\mathbf{z} = \mathbf{y}$, the group $\mathbf{y}_i$ takes the place of $\mathbf{x} - \mathbf{o}$, and the signs are those of the first elements of $\mathbf{o}$.

## References

* N. H. Awad, M. Z. Ali, P. N. Suganthan, J. J. Liang, and B. Y. Qu, "Problem definitions and evaluation criteria for the CEC 2017 special session and competition on single objective real-parameter numerical optimization," Technical Report, Nanyang Technological University, 2016.
* A. Kumar, K. V. Price, A. W. Mohamed, A. A. Hadi, and P. N. Suganthan, "Problem definitions and evaluation criteria for the CEC 2022 special session and competition on single objective bound constrained numerical optimization," Technical Report, Nanyang Technological University, 2021.
