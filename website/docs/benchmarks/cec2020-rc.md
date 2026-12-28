---
sidebar_position: 11
title: CEC 2020 RC Suite
---

# CEC 2020 RC Suite

The mechanical engineering problems, RC15 to RC33, of the real-world constrained suite of Kumar et al. (2020). The other areas of the suite (chemical processes, process synthesis, power systems, power electronics and livestock feed) are not included.

The global optima are generally unknown, so `best_known_value` (`None` when there is no reliable value) takes the place of `optimal_value` and `optimal_solution()`. All functions follow the reference code of the authors, which was used to compute the published results. Where the code differs from the paper or technical report, the formulation below is that of the code.

Constraints follow $g_i(\mathbf{x}) \leq 0$ and $h_j(\mathbf{x}) = 0$. A call returns the penalized objective, so the problems work with any single-objective optimizer:

$$
F(\mathbf{x}) = f(\mathbf{x}) + \rho \left(\sum_i \max\{g_i(\mathbf{x}),\, 0\} + \sum_j \max\{|h_j(\mathbf{x})| - \epsilon,\, 0\}\right)
$$

The penalty $\rho$ (default $10^{10}$) and the tolerance $\epsilon$ (default $10^{-4}$) are arguments of the class. The parts of the problem are available separately:

```python
from opytimizer.benchmarks import CEC2020RC19

problem = CEC2020RC19(penalty=1e10, tolerance=1e-4)
x = [0.2, 3.3, 9.1, 0.21]

problem(x)              # Penalized objective
problem.objective(x)    # f(x)
problem.constraints(x)  # g(x) and h(x)
problem.violation(x)    # Mean violation, as in the competition (0 if feasible)
```

| Class | Problem | $n$ | $g$ | $h$ | Best known value |
| --- | --- | --- | --- | --- | --- |
| `CEC2020RC15` | Speed reducer | 7 | 11 | 0 | 2994.4244658 |
| `CEC2020RC16` | Industrial refrigeration system | 14 | 15 | 0 | 0.032213000814 |
| `CEC2020RC17` | Tension/compression spring (case 1) | 3 | 4 | 0 | 0.012665232788 |
| `CEC2020RC18` | Pressure vessel | 4 | 4 | 0 | 6059.714335 |
| `CEC2020RC19` | Welded beam | 4 | 5 | 0 | 1.6702177263 |
| `CEC2020RC20` | Three-bar truss | 2 | 3 | 0 | 263.89584338 |
| `CEC2020RC21` | Multiple disk clutch brake | 5 | 8 | 0 | 0.2352424579 |
| `CEC2020RC22` | Planetary gear train | 9 | 10 | 1 | 0.52558865971 |
| `CEC2020RC23` | Step-cone pulley | 5 | 8 | 3 | 16.069868725 |
| `CEC2020RC24` | Robot gripper | 7 | 7 | 0 | 2.5287918415 |
| `CEC2020RC25` | Hydrostatic thrust bearing | 4 | 7 | 0 | 1616.1197651 |
| `CEC2020RC26` | Four-stage gear box | 22 | 86 | 0 | 35.359231973 |
| `CEC2020RC27` | 10-bar truss | 10 | 3 | 0 | 524.45076066 |
| `CEC2020RC28` | Rolling element bearing | 10 | 9 | 0 | 16958.202287 |
| `CEC2020RC29` | Gas transmission compressor | 4 | 1 | 0 | 2964895.4173 |
| `CEC2020RC30` | Tension/compression spring (case 2) | 3 | 8 | 0 | 2.658559166 |
| `CEC2020RC31` | Gear train | 4 | 0 | 0 | 0 |
| `CEC2020RC32` | Himmelblau's problem | 5 | 6 | 0 | -30665.538672 |
| `CEC2020RC33` | Topology optimization | 30 | 30 | 0 | 2.639346497 |

The best known values are those of the report, except when they cannot be attained with the reference code (RC18, RC28 and RC30) or when a better feasible solution was found with it (RC22 and RC25). The value of RC24 depends on the local search of the reference code.

## RC15: Speed Reducer

$$
\begin{aligned}
f(\mathbf{x}) &= 0.7854 x_1 x_2^2 \left(3.3333 x_3^2 + 14.9334 x_3 - 43.0934\right) - 1.508 x_1 \left(x_6^2 + x_7^2\right) \\
&\quad + 7.477 \left(x_6^3 + x_7^3\right) + 0.7854 \left(x_4 x_6^2 + x_5 x_7^2\right) \\
g_1(\mathbf{x}) &= 27 - x_1 x_2^2 x_3 \leq 0 \\
g_2(\mathbf{x}) &= 397.5 - x_1 x_2^2 x_3^2 \leq 0 \\
g_3(\mathbf{x}) &= 1.93 - \frac{x_2 x_3 x_6^4}{x_4^3} \leq 0 \\
g_4(\mathbf{x}) &= 1.93 - \frac{x_2 x_3 x_7^4}{x_5^3} \leq 0 \\
g_5(\mathbf{x}) &= \frac{10}{x_6^3} \sqrt{16.91 \times 10^6 + \left(\frac{745 x_4}{x_2 x_3}\right)^2} - 1100 \leq 0 \\
g_6(\mathbf{x}) &= \frac{10}{x_7^3} \sqrt{157.5 \times 10^6 + \left(\frac{745 x_5}{x_2 x_3}\right)^2} - 850 \leq 0 \\
g_7(\mathbf{x}) &= x_2 x_3 - 40 \leq 0 \\
g_8(\mathbf{x}) &= 5 - \frac{x_1}{x_2} \leq 0 \\
g_9(\mathbf{x}) &= \frac{x_1}{x_2} - 12 \leq 0 \\
g_{10}(\mathbf{x}) &= 1.5 x_6 - x_4 + 1.9 \leq 0 \\
g_{11}(\mathbf{x}) &= 1.1 x_7 - x_5 + 1.9 \leq 0
\end{aligned}
$$

with $x_1 \in [2.6, 3.6]$, $x_2 \in [0.7, 0.8]$, $x_3 \in [17, 28]$, $x_4, x_5 \in [7.3, 8.3]$, $x_6 \in [2.9, 3.9]$ and $x_7 \in [5, 5.5]$.

## RC16: Industrial Refrigeration System

$$
\begin{aligned}
f(\mathbf{x}) &= 63098.88 x_2 x_4 x_{12} + 5441.5 x_2^2 x_{12} + 115055.5 x_2^{1.664} x_6 + 6172.27 x_2^2 x_6 \\
&\quad + 63098.88 x_1 x_3 x_{11} + 5441.5 x_1^2 x_{11} + 115055.5 x_1^{1.664} x_5 + 6172.27 x_1^2 x_5 \\
&\quad + 140.53 x_1 x_{11} + 281.29 x_3 x_{11} + 70.26 x_1^2 + 281.29 x_1 x_3 + 281.29 x_3^2 \\
&\quad + 14437 x_8^{1.8812} x_{12}^{0.3424} \frac{x_{10} x_1^2 x_7}{x_{14} x_9} + 20470.2 x_7^{2.893} x_{11}^{0.316} x_1^2 \\
g_1(\mathbf{x}) &= \frac{1.524}{x_7} - 1 \leq 0 \\
g_2(\mathbf{x}) &= \frac{1.524}{x_8} - 1 \leq 0 \\
g_3(\mathbf{x}) &= 0.07789 x_1 - \frac{2 x_9}{x_7} - 1 \leq 0 \\
g_4(\mathbf{x}) &= \frac{7.05305 x_1^2 x_{10}}{x_9 x_8 x_2 x_{14}} - 1 \leq 0 \\
g_5(\mathbf{x}) &= \frac{0.0833 x_{14}}{x_{13}} - 1 \leq 0 \\
g_6(\mathbf{x}) &= 0.04771 x_{10} x_8^{1.8812} x_{12}^{0.3424} - 1 \leq 0 \\
g_7(\mathbf{x}) &= 0.0488 x_9 x_7^{1.893} x_{11}^{0.316} - 1 \leq 0 \\
g_8(\mathbf{x}) &= \frac{0.0099 x_1}{x_3} - 1 \leq 0 \\
g_9(\mathbf{x}) &= \frac{0.0193 x_2}{x_4} - 1 \leq 0 \\
g_{10}(\mathbf{x}) &= \frac{0.0298 x_1}{x_5} - 1 \leq 0 \\
g_{11}(\mathbf{x}) &= \frac{47.136 x_2^{0.333} x_{12}}{x_{10}} - 1.333 x_8 x_{13}^{2.1195} + \frac{62.08 x_{13}^{2.1195} x_8^{0.2}}{x_{12} x_{10}} - 1 \leq 0 \\
g_{12}(\mathbf{x}) &= \frac{0.056 x_2}{x_6} - 1 \leq 0 \\
g_{13}(\mathbf{x}) &= \frac{2}{x_9} - 1 \leq 0 \\
g_{14}(\mathbf{x}) &= \frac{2}{x_{10}} - 1 \leq 0 \\
g_{15}(\mathbf{x}) &= \frac{x_{12}}{x_{11}} - 1 \leq 0
\end{aligned}
$$

with $x_i \in [0.001, 5]$.

## RC17: Tension/Compression Spring (Case 1)

The variables are the wire diameter $x_1$, the mean coil diameter $x_2$ and the number of active coils $x_3$.

$$
\begin{aligned}
f(\mathbf{x}) &= x_1^2 x_2 \left(2 + x_3\right) \\
g_1(\mathbf{x}) &= 1 - \frac{x_2^3 x_3}{71785 x_1^4} \leq 0 \\
g_2(\mathbf{x}) &= \frac{4 x_2^2 - x_1 x_2}{12566 \left(x_2 x_1^3 - x_1^4\right)} + \frac{1}{5108 x_1^2} - 1 \leq 0 \\
g_3(\mathbf{x}) &= 1 - \frac{140.45 x_1}{x_2^2 x_3} \leq 0 \\
g_4(\mathbf{x}) &= \frac{x_1 + x_2}{1.5} - 1 \leq 0
\end{aligned}
$$

with $x_1 \in [0.05, 2]$, $x_2 \in [0.25, 1.3]$ and $x_3 \in [2, 15]$.

## RC18: Pressure Vessel

$$
\begin{aligned}
t_1 &= 0.0625 \operatorname{round}(x_1) \\
t_2 &= 0.0625 \operatorname{round}(x_2) \\
f(\mathbf{x}) &= 0.6224 t_1 x_3 x_4 + 1.7781 t_2 x_3^2 + 3.1661 t_1^2 x_4 + 19.84 t_1^2 x_3 \\
g_1(\mathbf{x}) &= 0.0193 x_3 - t_1 \leq 0 \\
g_2(\mathbf{x}) &= 0.00954 x_3 - t_2 \leq 0 \\
g_3(\mathbf{x}) &= 1296000 - \pi x_3^2 x_4 - \frac{4}{3} \pi x_3^3 \leq 0 \\
g_4(\mathbf{x}) &= x_4 - 240 \leq 0
\end{aligned}
$$

with $x_1, x_2 \in [0.51, 99.49]$ and $x_3, x_4 \in [10, 200]$.

## RC19: Welded Beam

$$
\begin{aligned}
f(\mathbf{x}) &= 1.10471 x_1^2 x_2 + 0.04811 x_3 x_4 \left(14 + x_2\right) \\
g_1(\mathbf{x}) &= \tau - 13600 \leq 0 \\
g_2(\mathbf{x}) &= \frac{6 P L}{x_4 x_3^2} - 30000 \leq 0 \\
g_3(\mathbf{x}) &= x_1 - x_4 \leq 0 \\
g_4(\mathbf{x}) &= \frac{6 P L^3}{E x_3^2 x_4} - 0.25 \leq 0 \\
g_5(\mathbf{x}) &= P - P_c \leq 0 \\
\tau &= \sqrt{\tau_1^2 + \frac{\tau_1 \tau_2 x_2}{R} + \tau_2^2} \\
\tau_1 &= \frac{P}{\sqrt{2} x_1 x_2} \\
\tau_2 &= \frac{P R}{J} \left(L + \frac{x_2}{2}\right) \\
R &= \sqrt{\frac{x_2^2}{4} + \left(\frac{x_1 + x_3}{2}\right)^2} \\
J &= 2 \sqrt{2} x_1 x_2 \left(\frac{x_2^2}{4} + \left(\frac{x_1 + x_3}{2}\right)^2\right) \\
P_c &= \frac{4.013 E}{L^2} \sqrt{\frac{x_3^2 x_4^6}{30}} \left(1 - \frac{x_3}{2 L} \sqrt{\frac{E}{4 G}}\right)
\end{aligned}
$$

with $P = 6000$, $L = 14$, $E = 30 \times 10^6$, $G = 12 \times 10^6$, $x_1 \in [0.125, 2]$, $x_2, x_3 \in [0.1, 10]$ and $x_4 \in [0.1, 2]$. The deflection $g_4$ and the buckling load $P_c$ are those of the reference code, which differ from the classical formulation (see [RE32](./re.md#re32-welded-beam-design)).

## RC20: Three-Bar Truss

$$
\begin{aligned}
f(\mathbf{x}) &= 100 \left(2 \sqrt{2} x_1 + x_2\right) \\
g_1(\mathbf{x}) &= \frac{2 \left(\sqrt{2} x_1 + x_2\right)}{\sqrt{2} x_1^2 + 2 x_1 x_2} - 2 \leq 0 \\
g_2(\mathbf{x}) &= \frac{2 x_2}{\sqrt{2} x_1^2 + 2 x_1 x_2} - 2 \leq 0 \\
g_3(\mathbf{x}) &= \frac{2}{\sqrt{2} x_2 + x_1} - 2 \leq 0
\end{aligned}
$$

with $x_1, x_2 \in [0, 1]$.

## RC21: Multiple Disk Clutch Brake

The variables are the inner $x_1$ and outer $x_2$ radii, the thickness of the discs $x_3$, the actuating force $x_4$ and the number of friction surfaces $x_5$.

$$
\begin{aligned}
f(\mathbf{x}) &= 7.8 \times 10^{-6} \pi \left(x_2^2 - x_1^2\right) x_3 \left(x_5 + 1\right) \\
g_1(\mathbf{x}) &= x_1 - x_2 + 20 \leq 0 \\
g_2(\mathbf{x}) &= \left(x_5 + 1\right) \left(x_3 + 0.5\right) - 30 \leq 0 \\
g_3(\mathbf{x}) &= p - 1 \leq 0 \\
g_4(\mathbf{x}) &= p V - 10 \leq 0 \\
g_5(\mathbf{x}) &= V - 10 \leq 0 \\
g_6(\mathbf{x}) &= T - 15 \leq 0 \\
g_7(\mathbf{x}) &= 60 - M \leq 0 \\
g_8(\mathbf{x}) &= -T \leq 0 \\
p &= \frac{x_4}{\pi \left(x_2^2 - x_1^2\right)} \\
V &= \frac{2}{3} \cdot \frac{250 \pi}{30} \cdot \frac{x_2^3 - x_1^3}{x_1^2 x_2^2} \\
M &= \frac{2}{3} \cdot 0.6 x_4 x_5 \frac{x_2^3 - x_1^3}{x_2^2 - x_1^2} \\
T &= \frac{55 \cdot 250 \pi}{30 \left(M + 3\right)}
\end{aligned}
$$

with $x_1 \in [60, 80]$, $x_2 \in [90, 110]$, $x_3 \in [1, 3]$, $x_4 \in [0, 1000]$ and $x_5 \in [2, 9]$.

## RC22: Planetary Gear Train

Minimizes the largest error of the gear ratios. All variables are rounded: $x_1$ to $x_6$ are the numbers of teeth $N_1$ to $N_6$, $x_7$ is the index of the number of planets $p \in \{3, 4, 5\}$, and $x_8$ and $x_9$ are the indices of the modules $m_1, m_2 \in \{1.75, 2, 2.25, 2.5, 2.75, 3\}$.

$$
\begin{aligned}
f(\mathbf{x}) &= \max\{i_1 - 3.11,\, i_2 - 1.84,\, i_R + 3.11\} \\
i_1 &= \frac{N_6}{N_4} \\
i_2 &= \frac{N_6 \left(N_1 N_3 + N_2 N_4\right)}{N_1 N_3 \left(N_6 - N_4\right)} \\
i_R &= -\frac{N_2 N_6}{N_1 N_3} \\
g_1(\mathbf{x}) &= m_2 \left(N_6 + 2.5\right) - 220 \leq 0 \\
g_2(\mathbf{x}) &= m_1 \left(N_1 + N_2\right) + m_1 \left(N_2 + 2\right) - 220 \leq 0 \\
g_3(\mathbf{x}) &= m_2 \left(N_4 + N_5\right) + m_2 \left(N_5 + 2\right) - 220 \leq 0 \\
g_4(\mathbf{x}) &= \left| m_1 \left(N_1 + N_2\right) - m_2 \left(N_6 - N_3\right) \right| - m_1 - m_2 \leq 0 \\
g_5(\mathbf{x}) &= N_2 + 2.5 - \left(N_1 + N_2\right) \sin\left(\frac{\pi}{p}\right) \leq 0 \\
g_6(\mathbf{x}) &= N_3 + 2.5 - \left(N_6 - N_3\right) \sin\left(\frac{\pi}{p}\right) \leq 0 \\
g_7(\mathbf{x}) &= N_5 + 2.5 - \left(N_4 + N_5\right) \sin\left(\frac{\pi}{p}\right) \leq 0 \\
g_8(\mathbf{x}) &= \left(N_3 + N_5 + 2.5\right)^2 - \left(N_6 - N_3\right)^2 - \left(N_4 + N_5\right)^2 \\
&\quad + 2 \left(N_6 - N_3\right) \left(N_4 + N_5\right) \cos\left(\frac{2 \pi}{p} - \beta\right) \leq 0 \\
g_9(\mathbf{x}) &= 2 N_3 + N_4 + 5 - N_6 \leq 0 \\
g_{10}(\mathbf{x}) &= N_4 + 2 N_5 + 5 - N_6 \leq 0 \\
h_1(\mathbf{x}) &= \left(N_6 - N_4\right) \bmod p = 0 \\
\beta &= \arccos\left(\frac{\left(N_6 - N_3\right)^2 + \left(N_4 + N_5\right)^2 - \left(N_3 + N_5\right)^2}{2 \left(N_6 - N_3\right) \left(N_4 + N_5\right)}\right)
\end{aligned}
$$

with $x_1 \in [16.51, 96.49]$, $x_2 \in [13.51, 54.49]$, $x_3, x_5 \in [13.51, 51.49]$, $x_4 \in [16.51, 46.49]$, $x_6 \in [47.51, 124.49]$, $x_7 \in [0.51, 3.49]$ and $x_8, x_9 \in [0.51, 6.49]$. If $\beta$ is undefined, $g_8 = 10^6$.

## RC23: Step-Cone Pulley

The variables are the diameters $d_i = 10^{-3} x_i$ of the four steps and the width $w = 10^{-3} x_5$ of the belt.

$$
\begin{aligned}
f(\mathbf{x}) &= \rho w \frac{\pi}{4} \sum_{i=1}^{4} d_i^2 \left(1 + \frac{N_i^2}{N^2}\right) \\
g_i(\mathbf{x}) &= 2 - R_i \leq 0, & i &= 1, \dots, 4 \\
g_{4+i}(\mathbf{x}) &= 0.75 \cdot 745.6998 - P_i \leq 0, & i &= 1, \dots, 4 \\
h_i(\mathbf{x}) &= C_1 - C_{i+1} = 0, & i &= 1, 2, 3 \\
C_i &= \frac{\pi d_i}{2} \left(1 + \frac{N_i}{N}\right) + \frac{\left(\frac{N_i}{N} - 1\right)^2 d_i^2}{4 a} + 2 a \\
R_i &= \exp\left(\mu \left[\pi - 2 \arcsin\left(\left(\frac{N_i}{N} - 1\right) \frac{d_i}{2 a}\right)\right]\right) \\
P_i &= s t w \left(1 - \frac{1}{R_i}\right) \frac{\pi d_i N_i}{60}
\end{aligned}
$$

with $\rho = 7200$, $a = 3$, $\mu = 0.35$, $s = 1.75 \times 10^6$, $t = 8 \times 10^{-3}$, $N = 350$, $(N_1, N_2, N_3, N_4) = (750, 450, 250, 150)$, $x_1, x_2 \in [0, 60]$ and $x_3, x_4, x_5 \in [0, 90]$.

## RC24: Robot Gripper

Minimizes the difference between the largest and the smallest gripping forces over the displacement $z$ of the actuator. The variables are $(a, b, c, e, f, l, \delta)$, the dimensions of the mechanism and an angle.

$$
\begin{aligned}
f(\mathbf{x}) &= \max_z F(\mathbf{x}, z) - \min_z F(\mathbf{x}, z), \qquad 0 \leq z \leq Z_{max} \\
F(\mathbf{x}, z) &= \frac{P b \sin(\alpha(z) + \beta(z))}{2 c \cos \alpha(z)} \\
\alpha(z) &= \arccos\left(\frac{a^2 + r(z)^2 - b^2}{2 a\, r(z)}\right) + \arctan\left(\frac{e}{l - z}\right) \\
\beta(z) &= \arccos\left(\frac{b^2 + r(z)^2 - a^2}{2 b\, r(z)}\right) - \arctan\left(\frac{e}{l - z}\right) \\
r(z) &= \sqrt{(l - z)^2 + e^2} \\
y(z) &= 2 \left(e + f + c \sin(\beta(z) + \delta)\right) \\
g_1(\mathbf{x}) &= y(Z_{max}) - 50 \leq 0 \\
g_2(\mathbf{x}) &= -y(Z_{max}) \leq 0 \\
g_3(\mathbf{x}) &= 100 - y(0) \leq 0 \\
g_4(\mathbf{x}) &= y(0) - 150 \leq 0 \\
g_5(\mathbf{x}) &= l^2 + e^2 - (a + b)^2 \leq 0 \\
g_6(\mathbf{x}) &= b^2 - (a - e)^2 - (l - Z_{max})^2 \leq 0 \\
g_7(\mathbf{x}) &= Z_{max} - l \leq 0
\end{aligned}
$$

with $P = 100$, $Z_{max} = 99.9999$, $a, b, f \in [10, 150]$, $c \in [100, 200]$, $e \in [0, 50]$, $l \in [100, 300]$ and $\delta \in [1, 3.14]$. The extremes over $z$ are found by the same bounded local search as the reference code (`fminbnd`), so they may be local. Undefined values are replaced by $10^4$.

## RC25: Hydrostatic Thrust Bearing

Minimizes the power loss. The variables are the bearing step radius $R$, the recess radius $R_o$, the oil viscosity $\mu$ and the flow rate $Q$.

$$
\begin{aligned}
f(\mathbf{x}) &= \frac{1}{12} \left(\frac{Q P_o}{0.7} + E_f\right) \\
g_1(\mathbf{x}) &= 101000 - W \leq 0 \\
g_2(\mathbf{x}) &= P_o - 1000 \leq 0 \\
g_3(\mathbf{x}) &= \Delta T - 50 \leq 0 \\
g_4(\mathbf{x}) &= 0.001 - h \leq 0 \\
g_5(\mathbf{x}) &= R_o - R \leq 0 \\
g_6(\mathbf{x}) &= \frac{0.0307}{386.4 P_o} \cdot \frac{Q}{2 \pi R h} - 0.001 \leq 0 \\
g_7(\mathbf{x}) &= \frac{W}{\pi \left(R^2 - R_o^2\right) + 10^{-5}} - 5000 \leq 0 \\
W &= \frac{\pi P_o}{2} \cdot \frac{R^2 - R_o^2}{\ln\left(\frac{R}{R_o}\right) - 10^{-5}} \\
P_o &= \frac{6 \mu Q}{\pi h^3} \ln\left(\frac{R}{R_o}\right) \\
E_f &= 9336 \cdot 0.0307 \cdot 0.5 Q \Delta T \\
\Delta T &= 2 \left(10^{P_l} - 560\right) \\
P_l &= \frac{\log_{10}\left(\log_{10}\left(8.122 \times 10^6 \mu + 0.8\right)\right) - 10.04}{-3.55} \\
h &= \left(\frac{2 \pi 750}{60}\right)^2 \frac{2 \pi \mu}{E_f} \left(\frac{R^4}{4} - \frac{R_o^4}{4}\right) - 10^{-5}
\end{aligned}
$$

with $R, R_o, Q \in [1, 16]$ and $\mu \in [10^{-6}, 16 \times 10^{-6}]$.

## RC26: Four-Stage Gear Box

Minimizes the weight of a gear box with four stages. All variables are rounded: $x_1$ to $x_8$ are the numbers of teeth of the pinions $N_{pi}$ and gears $N_{gi}$ ($N_{p1}, N_{g1}, N_{p2}, \dots$), $x_9$ to $x_{12}$ the indices of the thicknesses $b_i \in \{3.175, 5.715, 8.255, 12.7\}$, and $x_{13}$ to $x_{22}$ the indices of the positions $x_{p1}, x_{g1}, \dots, x_{g4}, y_{p1}, y_{g1}, \dots, y_{g4} \in \{12.7, 25.4, \dots, 114.3\}$.

$$
f(\mathbf{x}) = \frac{\pi}{1000} \sum_{i=1}^{4} \frac{b_i c_i^2 \left(N_{pi}^2 + N_{gi}^2\right)}{\left(N_{pi} + N_{gi}\right)^2}, \qquad c_i = \sqrt{(x_{gi} - x_{p1})^2 + (y_{gi} - y_{p1})^2}
$$

The 86 constraints are, for each stage $i = 1, \dots, 4$, with $s_i = N_{pi} + N_{gi}$:

$$
\begin{aligned}
\text{Bending strength:} \quad & T_i \frac{s_i^2}{4 b_i c_i^2 N_{pi}} - \frac{\sigma_N J_R}{0.0167\, W K_o K_m} \leq 0 \\
\text{Contact strength:} \quad & T_i \frac{s_i^3}{4 b_i c_i^2 N_{gi} N_{pi}^2} - \left(\frac{\sigma_H}{C_p}\right)^2 \frac{\sin\varphi \cos\varphi}{0.0334\, W K_o K_m} \leq 0 \\
\text{Contact ratio:} \quad & 1.4 \pi \cos\varphi - \kappa(N_{pi}) - \kappa(N_{gi}) + \frac{s_i \sin\varphi}{2} \leq 0 \\
\text{Minimum size:} \quad & 25.4 - \frac{2 c_i N_{pi}}{s_i} \leq 0, \qquad 25.4 - \frac{2 c_i N_{gi}}{s_i} \leq 0 \\
\text{Housing:} \quad & \xi + r - 127 \leq 0, \qquad r - \xi \leq 0
\end{aligned}
$$

$$
\begin{aligned}
\text{Teeth and thickness:} \quad & (\underline{q}_k c_i - s_i)(-1)^k \prod_{j \neq k} (b_i - B_j) \leq 0, & k &= 1, \dots, 4 \\
& (s_i - \overline{q}_k c_i)(-1)^k \prod_{j \neq k} (b_i - B_j) \leq 0, & k &= 1, \dots, 4 \\
\text{Output speed:} \quad & 245 - \omega \leq 0, \qquad \omega - 255 \leq 0, & \omega &= 5000 \prod_{i=1}^{4} \frac{N_{pi}}{N_{gi}}
\end{aligned}
$$

where

$$
\begin{aligned}
T_i &= \frac{366000}{5000 \pi} \prod_{j < i} \frac{N_{gj}}{N_{pj}} + \frac{2 c_i N_{pi}}{s_i} \\
\kappa(N) &= N \sqrt{\frac{\sin^2 \varphi}{4} + \frac{1}{N} + \frac{1}{N^2}}
\end{aligned}
$$

* The housing constraints apply to the horizontal and vertical positions $\xi$ of each gear, with $r = (N_{gi} + 2) c_i / s_i$, and of each pinion, with $r = (N_{pi} + 2) c_i / s_i$. The pinions of the stages 2 to 4 use the position of the gear of their own stage.
* The limits of the ratio between teeth and distance are $\underline{q} = (0.945, 0.646, 0.504, 0)$ and $\overline{q} = (1.812, 0.945, 0.646, 0.504)$, for the thicknesses $B = (3.175, 5.715, 8.255, 12.7)$. In the reference code, two of the upper limits ($k = 3$, $i = 3, 4$) use the pinion of the previous stage in $s_i$.
* The constants are $\varphi = 20°$, $\sigma_N = 2090$, $J_R = 0.2$, $\sigma_H = 3290$, $C_p = 464$, $W = 55.9$, $K_o = 1.5$ and $K_m = 1.6$.

The domain is $x_1, \dots, x_8 \in [6.51, 76.49]$, $x_9, \dots, x_{12} \in [0.51, 4.49]$ and $x_{13}, \dots, x_{22} \in [0.51, 9.49]$. Undefined constraints are replaced by $10^6$.

## RC27: 10-Bar Truss

Minimizes the mass of a truss under constraints on its first three natural frequencies. The variables are the areas $A_i$ of the bars.

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i=1}^{10} \rho L_i A_i \\
g_1(\mathbf{x}) &= \frac{7}{\omega_1} - 1 \leq 0, \qquad g_2(\mathbf{x}) = \frac{15}{\omega_2} - 1 \leq 0, \qquad g_3(\mathbf{x}) = \frac{20}{\omega_3} - 1 \leq 0 \\
\mathbf{K}(\mathbf{x})\, \boldsymbol{\phi}_j &= (2 \pi \omega_j)^2\, \mathbf{M}(\mathbf{x})\, \boldsymbol{\phi}_j
\end{aligned}
$$

where $L_i$ are the lengths of the bars and $\mathbf{K}$ and $\mathbf{M}$ are the stiffness and (consistent) mass matrices of the structure, with a mass of 454 kg added to each free node, $E = 6.98 \times 10^{10}$ Pa, $\rho = 2770$ kg/m³ and $A_i \in [0.645 \times 10^{-4}, 50 \times 10^{-4}]$ m².

## RC28: Rolling Element Bearing

The variables are $(D_m, D_b, Z, f_i, f_o, K_{min}, K_{max}, \varepsilon, e, \chi)$: the pitch and ball diameters, the number of balls (rounded), the curvature coefficients of the raceways and five factors of the constraints.

$$
\begin{aligned}
f(\mathbf{x}) &= \begin{cases} f_c Z^{2/3} D_b^{1.8}, & D_b \leq 25.4 \\ 3.647 f_c Z^{2/3} D_b^{1.4}, & D_b > 25.4 \end{cases} \\
g_1(\mathbf{x}) &= Z - 1 - \frac{\phi_0}{2 \arcsin\left(\frac{D_b}{D_m}\right)} \leq 0 \\
g_2(\mathbf{x}) &= K_{min} \left(D - d\right) - 2 D_b \leq 0 \\
g_3(\mathbf{x}) &= 2 D_b - K_{max} \left(D - d\right) \leq 0 \\
g_4(\mathbf{x}) &= \chi B_w - D_b \leq 0 \\
g_5(\mathbf{x}) &= 0.5 \left(D + d\right) - D_m \leq 0 \\
g_6(\mathbf{x}) &= D_m - \left(0.5 + e\right) \left(D + d\right) \leq 0 \\
g_7(\mathbf{x}) &= \varepsilon D_b - 0.5 \left(D - D_m - D_b\right) \leq 0 \\
g_8(\mathbf{x}) &= 0.515 - f_i \leq 0 \\
g_9(\mathbf{x}) &= 0.515 - f_o \leq 0 \\
f_c &= 37.91 \left(1 + \left(1.04 \left(\frac{1 - \gamma}{1 + \gamma}\right)^{1.72} \left(\frac{f_i \left(2 f_o - 1\right)}{f_o \left(2 f_i - 1\right)}\right)^{0.41}\right)^{10/3}\right)^{-0.3} \\
&\quad \cdot \frac{\gamma^{0.3} \left(1 - \gamma\right)^{1.39}}{\left(1 + \gamma\right)^{1/3}} \left(\frac{2 f_i}{2 f_i - 1}\right)^{0.41} \\
\gamma &= \frac{D_b}{D_m} \\
\phi_0 &= 2 \pi - 2 \arccos\left(\frac{u^2 + v^2 - \left(\frac{d}{2} + \frac{T}{4}\right)^2}{2 u v}\right) \\
u &= \frac{D - d}{2} - \frac{3 T}{4} \\
v &= \frac{D}{2} - \frac{T}{4} - D_b \\
T &= D - d - 2 D_b
\end{aligned}
$$

with $D = 160$, $d = 90$, $B_w = 30$, $D_m \in [125, 150]$, $D_b \in [10.5, 31.5]$, $Z \in [4.51, 50.49]$, $f_i, f_o \in [0.515, 0.6]$, $K_{min} \in [0.4, 0.5]$, $K_{max} \in [0.6, 0.7]$, $\varepsilon \in [0.3, 0.4]$, $e \in [0.02, 0.1]$ and $\chi \in [0.6, 0.85]$.

:::note
The dynamic load capacity is maximized in the original problem, but the reference code minimizes it.
:::

## RC29: Gas Transmission Compressor

$$
\begin{aligned}
f(\mathbf{x}) &= 8.61 \times 10^5 x_1^{1/2} x_2 x_3^{-2/3} x_4^{-1/2} + 3.69 \times 10^4 x_3 + 7.72 \times 10^8 x_1^{-1} x_2^{0.219} - 765.43 \times 10^6 x_1^{-1} \\
g_1(\mathbf{x}) &= \frac{x_4}{x_2^2} + \frac{1}{x_2^2} - 1 \leq 0
\end{aligned}
$$

with $x_1 \in [20, 50]$, $x_2 \in [1, 10]$, $x_3 \in [20, 50]$ and $x_4 \in [0.1, 60]$.

## RC30: Tension/Compression Spring (Case 2)

The variables are the number of coils $N$ ($x_1$, rounded), the outer diameter $x_2$ and the index $x_3$ (rounded) of the wire diameter $d$ in a list of 42 values.

$$
\begin{aligned}
f(\mathbf{x}) &= \frac{\pi^2 x_2 d^2 \left(N + 2\right)}{4} \\
g_1(\mathbf{x}) &= \frac{8000 C_f x_2}{\pi d^3} - 189000 \leq 0 \\
g_2(\mathbf{x}) &= l_f - 14 \leq 0 \\
g_3(\mathbf{x}) &= 0.2 - d \leq 0 \\
g_4(\mathbf{x}) &= x_2 - 3 \leq 0 \\
g_5(\mathbf{x}) &= 3 - \frac{x_2}{d} \leq 0 \\
g_6(\mathbf{x}) &= \sigma_p - 6 \leq 0 \\
g_7(\mathbf{x}) &= \sigma_p + \frac{700}{K} + 1.05 \left(N + 2\right) d - l_f \leq 0 \\
g_8(\mathbf{x}) &= 1.25 - \frac{700}{K} \leq 0 \\
C_f &= \frac{4 x_2 / d - 1}{4 x_2 / d - 4} + \frac{0.615 d}{x_2} \\
K &= \frac{11.5 \times 10^6 d^4}{8 N x_2^3} \\
\sigma_p &= \frac{300}{K} \\
l_f &= \frac{1000}{K} + 1.05 \left(N + 2\right) d
\end{aligned}
$$

with $x_1 \in [0.51, 70.49]$, $x_2 \in [0.6, 3]$ and $x_3 \in [0.51, 42.49]$.

## RC31: Gear Train

$$
\begin{aligned}
f(\mathbf{x}) &= \left(\frac{1}{6.931} - \frac{x_1 x_2}{x_3 x_4}\right)^2
\end{aligned}
$$

with $x_i \in [12, 60]$. The variables are integers in the original problem, but continuous in the reference code.

## RC32: Himmelblau's Problem

$$
\begin{aligned}
f(\mathbf{x}) &= 5.3578547 x_3^2 + 0.8356891 x_1 x_5 + 37.293239 x_1 - 40792.141 \\
g_1(\mathbf{x}) &= G_1 - 92 \leq 0 \\
g_2(\mathbf{x}) &= -G_1 \leq 0 \\
g_3(\mathbf{x}) &= G_2 - 110 \leq 0 \\
g_4(\mathbf{x}) &= 90 - G_2 \leq 0 \\
g_5(\mathbf{x}) &= G_3 - 25 \leq 0 \\
g_6(\mathbf{x}) &= 20 - G_3 \leq 0 \\
G_1 &= 85.334407 + 0.0056858 x_2 x_5 + 0.0006262 x_1 x_4 - 0.0022053 x_3 x_5 \\
G_2 &= 80.51249 + 0.0071317 x_2 x_5 + 0.0029955 x_1 x_2 + 0.0021813 x_3^2 \\
G_3 &= 9.300961 + 0.0047026 x_3 x_5 + 0.0012547 x_1 x_3 + 0.0019085 x_3 x_4
\end{aligned}
$$

with $x_1 \in [78, 102]$, $x_2 \in [33, 45]$ and $x_3, x_4, x_5 \in [27, 45]$.

## RC33: Topology Optimization

Minimizes the compliance of a plate discretized into $3 \times 10$ square elements. The variables are the densities $x_e \in [0.001, 1]$ of the elements.

$$
\begin{aligned}
f(\mathbf{x}) &= \mathbf{u}^T \mathbf{K}(\mathbf{x})\, \mathbf{u} = \sum_{e=1}^{30} x_e^3\, \mathbf{u}_e^T \mathbf{k}_0 \mathbf{u}_e, \qquad \mathbf{K}(\mathbf{x})\, \mathbf{u} = \mathbf{f} \\
g_e(\mathbf{x}) &= \frac{1}{x_e \sum_i H_{ei}} \sum_{i=1}^{30} H_{ei}\, x_i \left(-3 x_i^2\, \mathbf{u}_i^T \mathbf{k}_0 \mathbf{u}_i\right) \leq 0, \qquad e = 1, \dots, 30
\end{aligned}
$$

where $\mathbf{u}$ are the displacements, $\mathbf{k}_0$ is the stiffness matrix of an element ($E = 2.06 \times 10^8$, $\nu = 0.3$) and $H_{ei} = \max\{0, 1.5 - \operatorname{dist}(e, i)\}$ filters the sensitivities of neighboring elements. One of the sides of the plate is fixed and a vertical force of $-10000$ is applied to the opposite corner. The constraints are always satisfied.

## References

* A. Kumar, G. Wu, M. Z. Ali, R. Mallipeddi, P. N. Suganthan, and S. Das, "A test-suite of non-convex constrained optimization problems from the real-world and some baseline results," *Swarm and Evolutionary Computation*, vol. 56, art. 100693, 2020. [doi:10.1016/j.swevo.2020.100693](https://doi.org/10.1016/j.swevo.2020.100693)
