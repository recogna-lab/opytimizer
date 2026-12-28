---
sidebar_position: 9
title: RE Suite
---

# RE Suite

The suite of Tanabe and Ishibuchi (2020). The first digit of the name is the number of objectives $M$. Every objective is minimized. In the problems marked with a violation, the last objective is the sum of the violations of the original constraints:

$$
\operatorname{viol}(\mathbf{x}) = \sum_i \max\{-g_i(\mathbf{x}),\, 0\}, \qquad g_i(\mathbf{x}) \geq 0
$$

The true Pareto fronts are generally unknown: `pareto_front()` returns the approximation published by the authors, which is also the one shown here. All functions follow the reference code of the authors, which was used to compute the published results. Where the code differs from the paper or technical report, the formulation below is that of the code.

| Class | Problem | $M$ | $n$ | Variables | Violation |
| --- | --- | --- | --- | --- | --- |
| `RE21` | Four bar truss design | 2 | 4 | Continuous | |
| `RE22` | Reinforced concrete beam design | 2 | 3 | Mixed | Yes |
| `RE23` | Pressure vessel design | 2 | 4 | Mixed | Yes |
| `RE24` | Hatch cover design | 2 | 2 | Continuous | Yes |
| `RE25` | Coil compression spring design | 2 | 3 | Mixed | Yes |
| `RE31` | Two bar truss design | 3 | 3 | Continuous | Yes |
| `RE32` | Welded beam design | 3 | 4 | Continuous | Yes |
| `RE33` | Disc brake design | 3 | 4 | Continuous | Yes |
| `RE34` | Vehicle crashworthiness design | 3 | 5 | Continuous | |
| `RE35` | Speed reducer design | 3 | 7 | Mixed | Yes |
| `RE36` | Gear train design | 3 | 4 | Integer | Yes |
| `RE37` | Rocket injector design | 3 | 4 | Continuous | |
| `RE41` | Car side impact design | 4 | 7 | Continuous | Yes |
| `RE42` | Conceptual marine design | 4 | 6 | Continuous | Yes |
| `RE61` | Water resource planning | 6 | 3 | Continuous | Yes |
| `RE91` | Car cab design | 9 | 7 | Continuous | |

Integer and discrete variables are continuous in the search space and are rounded to the nearest allowed value inside the problem.

```python
from opytimizer.benchmarks import RE37

problem = RE37()
reference = problem.pareto_front(n_points=500)  # (500, 3)
```

## RE21: Four Bar Truss Design

Minimizes the structural volume and the displacement of a joint. The variables are the cross-sectional areas of the four bars.

$$
\begin{aligned}
f_1(\mathbf{x}) &= L \left(2 x_1 + \sqrt{2} x_2 + \sqrt{x_3} + x_4\right) \\
f_2(\mathbf{x}) &= \frac{F L}{E} \left(\frac{2}{x_1} + \frac{2 \sqrt{2}}{x_2} - \frac{2 \sqrt{2}}{x_3} + \frac{2}{x_4}\right)
\end{aligned}
$$

with $F = 10$, $E = 2 \times 10^5$, $L = 200$, $x_1, x_4 \in [1, 3]$ and $x_2, x_3 \in [\sqrt{2}, 3]$.

<ParetoFront problem="RE21" objectives={[2]} />

## RE22: Reinforced Concrete Beam Design

Minimizes the total cost of concrete and reinforcing steel and the constraint violation. The variables are the area of the reinforcement $x_1$, the width $x_2$ and the depth $x_3$ of the beam.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 29.4 x_1 + 0.6 x_2 x_3 \\
f_2(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= x_1 x_3 - 7.735 \frac{x_1^2}{x_2} - 180 \geq 0 \\
g_2(\mathbf{x}) &= 4 - \frac{x_3}{x_2} \geq 0
\end{aligned}
$$

with $x_1 \in [0.2, 15]$ taken from a list of 77 standard areas, $x_2 \in [0, 20]$ and $x_3 \in [0, 40]$.

<ParetoFront problem="RE22" objectives={[2]} />

## RE23: Pressure Vessel Design

Minimizes the cost of a cylindrical vessel and the constraint violation. The variables define the thickness of the shell $t_1$ and of the head $t_2$ (multiples of 0.0625), the inner radius $x_3$ and the length $x_4$.

$$
\begin{aligned}
t_1 &= 0.0625 \operatorname{round}(x_1) \\
t_2 &= 0.0625 \operatorname{round}(x_2) \\
f_1(\mathbf{x}) &= 0.6224 t_1 x_3 x_4 + 1.7781 t_2 x_3^2 + 3.1661 t_1^2 x_4 + 19.84 t_1^2 x_3 \\
f_2(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= t_1 - 0.0193 x_3 \geq 0 \\
g_2(\mathbf{x}) &= t_2 - 0.00954 x_3 \geq 0 \\
g_3(\mathbf{x}) &= \pi x_3^2 x_4 + \frac{4}{3} \pi x_3^3 - 1296000 \geq 0
\end{aligned}
$$

with $x_1, x_2 \in [1, 100]$, $x_3 \in [10, 200]$ and $x_4 \in [10, 240]$.

<ParetoFront problem="RE23" objectives={[2]} />

## RE24: Hatch Cover Design

Minimizes the weight of the cover and the constraint violation. The variables are the thickness of the flange $x_1$ and the height of the beam $x_2$.

$$
\begin{aligned}
f_1(\mathbf{x}) &= x_1 + 120 x_2 \\
f_2(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= 1 - \frac{\sigma_b}{700} \geq 0 \\
g_2(\mathbf{x}) &= 1 - \frac{\tau}{450} \geq 0 \\
g_3(\mathbf{x}) &= 1 - \frac{\delta}{1.5} \geq 0 \\
g_4(\mathbf{x}) &= 1 - \frac{\sigma_b}{\sigma_k} \geq 0 \\
\sigma_k &= \frac{E x_1^2}{100} \\
\sigma_b &= \frac{4500}{x_1 x_2} \\
\tau &= \frac{1800}{x_2} \\
\delta &= \frac{562000}{E x_1 x_2^2}
\end{aligned}
$$

with $E = 700000$, $x_1 \in [0.5, 4]$ and $x_2 \in [0.5, 50]$.

<ParetoFront problem="RE24" objectives={[2]} />

## RE25: Coil Compression Spring Design

Minimizes the volume of steel of the spring and the constraint violation. The variables are the number of coils $x_1$ (integer), the outer diameter $x_2$ and the wire diameter $x_3$ (discrete).

$$
\begin{aligned}
f_1(\mathbf{x}) &= \frac{\pi^2 x_2 x_3^2 \left(x_1 + 2\right)}{4} \\
f_2(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= S - \frac{8 C_f F_{max} x_2}{\pi x_3^3} \geq 0 \\
g_2(\mathbf{x}) &= l_{max} - l_f \geq 0 \\
g_3(\mathbf{x}) &= \frac{x_2}{x_3} - 3 \geq 0 \\
g_4(\mathbf{x}) &= \sigma_{pm} - \sigma_p \geq 0 \\
g_5(\mathbf{x}) &= l_f - \sigma_p - \frac{F_{max} - F_p}{K} - 1.05 \left(x_1 + 2\right) x_3 \geq 0 \\
g_6(\mathbf{x}) &= \sigma_w - \frac{F_{max} - F_p}{K} \geq 0 \\
C_f &= \frac{4 x_2 / x_3 - 1}{4 x_2 / x_3 - 4} + \frac{0.615 x_3}{x_2} \\
K &= \frac{G x_3^4}{8 x_1 x_2^3} \\
\sigma_p &= \frac{F_p}{K} \\
l_f &= \frac{F_{max}}{K} + 1.05 \left(x_1 + 2\right) x_3
\end{aligned}
$$

with $F_{max} = 1000$, $S = 189000$, $l_{max} = 14$, $\sigma_{pm} = 6$, $F_p = 300$, $\sigma_w = 1.25$, $G = 11.5 \times 10^6$, $x_1 \in [1, 70]$, $x_2 \in [0.6, 3]$ and $x_3 \in [0.09, 0.5]$ taken from a list of 42 standard diameters.

<ParetoFront problem="RE25" objectives={[2]} />

## RE31: Two Bar Truss Design

Minimizes the structural volume, the stress of the first bar and the constraint violation. The variables are the areas of the bars $x_1$ and $x_2$ and the vertical distance $x_3$ between the joints.

$$
\begin{aligned}
f_1(\mathbf{x}) &= x_1 \sqrt{16 + x_3^2} + x_2 \sqrt{1 + x_3^2} \\
f_2(\mathbf{x}) &= \frac{20 \sqrt{16 + x_3^2}}{x_1 x_3} \\
f_3(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= 0.1 - f_1 \geq 0 \\
g_2(\mathbf{x}) &= 10^5 - f_2 \geq 0 \\
g_3(\mathbf{x}) &= 10^5 - \frac{80 \sqrt{1 + x_3^2}}{x_2 x_3} \geq 0
\end{aligned}
$$

with $x_1, x_2 \in [10^{-5}, 100]$ and $x_3 \in [1, 3]$.

<ParetoFront problem="RE31" objectives={[3]} />

## RE32: Welded Beam Design

Minimizes the cost, the end deflection and the constraint violation of a welded beam. The variables are the height $x_1$ and length $x_2$ of the weld and the height $x_3$ and thickness $x_4$ of the beam.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 1.10471 x_1^2 x_2 + 0.04811 x_3 x_4 \left(14 + x_2\right) \\
f_2(\mathbf{x}) &= \frac{4 P L^3}{E x_4 x_3^3} \\
f_3(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= 13600 - \tau \geq 0 \\
g_2(\mathbf{x}) &= 30000 - \frac{6 P L}{x_4 x_3^2} \geq 0 \\
g_3(\mathbf{x}) &= x_4 - x_1 \geq 0 \\
g_4(\mathbf{x}) &= P_c - P \geq 0 \\
\tau &= \sqrt{\tau_1^2 + \frac{\tau_1 \tau_2 x_2}{R} + \tau_2^2} \\
\tau_1 &= \frac{P}{\sqrt{2} x_1 x_2} \\
\tau_2 &= \frac{P R}{J} \left(L + \frac{x_2}{2}\right) \\
R &= \sqrt{\frac{x_2^2}{4} + \left(\frac{x_1 + x_3}{2}\right)^2} \\
J &= 2 \sqrt{2} x_1 x_2 \left(\frac{x_2^2}{12} + \left(\frac{x_1 + x_3}{2}\right)^2\right) \\
P_c &= \frac{4.013 E x_3 x_4^3}{6 L^2} \left(1 - \frac{x_3}{2 L} \sqrt{\frac{E}{4 G}}\right)
\end{aligned}
$$

with $P = 6000$, $L = 14$, $E = 30 \times 10^6$, $G = 12 \times 10^6$, $x_1, x_4 \in [0.125, 5]$ and $x_2, x_3 \in [0.1, 10]$.

<ParetoFront problem="RE32" objectives={[3]} />

## RE33: Disc Brake Design

Minimizes the mass of the brake, the stopping time and the constraint violation. The variables are the inner $x_1$ and outer $x_2$ radii of the discs, the engaging force $x_3$ and the number of friction surfaces $x_4$.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 4.9 \times 10^{-5} \left(x_2^2 - x_1^2\right) \left(x_4 - 1\right) \\
f_2(\mathbf{x}) &= 9.82 \times 10^6 \frac{x_2^2 - x_1^2}{x_3 x_4 \left(x_2^3 - x_1^3\right)} \\
f_3(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= x_2 - x_1 - 20 \geq 0 \\
g_2(\mathbf{x}) &= 0.4 - \frac{x_3}{3.14 \left(x_2^2 - x_1^2\right)} \geq 0 \\
g_3(\mathbf{x}) &= 1 - \frac{2.22 \times 10^{-3} x_3 \left(x_2^3 - x_1^3\right)}{\left(x_2^2 - x_1^2\right)^2} \geq 0 \\
g_4(\mathbf{x}) &= \frac{2.66 \times 10^{-2} x_3 x_4 \left(x_2^3 - x_1^3\right)}{x_2^2 - x_1^2} - 900 \geq 0
\end{aligned}
$$

with $x_1 \in [55, 80]$, $x_2 \in [75, 110]$, $x_3 \in [1000, 3000]$ and $x_4 \in [11, 20]$.

<ParetoFront problem="RE33" objectives={[3]} />

## RE34: Vehicle Crashworthiness Design

Minimizes the mass, the acceleration in a full frontal crash and the toe board intrusion in an offset frontal crash. The variables are the thicknesses of five reinforced members.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 1640.2823 + 2.3573285 x_1 + 2.3220035 x_2 + 4.5688768 x_3 + 7.7213633 x_4 + 4.4559504 x_5 \\
f_2(\mathbf{x}) &= 6.5856 + 1.15 x_1 - 1.0427 x_2 + 0.9738 x_3 + 0.8364 x_4 - 0.3695 x_1 x_4 + 0.0861 x_1 x_5 \\
&\quad + 0.3628 x_2 x_4 - 0.1106 x_1^2 - 0.3437 x_3^2 + 0.1764 x_4^2 \\
f_3(\mathbf{x}) &= -0.0551 + 0.0181 x_1 + 0.1024 x_2 + 0.0421 x_3 - 0.0073 x_1 x_2 + 0.024 x_2 x_3 \\
&\quad - 0.0118 x_2 x_4 - 0.0204 x_3 x_4 - 0.008 x_3 x_5 - 0.0241 x_2^2 + 0.0109 x_4^2
\end{aligned}
$$

with $x_i \in [1, 3]$.

<ParetoFront problem="RE34" objectives={[3]} />

## RE35: Speed Reducer Design

Minimizes the weight of the gear box, the stress of one of its shafts and the constraint violation. The number of teeth $x_3$ is an integer.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 0.7854 x_1 x_2^2 \left(\frac{10 x_3^2}{3} + 14.933 x_3 - 43.0934\right) - 1.508 x_1 \left(x_6^2 + x_7^2\right) \\
&\quad + 7.477 \left(x_6^3 + x_7^3\right) + 0.7854 \left(x_4 x_6^2 + x_5 x_7^2\right) \\
f_2(\mathbf{x}) &= \frac{\sqrt{\left(\frac{745 x_4}{x_2 x_3}\right)^2 + 1.69 \times 10^7}}{0.1 x_6^3} \\
f_3(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= \frac{1}{27} - \frac{1}{x_1 x_2^2 x_3} \geq 0 \\
g_2(\mathbf{x}) &= \frac{1}{397.5} - \frac{1}{x_1 x_2^2 x_3^2} \geq 0 \\
g_3(\mathbf{x}) &= \frac{1}{1.93} - \frac{x_4^3}{x_2 x_3 x_6^4} \geq 0 \\
g_4(\mathbf{x}) &= \frac{1}{1.93} - \frac{x_5^3}{x_2 x_3 x_7^4} \geq 0 \\
g_5(\mathbf{x}) &= 40 - x_2 x_3 \geq 0 \\
g_6(\mathbf{x}) &= 12 - \frac{x_1}{x_2} \geq 0 \\
g_7(\mathbf{x}) &= \frac{x_1}{x_2} - 5 \geq 0 \\
g_8(\mathbf{x}) &= x_4 - 1.5 x_6 - 1.9 \geq 0 \\
g_9(\mathbf{x}) &= x_5 - 1.1 x_7 - 1.9 \geq 0 \\
g_{10}(\mathbf{x}) &= 1300 - f_2 \geq 0 \\
g_{11}(\mathbf{x}) &= 1100 - \frac{\sqrt{\left(\frac{745 x_5}{x_2 x_3}\right)^2 + 1.575 \times 10^8}}{0.1 x_7^3} \geq 0
\end{aligned}
$$

with $x_1 \in [2.6, 3.6]$, $x_2 \in [0.7, 0.8]$, $x_3 \in [17, 28]$, $x_4, x_5 \in [7.3, 8.3]$, $x_6 \in [2.9, 3.9]$ and $x_7 \in [5, 5.5]$.

<ParetoFront problem="RE35" objectives={[3]} />

## RE36: Gear Train Design

Minimizes the error of the gear ratio, the size of the largest gear and the constraint violation. The variables are the numbers of teeth of the four gears (integers).

$$
\begin{aligned}
f_1(\mathbf{x}) &= \left| 6.931 - \frac{x_3 x_4}{x_1 x_2} \right| \\
f_2(\mathbf{x}) &= \max\{x_1, x_2, x_3, x_4\} \\
f_3(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= 0.5 - \frac{f_1}{6.931} \geq 0
\end{aligned}
$$

with $x_i \in [12, 60]$.

<ParetoFront problem="RE36" objectives={[3]} />

## RE37: Rocket Injector Design

Minimizes the maximum temperature of the injector face, the distance from the inlet and the maximum temperature of the post tip. The variables are the hydrogen flow angle $x_1$, the hydrogen area $x_2$, the oxygen area $x_3$ and the oxidizer post tip thickness $x_4$, all normalized.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 0.692 + 0.477 x_1 - 0.687 x_2 - 0.080 x_3 - 0.0650 x_4 - 0.167 x_1^2 - 0.0129 x_1 x_2 + 0.0796 x_2^2 \\
&\quad - 0.0634 x_1 x_3 - 0.0257 x_2 x_3 + 0.0877 x_3^2 - 0.0521 x_1 x_4 + 0.00156 x_2 x_4 + 0.00198 x_3 x_4 \\
&\quad + 0.0184 x_4^2 \\
f_2(\mathbf{x}) &= 0.153 - 0.322 x_1 + 0.396 x_2 + 0.424 x_3 + 0.0226 x_4 + 0.175 x_1^2 + 0.0185 x_1 x_2 - 0.0701 x_2^2 \\
&\quad - 0.251 x_1 x_3 + 0.179 x_2 x_3 + 0.0150 x_3^2 + 0.0134 x_1 x_4 + 0.0296 x_2 x_4 + 0.0752 x_3 x_4 \\
&\quad + 0.0192 x_4^2 \\
f_3(\mathbf{x}) &= 0.370 - 0.205 x_1 + 0.0307 x_2 + 0.108 x_3 + 1.019 x_4 - 0.135 x_1^2 + 0.0141 x_1 x_2 + 0.0998 x_2^2 \\
&\quad + 0.208 x_1 x_3 - 0.0301 x_2 x_3 - 0.226 x_3^2 + 0.353 x_1 x_4 - 0.0497 x_3 x_4 - 0.423 x_4^2 \\
&\quad + 0.202 x_1^2 x_2 - 0.281 x_1^2 x_3 - 0.342 x_1 x_2^2 - 0.245 x_2^2 x_3 + 0.281 x_2 x_3^2 - 0.184 x_1 x_4^2 \\
&\quad - 0.281 x_1 x_2 x_3
\end{aligned}
$$

with $x_i \in [0, 1]$.

<ParetoFront problem="RE37" objectives={[3]} />

## RE41: Car Side Impact Design

Minimizes the weight of the car, the pubic force, the average velocity of the V-pillar and the constraint violation. The variables are the thicknesses of seven parts of the car.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 1.98 + 4.9 x_1 + 6.67 x_2 + 6.98 x_3 + 4.01 x_4 + 1.78 x_5 + 0.00001 x_6 + 2.73 x_7 \\
f_2(\mathbf{x}) &= 4.72 - 0.5 x_4 - 0.19 x_2 x_3 \\
f_3(\mathbf{x}) &= 0.5 \left(V_{MBP} + V_{FD}\right) \\
f_4(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= 1 - \left(1.16 - 0.3717 x_2 x_4 - 0.0092928 x_3\right) \geq 0 \\
g_2(\mathbf{x}) &= 0.32 - \left(0.261 - 0.0159 x_1 x_2 - 0.06486 x_1 - 0.019 x_2 x_7 + 0.0144 x_3 x_5 + 0.0154464 x_6\right) \geq 0 \\
g_3(\mathbf{x}) &= 0.32 - (0.214 + 0.00817 x_5 - 0.045195 x_1 - 0.0135168 x_1 + 0.03099 x_2 x_6 - 0.018 x_2 x_7 \\
&\quad + 0.007176 x_3 + 0.023232 x_3 - 0.00364 x_5 x_6 - 0.018 x_2^2) \geq 0 \\
g_4(\mathbf{x}) &= 0.32 - \left(0.74 - 0.61 x_2 - 0.031296 x_3 - 0.031872 x_7 + 0.227 x_2^2\right) \geq 0 \\
g_5(\mathbf{x}) &= 32 - \left(28.98 + 3.818 x_3 - 4.2 x_1 x_2 + 1.27296 x_6 - 2.68065 x_7\right) \geq 0 \\
g_6(\mathbf{x}) &= 32 - \left(33.86 + 2.95 x_3 - 5.057 x_1 x_2 - 3.795 x_2 - 3.4431 x_7 + 1.45728\right) \geq 0 \\
g_7(\mathbf{x}) &= 32 - \left(46.36 - 9.9 x_2 - 4.4505 x_1\right) \geq 0 \\
g_8(\mathbf{x}) &= 4 - f_2 \geq 0 \\
g_9(\mathbf{x}) &= 9.9 - V_{MBP} \geq 0 \\
g_{10}(\mathbf{x}) &= 15.7 - V_{FD} \geq 0 \\
V_{MBP} &= 10.58 - 0.674 x_1 x_2 - 0.67275 x_2 \\
V_{FD} &= 16.45 - 0.489 x_3 x_7 - 0.843 x_5 x_6
\end{aligned}
$$

with $x_1, x_3, x_4 \in [0.5, 1.5]$, $x_2 \in [0.45, 1.35]$, $x_5 \in [0.875, 2.625]$ and $x_6, x_7 \in [0.4, 1.2]$.

<ParetoFront problem="RE41" objectives={[4]} />

## RE42: Conceptual Marine Design

Minimizes the transportation cost, the light ship weight, the negated annual cargo and the constraint violation of a bulk carrier. The variables are the length $L$, beam $B$, depth $D$, draft $T$, speed $V_k$ and block coefficient $C_B$ of the ship.

$$
\begin{aligned}
f_1(\mathbf{x}) &= \frac{C_{annual}}{A_{cargo}} \\
f_2(\mathbf{x}) &= W_{ls} \\
f_3(\mathbf{x}) &= -A_{cargo} \\
f_4(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= \frac{L}{B} - 6 \geq 0 \\
g_2(\mathbf{x}) &= 15 - \frac{L}{D} \geq 0 \\
g_3(\mathbf{x}) &= 19 - \frac{L}{T} \geq 0 \\
g_4(\mathbf{x}) &= 0.45 W_{dwt}^{0.31} - T \geq 0 \\
g_5(\mathbf{x}) &= 0.7 D + 0.7 - T \geq 0 \\
g_6(\mathbf{x}) &= 500000 - W_{dwt} \geq 0 \\
g_7(\mathbf{x}) &= W_{dwt} - 3000 \geq 0 \\
g_8(\mathbf{x}) &= 0.32 - F_n \geq 0 \\
g_9(\mathbf{x}) &= 0.53 T + \frac{\left(0.085 C_B - 0.002\right) B^2}{T C_B} - \left(1 + 0.52 D\right) - 0.07 B \geq 0
\end{aligned}
$$

where

$$
\begin{aligned}
W_{disp} &= 1.025 L B T C_B \\
F_n &= \frac{0.5144 V_k}{\sqrt{9.8065 L}} \\
a &= 4977.06 C_B^2 - 8105.61 C_B + 4456.51 \\
b &= -10847.2 C_B^2 + 12817 C_B - 6960.32 \\
P &= \frac{W_{disp}^{2/3} V_k^3}{a + b F_n} \\
W_s &= 0.034 L^{1.7} B^{0.7} D^{0.4} C_B^{0.5} \\
W_o &= L^{0.8} B^{0.6} D^{0.3} C_B^{0.1} \\
W_{ls} &= W_s + W_o + 0.17 P^{0.9} \\
W_{dwt} &= W_{disp} - W_{ls} \\
D_{sea} &= \frac{5000}{24} V_k \\
D_{cons} &= \frac{0.19 \cdot 24 P}{1000} + 0.2 \\
W_{cargo} &= W_{dwt} - D_{cons} \left(D_{sea} + 5\right) - 2 W_{dwt}^{0.5} \\
R_{trips} &= \frac{350}{D_{sea} + 2 \left(\frac{W_{cargo}}{8000} + 0.5\right)} \\
C_{ship} &= 1.3 \left(2000 W_s^{0.85} + 3500 W_o + 2400 P^{0.8}\right) \\
C_{annual} &= 0.2 C_{ship} + 40000 W_{dwt}^{0.3} + \left(105 D_{cons} D_{sea} + 6.3 W_{dwt}^{0.8}\right) R_{trips} \\
A_{cargo} &= W_{cargo} R_{trips}
\end{aligned}
$$

with $L \in [150, 274.32]$, $B \in [20, 32.31]$, $D \in [13, 25]$, $T \in [10, 11.71]$, $V_k \in [14, 18]$ and $C_B \in [0.63, 0.75]$.

<ParetoFront problem="RE42" objectives={[4]} />

## RE61: Water Resource Planning

Minimizes the costs of the drainage network, storage facility, treatment facility, expected flood damage and expected economic loss due to flood, and the constraint violation. The variables are the local detention storage capacity $x_1$, the maximum treatment rate $x_2$ and the maximum allowable overflow rate $x_3$.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 106780.37 \left(x_2 + x_3\right) + 61704.67 \\
f_2(\mathbf{x}) &= 3000 x_1 \\
f_3(\mathbf{x}) &= \frac{305700 \cdot 2289 x_2}{\left(0.06 \cdot 2289\right)^{0.65}} \\
f_4(\mathbf{x}) &= 250 \cdot 2289 \exp\left(-39.75 x_2 + 9.9 x_3 + 2.74\right) \\
f_5(\mathbf{x}) &= 25 \left(\frac{1.39}{x_1 x_2} + 4940 x_3 - 80\right) \\
f_6(\mathbf{x}) &= \operatorname{viol}(\mathbf{x}) \\
g_1(\mathbf{x}) &= 1 - \left(\frac{0.00139}{x_1 x_2} + 4.94 x_3 - 0.08\right) \geq 0 \\
g_2(\mathbf{x}) &= 1 - \left(\frac{0.000306}{x_1 x_2} + 1.082 x_3 - 0.0986\right) \geq 0 \\
g_3(\mathbf{x}) &= 50000 - \left(\frac{12.307}{x_1 x_2} + 49408.24 x_3 + 4051.02\right) \geq 0 \\
g_4(\mathbf{x}) &= 16000 - \left(\frac{2.098}{x_1 x_2} + 8046.33 x_3 - 696.71\right) \geq 0 \\
g_5(\mathbf{x}) &= 10000 - \left(\frac{2.138}{x_1 x_2} + 7883.39 x_3 - 705.04\right) \geq 0 \\
g_6(\mathbf{x}) &= 2000 - \left(0.417 x_1 x_2 + 1721.26 x_3 - 136.54\right) \geq 0 \\
g_7(\mathbf{x}) &= 550 - \left(\frac{0.164}{x_1 x_2} + 631.13 x_3 - 54.48\right) \geq 0
\end{aligned}
$$

with $x_1 \in [0.01, 0.45]$ and $x_2, x_3 \in [0.01, 0.1]$.

<ParetoFront problem="RE61" objectives={[6]} />

## RE91: Car Cab Design

Minimizes the weight of the car and eight impact measurements normalized by their limits. The first seven variables have the domain of [RE41](#re41-car-side-impact-design); $x_8$ to $x_{11}$ are random.

$$
\begin{aligned}
f_1(\mathbf{x}) &= 1.98 + 4.9 x_1 + 6.67 x_2 + 6.98 x_3 + 4.01 x_4 + 1.75 x_5 + 0.00001 x_6 + 2.73 x_7 \\
f_2(\mathbf{x}) &= \max\{1.16 - 0.3717 x_2 x_4 - 0.00931 x_2 x_{10} - 0.484 x_3 x_9 + 0.01343 x_6 x_{10},\, 0\} \\
f_3(\mathbf{x}) &= \max\{(0.261 - 0.0159 x_1 x_2 - 0.188 x_1 x_8 - 0.019 x_2 x_7 + 0.0144 x_3 x_5 + 0.87570001 x_5 x_{10} \\
&\quad + 0.08045 x_6 x_9 + 0.00139 x_8 x_{11} + 0.00001575 x_{10} x_{11}) / 0.32,\, 0\} \\
f_4(\mathbf{x}) &= \max\{(0.214 + 0.00817 x_5 - 0.131 x_1 x_8 - 0.0704 x_1 x_9 + 0.03099 x_2 x_6 - 0.018 x_2 x_7 \\
&\quad + 0.0208 x_3 x_8 + 0.121 x_3 x_9 - 0.00364 x_5 x_6 + 0.0007715 x_5 x_{10} - 0.0005354 x_6 x_{10} \\
&\quad + 0.00121 x_8 x_{11} + 0.00184 x_9 x_{10} - 0.018 x_2^2) / 0.32,\, 0\} \\
f_5(\mathbf{x}) &= \max\{(0.74 - 0.61 x_2 - 0.163 x_3 x_8 + 0.001232 x_3 x_{10} - 0.166 x_7 x_9 + 0.227 x_2^2) / 0.32,\, 0\} \\
f_6(\mathbf{x}) &= \max\{\left(r_1 + r_2 + r_3\right) / 96,\, 0\} \\
f_7(\mathbf{x}) &= \max\{(4.72 - 0.5 x_4 - 0.19 x_2 x_3 - 0.0122 x_4 x_{10} + 0.009325 x_6 x_{10} + 0.000191 x_{11}^2) / 4,\, 0\} \\
f_8(\mathbf{x}) &= \max\{(10.58 - 0.674 x_1 x_2 - 1.95 x_2 x_8 + 0.02054 x_3 x_{10} - 0.0198 x_4 x_{10} + 0.028 x_6 x_{10}) / 9.9,\, 0\} \\
f_9(\mathbf{x}) &= \max\{(16.45 - 0.489 x_3 x_7 - 0.843 x_5 x_6 + 0.0432 x_9 x_{10} - 0.0556 x_9 x_{11} - 0.000786 x_{11}^2) / 15.7,\, 0\} \\
r_1 &= 28.98 + 3.818 x_3 - 4.2 x_1 x_2 + 0.0207 x_5 x_{10} + 6.63 x_6 x_9 - 7.77 x_7 x_8 + 0.32 x_9 x_{10} \\
r_2 &= 33.86 + 2.95 x_3 + 0.1792 x_{10} - 5.057 x_1 x_2 - 11 x_2 x_8 - 0.0215 x_5 x_{10} - 9.98 x_7 x_8 + 22 x_8 x_9 \\
r_3 &= 46.36 - 9.9 x_2 - 12.9 x_1 x_8 + 0.1107 x_3 x_{10}
\end{aligned}
$$

with $x_8 \sim \mathcal{N}(0.345, 0.006^2)$, $x_9 \sim \mathcal{N}(0.192, 0.006^2)$ and $x_{10}, x_{11} \sim \mathcal{N}(0, 10^2)$.

:::note
The random variables are sampled at every evaluation, so the same solution has different objective values. Use `RE91(noisy=False)` to replace them by their means.
:::

<ParetoFront problem="RE91" objectives={[9]} />

## References

* R. Tanabe and H. Ishibuchi, "An easy-to-use real-world multi-objective optimization problem suite," *Applied Soft Computing*, vol. 89, art. 106078, 2020. [doi:10.1016/j.asoc.2020.106078](https://doi.org/10.1016/j.asoc.2020.106078)
