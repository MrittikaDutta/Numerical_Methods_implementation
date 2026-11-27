# TASK 17: Composite Simpson's 1/3 rule for the integral of sin(x) from 0 to pi, n = 4
import numpy as np

f = lambda x: np.sin(x)
a, b, n = 0, np.pi, 4
if n % 2 != 0:
    raise ValueError("n must be even for Simpson's 1/3 rule")
h = (b - a) / n
x = np.linspace(a, b, n + 1)
print(x)
S = f(x[0]) + f(x[-1])
for i in range(1, n):
    if i % 2 == 1:                       # odd node (MATLAB: mod(i,2)==0 with 1-based index)
        S = S + 4 * f(x[i])              # MATLAB: S = S + 4*f(x(i));   weight 4
    else:
        S = S + 2 * f(x[i])              # MATLAB: S = S + 2*f(x(i));   weight 2
I = (h / 3) * S
print(f"Integral = {I:.6f}")
print(f"Absolute error = {abs(2 - I):.6f}")

# Why n must be even: Simpson fits a parabola through 3 points (2 subintervals) at a time,
# so the subintervals must be grouped in pairs.
