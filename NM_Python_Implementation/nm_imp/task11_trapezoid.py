# TASK 11: Composite trapezoidal rule, integral of x^2 + 1 from 0 to 2, n = 4
import numpy as np

def f(x):
    return x**2 + 1

a, b, n = 0.0, 2.0, 4
h = (b - a) / n
x = np.linspace(a, b, n + 1)               # equally spaced points
print("points:", x)

interior = 0.0
for i in range(1, n):                      # loop over interior points
    interior += f(x[i])
I = h * (0.5 * f(x[0]) + interior + 0.5 * f(x[n]))     # half weights at the ends

exact = b**3 / 3 + b - (a**3 / 3 + a)
print(f"Trapezoid = {I:.6f}")
print(f"Exact     = {exact:.6f}")
print(f"Absolute error = {abs(I - exact):.6f}")
