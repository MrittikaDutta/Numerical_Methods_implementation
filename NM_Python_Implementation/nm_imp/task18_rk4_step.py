# TASK 18: One RK4 step for dy/dx = x + y, y(0) = 1, h = 0.1
import math

f = lambda x, y: x + y
x, y, h = 0.0, 1.0, 0.1

k1 = f(x, y)
k2 = f(x + h / 2, y + h * k1 / 2)
k3 = f(x + h / 2, y + h * k2 / 2)        # MATLAB: k3 = f(x + h/2, y + h*k2/2);
k4 = f(x + h, y + h * k3)                # MATLAB: k4 = f(x + h, y + h*k3);
ynew = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

exact = 2 * math.exp(x + h) - (x + h) - 1
print(f"k1 = {k1:.6f}, k2 = {k2:.6f}, k3 = {k3:.6f}, k4 = {k4:.6f}")
print(f"Updated solution = {ynew:.6f}")
print(f"Exact solution   = {exact:.6f}")
print(f"Absolute error   = {abs(ynew - exact):.3e}")
