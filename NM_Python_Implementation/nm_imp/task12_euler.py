# TASK 12: Euler's method for dy/dx = -2y, y(0) = 1, x from 0 to 0.3, h = 0.1
import numpy as np
import matplotlib.pyplot as plt

def f(x, y):
    return -2 * y

h = 0.1
x0, y0, x_end = 0.0, 1.0, 0.3
n = int(round((x_end - x0) / h))
x = np.zeros(n + 1)
y = np.zeros(n + 1)
x[0], y[0] = x0, y0
for i in range(n):
    y[i + 1] = y[i] + h * f(x[i], y[i])
    x[i + 1] = x[i] + h

print("  x     Euler y     exact y     |error|")
for i in range(n + 1):
    ex = np.exp(-2 * x[i])
    print(f"{x[i]:.1f}  {y[i]:10.6f}  {ex:10.6f}  {abs(y[i] - ex):10.6f}")
print(f"\nAt x = 0.3: Euler = {y[-1]:.6f}, exact = {np.exp(-0.6):.6f}, absolute error = {abs(y[-1] - np.exp(-0.6)):.6f}")

xf = np.linspace(0, 0.3, 100)
plt.plot(xf, np.exp(-2 * xf), label="exact")
plt.plot(x, y, "o--", label="Euler, h = 0.1")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.grid(True)
plt.show()
