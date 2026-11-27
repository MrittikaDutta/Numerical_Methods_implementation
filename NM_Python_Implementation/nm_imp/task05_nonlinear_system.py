# TASK 5: Simultaneous nonlinear equations
#   y = -x^2 + x + 0.75      ->  f1 = y + x^2 - x - 0.75 = 0
#   y + 5xy = x^2            ->  f2 = y + 5xy - x^2      = 0
import numpy as np
import math
import matplotlib.pyplot as plt

def f1(x, y): return y + x**2 - x - 0.75
def f2(x, y): return y + 5*x*y - x**2

# ---------- (a) fixed-point iteration
# From eq.1: x = sqrt(x + 0.75 - y).  From eq.2: y = x^2/(1+5x)
x, y = 1.2, 1.2
print("FIXED POINT")
for k in range(1, 101):
    x_new = math.sqrt(x + 0.75 - y)
    y_new = x**2 / (1 + 5*x)
    err = max(abs(x_new - x), abs(y_new - y))
    x, y = x_new, y_new
    if k <= 5:
        print(f"iter {k}: x = {x:.6f}, y = {y:.6f}")
    if err < 1e-10:
        break
print(f"converged after {k} iterations: x = {x:.8f}, y = {y:.8f}")
print(f"residuals: f1 = {f1(x, y):.2e}, f2 = {f2(x, y):.2e}")

# ---------- (b) Newton-Raphson with Jacobian
# J = [[2x-1, 1], [5y-2x, 1+5x]],  solve J*d = -F  (2x2 system by Cramer's rule)
x, y = 1.2, 1.2
print("\nNEWTON-RAPHSON")
for k in range(1, 51):
    F1, F2 = f1(x, y), f2(x, y)
    J11, J12 = 2*x - 1, 1.0
    J21, J22 = 5*y - 2*x, 1 + 5*x
    det = J11*J22 - J12*J21
    if det == 0:
        raise ZeroDivisionError("Jacobian is singular")
    dx = (-F1*J22 + F2*J12) / det
    dy = (-J11*F2 + J21*F1) / det
    x, y = x + dx, y + dy
    print(f"iter {k}: x = {x:.10f}, y = {y:.10f}, |F1| = {abs(f1(x, y)):.2e}, |F2| = {abs(f2(x, y)):.2e}")
    if max(abs(dx), abs(dy)) < 1e-12:
        break
print(f"converged after {k} iterations: x = {x:.8f}, y = {y:.8f}")

# ---------- (c)/(d) other starting points (Newton)
print("\nNewton from other starting points:")
for (x0, y0) in [(-0.5, 0.0), (-0.2, 0.5), (3.0, 3.0)]:
    x, y = x0, y0
    for k in range(50):
        F1, F2 = f1(x, y), f2(x, y)
        J11, J12, J21, J22 = 2*x - 1, 1.0, 5*y - 2*x, 1 + 5*x
        det = J11*J22 - J12*J21
        dx = (-F1*J22 + F2*J12) / det
        dy = (-J11*F2 + J21*F1) / det
        x, y = x + dx, y + dy
        if max(abs(dx), abs(dy)) < 1e-12:
            break
    print(f"start ({x0}, {y0}) -> root ({x:.6f}, {y:.6f}) in {k+1} iterations")

# plot
xs = np.linspace(-1, 2, 600)
plt.plot(xs, -xs**2 + xs + 0.75, label="y = -x^2 + x + 0.75")
y2 = xs**2 / (1 + 5*xs)
y2[np.abs(1 + 5*xs) < 0.04] = np.nan
plt.plot(xs, y2, label="y + 5xy = x^2")
plt.ylim(-2, 2); plt.legend(); plt.grid(True); plt.xlabel("x"); plt.ylabel("y")
plt.show()

# Comment: Newton converges quadratically (about 6 iterations); fixed point is linear (about 19).
# The cubic 5x^3 - 3x^2 - 4.75x - 0.75 = 0 has three roots, so there are three intersections.
# This fixed-point rearrangement can only reach the root with x > 0; the rearrangement
# x = sqrt(y + 5xy) fails immediately (negative square root). Newton depends on the initial guess.
