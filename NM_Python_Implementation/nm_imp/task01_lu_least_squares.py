# TASK 1: General linear least squares  y = a + b x + c/x  (normal equations + LU)
import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2.2, 2.8, 3.6, 4.5, 5.5])

# input checks
if len(x) != len(y):
    raise ValueError("x and y must have the same length")
if np.any(x == 0):
    raise ValueError("x contains 0, so 1/x is undefined")

m = len(x)
n = 3                                   # number of parameters a, b, c

# (a) design matrix: row i = [1, x_i, 1/x_i]
A = np.zeros((m, n))
for i in range(m):
    A[i, 0] = 1.0
    A[i, 1] = x[i]
    A[i, 2] = 1.0 / x[i]
print("Design matrix A =\n", A)

# (b) normal equations  (A^T A) p = A^T y
N = A.T @ A
r = A.T @ y
print("\nA^T A =\n", N)
print("A^T y =", r)

# LU factorisation (Doolittle: L has unit diagonal)  N = L U
L = np.eye(n)
U = np.zeros((n, n))
for i in range(n):
    for j in range(i, n):                       # row i of U
        s = 0.0
        for k in range(i):
            s += L[i, k] * U[k, j]
        U[i, j] = N[i, j] - s
    for j in range(i + 1, n):                   # column i of L
        s = 0.0
        for k in range(i):
            s += L[j, k] * U[k, i]
        L[j, i] = (N[j, i] - s) / U[i, i]
print("\nL =\n", L)
print("U =\n", U)
print("check ||N - LU|| =", np.linalg.norm(N - L @ U))

# forward substitution  L z = r
z = np.zeros(n)
for i in range(n):
    s = 0.0
    for j in range(i):
        s += L[i, j] * z[j]
    z[i] = (r[i] - s) / L[i, i]

# backward substitution  U p = z
p = np.zeros(n)
for i in range(n - 1, -1, -1):
    s = 0.0
    for j in range(i + 1, n):
        s += U[i, j] * p[j]
    p[i] = (z[i] - s) / U[i, i]

# (c) results
a, b, c = p
print(f"\na = {a:.6f}\nb = {b:.6f}\nc = {c:.6f}")
y_fit = A @ p
res = y - y_fit
print("\nx    y     fitted    residual")
for i in range(m):
    print(f"{x[i]:.0f}  {y[i]:.2f}  {y_fit[i]:.6f}  {res[i]:+.6f}")
print(f"\nResidual norm ||y - Ap||_2 = {np.sqrt(np.sum(res**2)):.6f}")

# Comment: the residual norm is small, so the model fits well. Forming A^T A squares
# the condition number, which is why QR (Tasks 14, 16) is preferred in practice.
