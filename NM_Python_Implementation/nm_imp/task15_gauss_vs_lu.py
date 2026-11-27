# TASK 15: Gaussian elimination (complete the code) and LU check
import numpy as np

A = np.array([[ 2,  1, -1],
              [-3, -1,  2],
              [-2,  1,  2]], dtype=float)
b = np.array([8, -11, -3], dtype=float)
A0, b0 = A.copy(), b.copy()            # keep the originals for the LU part
n = len(b)

# ---------------- Gaussian elimination (completed statements)
for k in range(0, n - 1):
    for i in range(k + 1, n):
        m = A[i, k] / A[k, k]
        A[i, k:] = A[i, k:] - m * A[k, k:]      # MATLAB: A(i,k:n) = A(i,k:n) - m*A(k,k:n);
        b[i] = b[i] - m * b[k]                  # MATLAB: b(i) = b(i) - m*b(k);

print("Upper-triangular matrix:\n", A)
print("Modified right-hand side:", b)

x_ge = np.zeros(n)
for i in range(n - 1, -1, -1):                  # back substitution
    s = 0.0
    for j in range(i + 1, n):
        s += A[i, j] * x_ge[j]
    x_ge[i] = (b[i] - s) / A[i, i]
print("Solution (Gaussian elimination) =", x_ge)

# ---------------- LU factorisation with partial pivoting:  P A = L U
U = A0.copy()
L = np.zeros((n, n))
perm = np.arange(n)
for k in range(n - 1):
    p = k + np.argmax(np.abs(U[k:, k]))         # pivot row
    if p != k:
        U[[k, p], :] = U[[p, k], :]
        L[[k, p], :] = L[[p, k], :]
        perm[[k, p]] = perm[[p, k]]
    for i in range(k + 1, n):
        L[i, k] = U[i, k] / U[k, k]
        U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
L = L + np.eye(n)
print("\nPivot order:", perm)
print("L =\n", L)
print("U =\n", U)
print("check ||PA - LU|| =", np.linalg.norm(A0[perm] - L @ U))

pb = b0[perm]
z = np.zeros(n)                                 # forward substitution  L z = P b
for i in range(n):
    s = 0.0
    for j in range(i):
        s += L[i, j] * z[j]
    z[i] = (pb[i] - s) / L[i, i]
x_lu = np.zeros(n)                              # backward substitution  U x = z
for i in range(n - 1, -1, -1):
    s = 0.0
    for j in range(i + 1, n):
        s += U[i, j] * x_lu[j]
    x_lu[i] = (z[i] - s) / U[i, i]
print("Solution (LU) =", x_lu)

diff = np.max(np.abs(x_ge - x_lu))
print(f"\nmax |x_GE - x_LU| = {diff:.2e}  -> agree to numerical precision: {diff < 1e-12}")
