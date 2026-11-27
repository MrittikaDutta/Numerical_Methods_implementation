# TASK 14: Least squares by QR decomposition (modified Gram-Schmidt, no built-in qr)
import numpy as np

A = np.array([[1, 1],
              [1, 2],
              [1, 3]], dtype=float)
b = np.array([2, 2, 4], dtype=float)
m, n = A.shape
if m < n:
    raise ValueError("need m >= n")

# ---- QR by modified Gram-Schmidt
Q = np.zeros((m, n))
R = np.zeros((n, n))
V = A.copy()
for j in range(n):
    R[j, j] = np.sqrt(np.sum(V[:, j] ** 2))
    if R[j, j] == 0:
        raise ValueError("columns are linearly dependent")
    Q[:, j] = V[:, j] / R[j, j]
    for k in range(j + 1, n):
        R[j, k] = np.sum(Q[:, j] * V[:, k])
        V[:, k] = V[:, k] - R[j, k] * Q[:, j]
print("Q =\n", Q)
print("R =\n", R)
print("check ||QR - A|| =", np.linalg.norm(Q @ R - A))

# ---- c = Q^T b
c = Q.T @ b
print("\nc = Q^T b =", c)

# ---- back substitution  R x = c
x = np.zeros(n)
for i in range(n - 1, -1, -1):
    s = 0.0
    for j in range(i + 1, n):
        s += R[i, j] * x[j]
    x[i] = (c[i] - s) / R[i, i]
print("Least-squares solution x =", x)

res = A @ x - b
print("Residual vector =", res)
print(f"Residual norm ||Ax - b||_2 = {np.sqrt(np.sum(res**2)):.6f}")
