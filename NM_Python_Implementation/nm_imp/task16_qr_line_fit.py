# TASK 16: Straight-line fit using QR
import numpy as np

x = np.array([0, 1, 2], dtype=float)
y = np.array([1, 2, 2], dtype=float)
A = np.column_stack([np.ones(len(x)), x])
Q, R = np.linalg.qr(A)                  # reduced QR, like MATLAB qr(A,0)

c = Q.T @ y                             # MATLAB: c = Q'*y;
n = 2
coeff = np.zeros(n)                     # MATLAB: coeff = R\c;  (done here by back substitution)
for i in range(n - 1, -1, -1):
    s = 0.0
    for j in range(i + 1, n):
        s += R[i, j] * coeff[j]
    coeff[i] = (c[i] - s) / R[i, i]

print(f"Intercept = {coeff[0]:.4f}")
print(f"Slope     = {coeff[1]:.4f}")
y3 = coeff[0] + coeff[1] * 3
print(f"Fitted value at x=3: {y3:.4f}")
