# TASK 13: Thomas algorithm - forward elimination only
import numpy as np

# diagonals stored separately (a[0] and c[-1] are not used)
a = np.array([0, -1, -1, -1], dtype=float)      # lower diagonal
b = np.array([2,  2,  2,  2], dtype=float)      # main diagonal
c = np.array([-1, -1, -1, 0], dtype=float)      # upper diagonal
d = np.array([100, 0, 0, 20], dtype=float)      # right-hand side
n = len(b)

if not (len(a) == len(c) == len(d) == n):
    raise ValueError("all vectors must have the same length")

for i in range(1, n):
    if b[i - 1] == 0:
        raise ZeroDivisionError("zero pivot")
    w = a[i] / b[i - 1]
    b[i] = b[i] - w * c[i - 1]                  # modified main diagonal
    d[i] = d[i] - w * d[i - 1]                  # modified right-hand side

print("Modified main diagonal b =", b)
print("Modified right-hand side d =", d)
print("Upper diagonal c (unchanged) =", c[:-1])
# These vectors are used for back substitution: T4 = d4/b4, Ti = (di - ci*T(i+1))/bi
