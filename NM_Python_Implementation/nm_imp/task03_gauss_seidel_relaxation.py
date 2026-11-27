# TASK 3: Gauss-Seidel with relaxation parameter lambda
import numpy as np

def gauss_seidel(A, b, lam, es=5.0, max_iter=100):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    if A.shape != (n, n):
        raise ValueError("A must be n x n and b must have length n")
    if not (0 < lam < 2):
        raise ValueError("lambda must be between 0 and 2")
    for i in range(n):
        if A[i, i] == 0:
            raise ValueError("zero on the diagonal - rearrange the equations")

    x = np.zeros(n)                       # initial guess
    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            s = b[i]
            for j in range(n):
                if j != i:
                    s -= A[i, j] * x[j]   # newest values are used (Gauss-Seidel)
            x_gs = s / A[i, i]
            x[i] = lam * x_gs + (1 - lam) * x_old[i]     # relaxation

        # approximate relative error (%) of every component
        converged = True
        for i in range(n):
            if x[i] == 0:
                ea = 0.0 if x_old[i] == 0 else 100.0
            else:
                ea = abs((x[i] - x_old[i]) / x[i]) * 100
            if ea >= es:
                converged = False
        if converged:
            return x, it, True
    return x, max_iter, False

# original system
A = np.array([[ 2, -6, -1],
              [-3, -1,  7],
              [-8,  1, -2]], dtype=float)
b = np.array([-38, -34, -20], dtype=float)

# rearranged so the diagonal dominates: equation 3, equation 1, equation 2
A_r = np.array([A[2], A[0], A[1]])
b_r = np.array([b[2], b[0], b[1]])
print("Rearranged A =\n", A_r, "\nb =", b_r)

print("\nlambda  iterations  converged      x1         x2         x3")
for lam in [1.0, 0.8, 0.9, 1.1, 1.2]:
    x, it, ok = gauss_seidel(A_r, b_r, lam, es=5.0)
    print(f"{lam:5.2f}  {it:8d}    {str(ok):9s} {x[0]:10.4f} {x[1]:10.4f} {x[2]:10.4f}")

# tighter tolerance to see the exact solution (4, 8, -2)
x, it, ok = gauss_seidel(A_r, b_r, 1.0, es=1e-4)
print("\nlambda = 1, es = 1e-4 %:", x, "in", it, "iterations")

# without rearranging
x, it, ok = gauss_seidel(A, b, 1.0, es=5.0, max_iter=15)
print("\nOriginal ordering after 15 iterations:", x, "converged:", ok)

# Comment: after rearranging, the matrix is strictly diagonally dominant (8>3, 6>3, 7>4) so the
# iteration converges to (4, 8, -2). Here lambda = 1 is fastest. Without rearranging, it diverges.
