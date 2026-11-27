# TASK 2: Matrix norms (inf, 1, 2, Frobenius) without using np.linalg.norm
import numpy as np
import math

def matrix_norms(A):
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")
    n = A.shape[0]

    # (a) row-sum norm: maximum absolute row sum
    norm_inf = 0.0
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += abs(A[i, j])
        norm_inf = max(norm_inf, s)

    # (b) column-sum norm: maximum absolute column sum
    norm_1 = 0.0
    for j in range(n):
        s = 0.0
        for i in range(n):
            s += abs(A[i, j])
        norm_1 = max(norm_1, s)

    # (c) spectral norm: sqrt of the largest eigenvalue of A^T A
    eigvals = np.linalg.eigvalsh(A.T @ A)       # A^T A is symmetric -> real eigenvalues
    norm_2 = math.sqrt(max(eigvals))

    # (d) Frobenius norm: sqrt of the sum of squares
    s = 0.0
    for i in range(n):
        for j in range(n):
            s += A[i, j] ** 2
    norm_F = math.sqrt(s)

    return norm_inf, norm_1, norm_2, norm_F

A = np.array([[1, -2, 3],
              [4,  0, -1],
              [2,  5, 1]])

ni, n1, n2, nf = matrix_norms(A)
print(f"||A||_inf = {ni:.6f}")
print(f"||A||_1   = {n1:.6f}")
print(f"||A||_2   = {n2:.6f}")
print(f"||A||_F   = {nf:.6f}")

# verification only (built-in norm)
print("\nVerification with np.linalg.norm:")
print(np.linalg.norm(A, np.inf), np.linalg.norm(A, 1), np.linalg.norm(A, 2), np.linalg.norm(A, "fro"))
