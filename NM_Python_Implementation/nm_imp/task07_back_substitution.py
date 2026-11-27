# TASK 7: Back substitution for an upper-triangular system Ux = b
import numpy as np

def back_substitution(U, b):
    U = np.array(U, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    if U.shape != (n, n):
        raise ValueError("U must be square and match the length of b")
    for i in range(n):
        for j in range(i):
            if U[i, j] != 0:
                raise ValueError("U is not upper triangular")
        if U[i, i] == 0:
            raise ZeroDivisionError("zero on the diagonal: system is singular")

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):            # start from the last equation
        s = 0.0
        for j in range(i + 1, n):
            s += U[i, j] * x[j]
        x[i] = (b[i] - s) / U[i, i]
    return x

U = np.array([[2, -1, 3],
              [0,  4, 2],
              [0,  0, 5]])
b = np.array([9, 10, 15])

x = back_substitution(U, b)
print("x =", x)
print("||Ux - b||_2 =", np.sqrt(np.sum((U @ x - b) ** 2)))
