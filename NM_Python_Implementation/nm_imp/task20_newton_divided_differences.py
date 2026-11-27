import numpy as np

def divided_difference_table(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    n = len(x)

    if len(y) != n:
        raise ValueError("x and y must have the same length.")

    # Check for repeated x-coordinates without fancy tricks
    for i in range(n):
        for j in range(i + 1, n):
            if x[i] == x[j]:
                raise ValueError(f"Repeated x-coordinate found: x[{i}] = x[{j}] = {x[i]}")

    # Fill 2D DP table
    D = np.zeros((n, n))
    for i in range(n):
        D[i, 0] = y[i]

    for j in range(1, n):               # order of divided difference (columns)
        for i in range(n - j):          # starting node index (rows)
            D[i, j] = (D[i + 1, j - 1] - D[i, j - 1]) / (x[i + j] - x[i])

    return D

def newton_nested_eval(x, c, xq):
    n = len(c)
    p = c[n - 1]                        # start at the deepest nested coefficient
    for k in range(n - 2, -1, -1):      # work outward from k = n-2 down to 0
        p = c[k] + (xq - x[k]) * p
    return p

# Test data from Task 20
x = np.array([0, 1, 2, 3, 4], dtype=float)
y = np.array([1, 2.2, 4.8, 8.9, 15.1], dtype=float)

D = divided_difference_table(x, y)
coeffs = D[0, :]                        # top row = [c0, c1, c2, c3, c4]

print("Divided-Difference Table:\n", D)
print("\nNewton Coefficients c =", coeffs)

# Evaluate at query points x = 1.5 and x = 2.5
for xq in [1.5, 2.5]:
    val = newton_nested_eval(x, coeffs, xq)
    print(f"P({xq}) = {val:.8f}")

# Check nodal interpolation error at all original nodes
max_err = 0.0
for i in range(len(x)):
    err = abs(newton_nested_eval(x, coeffs, x[i]) - y[i])
    if err > max_err:
        max_err = err
print(f"Maximum nodal error = {max_err:.3e}")