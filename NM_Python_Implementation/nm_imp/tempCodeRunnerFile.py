p = np.zeros(n)
for i in range(n - 1, -1, -1):
    s = 0.0
    for j in range(i + 1, n):
        s += U[i, j] * p[j]
    p[i] = (z[i] - s) / U[i, i]