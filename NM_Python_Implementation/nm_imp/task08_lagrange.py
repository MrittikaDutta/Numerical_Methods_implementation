# TASK 8: Lagrange interpolation at a query point
def lagrange(xd, yd, xq):
    n = len(xd)
    if len(yd) != n:
        raise ValueError("xd and yd must have the same length")
    if len(set(xd)) != n:
        raise ValueError("x data points must be distinct")
    P = 0.0
    for i in range(n):
        Li = 1.0
        for j in range(n):                     # basis function L_i(xq)
            if j != i:
                Li *= (xq - xd[j]) / (xd[i] - xd[j])
        print(f"L_{i}({xq}) = {Li:.6f}")
        P += yd[i] * Li
    return P

xd = [0, 1, 2]
yd = [1, 3, 2]
xq = 1.5
print(f"P({xq}) = {lagrange(xd, yd, xq):.6f}")
