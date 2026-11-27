# TASK 9: Newton polynomial by nested multiplication
# P(x) = c0 + (x-x0)*(c1 + (x-x1)*c2)
nodes = [1, 2, 4]
c = [2, 3, 2]
x = 3

n = len(c)
p = c[n - 1]                              # start from the innermost bracket
for k in range(n - 2, -1, -1):
    p = c[k] + (x - nodes[k]) * p
print("Nested multiplication P(3) =", p)

direct = c[0] + c[1] * (x - nodes[0]) + c[2] * (x - nodes[0]) * (x - nodes[1])
print("Direct evaluation      P(3) =", direct)
print("Difference =", abs(p - direct))
