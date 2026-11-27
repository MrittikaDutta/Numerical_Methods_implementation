import numpy as np

x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2.2, 2.8, 3.6, 4.5, 5.5])
a=np.eye(7,dtype=float)
m = len(x)
n = 3 
for i in range(m):
    a[i,0]=1.0
    A[i, 1] = x[i]
    A[i, 2] = 1.0 / x[i]

print(A)