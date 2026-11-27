# TASK 4: Row reordering to get a diagonally dominant matrix
import numpy as np
import itertools

def is_dominant(A):
    n = len(A)
    for i in range(n):
        off = 0.0
        for j in range(n):
            if j != i:
                off += abs(A[i, j])
        if abs(A[i, i]) <= off:
            return False
    return True

def reorder_rows(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    if A.shape != (n, n):
        raise ValueError("A must be n x n and b must have length n")

    best_perm, best_count = None, -1
    for perm in itertools.permutations(range(n)):      # try every row ordering
        count = 0
        for j in range(n):                             # row perm[j] placed at position j
            row = A[perm[j]]
            off = np.sum(np.abs(row)) - abs(row[j])
            if abs(row[j]) > off:
                count += 1
        if count > best_count:
            best_perm, best_count = list(perm), count
    A_new = A[best_perm]
    b_new = b[best_perm]
    return A_new, b_new, best_perm, is_dominant(A_new)

A = np.array([[1, 5, 1],
              [6, 1, 1],
              [1, 1, 7]])
b = np.array([7, 8, 9])

A_new, b_new, perm, ok = reorder_rows(A, b)
print("Row permutation (1-based):", [p + 1 for p in perm])
print("Reordered A =\n", A_new)
print("Reordered b =", b_new)
print("Strict diagonal dominance achieved:", ok)

# a matrix that can NOT be fixed by row swaps
A2 = np.array([[1, 2], [3, 4]])
_, _, perm2, ok2 = reorder_rows(A2, [1, 1])
print("\n[[1,2],[3,4]] -> dominance achieved:", ok2, "(row pivoting cannot fix every matrix)")
