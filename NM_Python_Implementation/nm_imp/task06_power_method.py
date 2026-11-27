# TASK 6: Power method for the dominant eigenpair (manual vector norm)
import numpy as np
import matplotlib.pyplot as plt
import math

def vec_norm(v):
    s = 0.0
    for val in v:
        s += val ** 2
    return math.sqrt(s)

def power_method(A, tol=1e-8, max_iter=500, x0=None):
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    n = A.shape[0]
    x = np.ones(n) if x0 is None else np.array(x0, dtype=float)
    
    norm_x = vec_norm(x)
    if len(x) != n or norm_x == 0:
        raise ValueError("invalid starting vector")
    x = x / norm_x

    history = []                        # (iteration, eigenvalue estimate, relative change)
    lam_old = 0.0
    for k in range(1, max_iter + 1):
        w = A @ x
        lam = (x @ w) / (x @ x)         # Rayleigh quotient
        
        norm_w = vec_norm(w)
        if norm_w == 0:
            raise ValueError("zero vector encountered during iteration")
        x = w / norm_w                  # normalise every iteration
        
        rel = abs(lam - lam_old) / abs(lam)
        history.append((k, lam, rel))
        if rel < tol:
            break
        lam_old = lam
    return lam, x, history

A = np.array([[4, 1, 0],
              [1, 3, 1],
              [0, 1, 2]], dtype=float)

lam, vec, hist = power_method(A, tol=1e-10, max_iter=500)
print(f"Dominant eigenvalue = {lam:.8f}")
print("Eigenvector (normalised) =", vec)
print(f"Iterations = {len(hist)}")
print("\niter   lambda_k      relative change")
for k, l, r in hist[:8]:
    print(f"{k:4d}  {l:12.8f}  {r:12.3e}")
print("  ...")
print(f"{hist[-1][0]:4d}  {hist[-1][1]:12.8f}  {hist[-1][2]:12.3e}")

# verification only
print("\nnp.linalg.eig eigenvalues:", np.linalg.eigvals(A))

plt.semilogy([h[0] for h in hist[1:]], [h[2] for h in hist[1:]], "o-")
plt.xlabel("iteration"); plt.ylabel("relative change in lambda"); plt.grid(True)
plt.show()