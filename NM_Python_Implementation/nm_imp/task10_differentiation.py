# TASK 10: Forward and central difference for f(x) = e^x
import math

def derivative_estimates(x, h):
    if h == 0:
        raise ValueError("h must be non-zero")
    f = math.exp
    Df = (f(x + h) - f(x)) / h
    Dc = (f(x + h) - f(x - h)) / (2 * h)
    exact = math.exp(x)                    # f'(x) = e^x
    return Df, Dc, abs(Df - exact), abs(Dc - exact)

x = 1.0
print("   h        Df          Dc       |error Df|   |error Dc|")
for h in [0.1, 0.01]:
    Df, Dc, eF, eC = derivative_estimates(x, h)
    print(f"{h:6.2f}  {Df:10.6f}  {Dc:10.6f}  {eF:11.3e}  {eC:11.3e}")
print(f"exact f'(1) = {math.exp(1):.6f}")

# Comment: forward error is O(h) (drops about 10x), central error is O(h^2) (drops about 100x).
