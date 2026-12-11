"""The collapse law on a modern generator: for k members sampled on identical noise, compare the observed
variance ratio Var(merged)/mean Var(member) with the law (1+(k-1)rho_bar)/k, rho_bar = mean pairwise correlation of
the centred outputs (Thm 2). Exact for function averages; a weight average deviates by the parameterisation gap.
Usage: coupling_law.py NAME MERGED.npz MEMBER.npz [MEMBER.npz ...]"""
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from record import record  # noqa: E402

name, merged, members = sys.argv[1], sys.argv[2], sys.argv[3:]
L = lambda f: (lambda z: z - z.mean(0))(np.load(f)["z"].reshape(len(np.load(f)["z"]), -1).astype(np.float64))
M = [L(f) for f in members]; A = L(merged); k = len(M)
v = np.mean([(m ** 2).mean() for m in M])
rho = np.mean([(a * b).mean() / np.sqrt((a ** 2).mean() * (b ** 2).mean()) for a, b in itertools.combinations(M, 2)])
fun = sum(M) / k
record("coupling_law", name, rho=rho, law=(1 + (k - 1) * rho) / k, weight=(A ** 2).mean() / v, fun=(fun ** 2).mean() / v, gap=np.sqrt(((A - fun) ** 2).mean() / v))
print(f"{name:14s} k={k} rho_bar {rho:.4f}  law {(1 + (k - 1) * rho) / k:.4f}  observed {(A ** 2).mean() / v:.4f}  "
      f"function-avg {(fun ** 2).mean() / v:.4f}  gap |merged - function avg| / sd {np.sqrt(((A - fun) ** 2).mean() / v):.2e}")
