"""Finite-dimensional irreducible representations of sl(2,C).

Complex Lie algebra sl(2,C): [H,E]=2E, [H,F]=-2F, [E,F]=H.
Irreps are labelled by spin j in {0, 1/2, 1, ...}, dimension 2j+1.

Viewed as a *real* Lie group (the Lorentz group SL(2,C)), irreps are
labelled by (j1, j2) = D_j1 (x) conj(D_j2), dimension (2j1+1)(2j2+1).
"""
import argparse
from fractions import Fraction

import numpy as np


def irrep(j):
    """Return (H, E, F) matrices of the spin-j irrep in the basis m = j..-j."""
    j = Fraction(j)
    if j < 0 or (2 * j).denominator != 1:
        raise ValueError("j must be a non-negative integer or half-integer")
    n = int(2 * j) + 1
    m = np.array([float(j - k) for k in range(n)])
    H = np.diag(2 * m).astype(complex)
    E = np.zeros((n, n), complex)
    F = np.zeros((n, n), complex)
    for k in range(1, n):  # E raises m: |m-1> -> |m>
        c = np.sqrt(float(j * (j + 1)) - m[k] * (m[k] + 1))
        E[k - 1, k] = c
        F[k, k - 1] = c
    return H, E, F


def lorentz_irrep(j1, j2):
    """Generators (J = A + B, K = i(A - B)) of the (j1, j2) rep of SL(2,C) as a
    real group; A acts on D_j1, B on conj(D_j2). Returns H,E,F for the
    holomorphic part (acting on the first factor) and the antiholomorphic part."""
    H1, E1, F1 = irrep(j1)
    H2, E2, F2 = irrep(j2)
    I1, I2 = np.eye(len(H1)), np.eye(len(H2))
    hol = tuple(np.kron(X, I2) for X in (H1, E1, F1))
    anti = tuple(np.kron(I1, X.conj()) for X in (H2, E2, F2))
    return hol, anti


def casimir(H, E, F):
    """C = H^2/4 + (EF+FE)/2 ; equals j(j+1) on spin-j irrep."""
    return H @ H / 4 + (E @ F + F @ E) / 2


def check(H, E, F, tol=1e-9):
    comm = lambda A, B: A @ B - B @ A
    return (np.allclose(comm(H, E), 2 * E, atol=tol)
            and np.allclose(comm(H, F), -2 * F, atol=tol)
            and np.allclose(comm(E, F), H, atol=tol))


def print_mats(H, E, F, indent="    "):
    for name, M in (("H", H), ("E", E), ("F", F)):
        txt = np.array2string(M.real if np.allclose(M.imag, 0) else M)
        print(f"{indent}{name} =")
        print("\n".join(indent + "  " + line for line in txt.splitlines()))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-dim", type=int, default=4, help="list irreps up to this dimension")
    p.add_argument("--lorentz", action="store_true", help="also list (j1,j2) reps of SL(2,C) as real group")
    p.add_argument("--show", type=str, default=None, help="print matrices for spin j, e.g. 1 or 3/2")
    a = p.parse_args()
    np.set_printoptions(precision=4, suppress=True, linewidth=150)

    print("Holomorphic irreps of sl(2,C):")
    for n in range(1, a.max_dim + 1):
        j = Fraction(n - 1, 2)
        H, E, F = irrep(j)
        print(f"  j={j}, dim={n}, Casimir={casimir(H, E, F)[0, 0].real:.4f}, valid={check(H, E, F)}")
        print_mats(H, E, F)

    if a.lorentz:
        print("\nIrreps (j1,j2) of SL(2,C) as a real Lie group:")
        for n1 in range(1, a.max_dim + 1):
            for n2 in range(1, a.max_dim + 1):
                if n1 * n2 <= a.max_dim:
                    j1, j2 = Fraction(n1 - 1, 2), Fraction(n2 - 1, 2)
                    hol, anti = lorentz_irrep(j1, j2)
                    ok = check(*hol) and check(*anti)
                    print(f"  ({j1},{j2}), dim={n1 * n2}, valid={ok}")
                    for label, mats in (("holomorphic", hol), ("antiholomorphic", anti)):
                        print(f"    {label} part:")
                        print_mats(*mats, indent="      ")

    if a.show:
        print(f"\nSpin {a.show}:")
        print_mats(*irrep(Fraction(a.show)), indent="  ")


if __name__ == "__main__":
    main()
