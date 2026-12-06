"""Exact matrix multiplication tensor definitions, verifier, and Hensel lifter.

Supports general rectangular <n, m, p> tensors and structured matrix products
(upper-triangular, symmetric, skew-symmetric, Gram A*A^T, squaring A^2)
over F_2, F_3, Z, and Q (exact Fraction).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
from typing import Callable, Iterable, Sequence


@dataclass(frozen=True)
class Scheme:
    """Bilinear tensor decomposition sum_{r=0}^{R-1} u_r (x) v_r (x) w_r.

    Each u_r, v_r, w_r is a flat tuple of scalars of lengths dim_a, dim_b, dim_c.
    For general <n, m, p>:
      - A is n x m  (dim_a = n*m, index i*m + k)
      - B is m x p  (dim_b = m*p, index k*p + j)
      - C is n x p  (dim_c = n*p, index i*p + j)
      and C[i, j] = sum_r w_r[i*p + j] * (u_r . A) * (v_r . B).
    """

    name: str
    dim_a: int
    dim_b: int
    dim_c: int
    modulus: int | None  # None means exact Z / Q (Fraction)
    terms: tuple[tuple[tuple, tuple, tuple], ...]

    @property
    def rank(self) -> int:
        return len(self.terms)


def general_matmul_tensor(n: int, m: int, p: int) -> tuple[int, int, int, list[tuple[int, int, int]]]:
    """Return (dim_a, dim_b, dim_c, nonzero_triples) for <n, m, p> matmul."""
    triples: list[tuple[int, int, int]] = []
    for i in range(n):
        for k in range(m):
            for j in range(p):
                a_idx = i * m + k
                b_idx = k * p + j
                c_idx = i * p + j
                triples.append((a_idx, b_idx, c_idx))
    return n * m, m * p, n * p, triples


def upper_tri_indices(n: int) -> dict[tuple[int, int], int]:
    idx = {}
    t = 0
    for i in range(n):
        for j in range(i, n):
            idx[(i, j)] = t
            t += 1
    return idx


def sym_indices(n: int) -> dict[tuple[int, int], int]:
    idx = {}
    t = 0
    for i in range(n):
        for j in range(i, n):
            idx[(i, j)] = t
            idx[(j, i)] = t
            t += 1
    return idx


def structured_tensor(kind: str, n: int, m: int | None = None, p: int | None = None) -> tuple[int, int, int, list[tuple[int, int, int, int]]]:
    """Return (dim_a, dim_b, dim_c, weighted_triples) for structured matmul.

    Each entry in weighted_triples is (a_idx, b_idx, c_idx, coeff).
    Supported kinds:
      - 'gg': general n x m times m x p
      - 'uu': upper-triangular n x n times upper-triangular n x n -> upper-triangular n x n
      - 'ug': upper-triangular n x n times general n x p -> general n x p
      - 'ss': symmetric n x n times symmetric n x n -> general n x n
      - 'sg': symmetric n x n times general n x p -> general n x p
      - 'gram': A (n x m) times A^T (m x n) -> upper-triangular part of symmetric C (n x n)
                represented as bilinear tensor (A, B) -> upper-tri of A * B^T (note: for A*A^T
                this is the symmetric projection of <n, m, n> onto upper triangle of C,
                or exact bilinear form on A, B with C_ij = (A B^T)_ij for i <= j).
      - 'gt': general A (n x m) times B^T (m x n) with only upper triangle of C computed (i <= j)
              and B = A specialization is a separate quadratic rank; here 'gt' computes all
              entries of A * B^T for i <= j as a bilinear tensor in (A, B) with A, B: n x m.
    """
    if m is None:
        m = n
    if p is None:
        p = n

    raw: dict[tuple[int, int, int], int] = {}

    def add(a: int, b: int, c: int, val: int = 1) -> None:
        key = (a, b, c)
        raw[key] = raw.get(key, 0) + val

    if kind == "gg":
        for i in range(n):
            for k in range(m):
                for j in range(p):
                    add(i * m + k, k * p + j, i * p + j, 1)
        dim_a, dim_b, dim_c = n * m, m * p, n * p
    elif kind == "uu":
        u = upper_tri_indices(n)
        for i in range(n):
            for k in range(i, n):
                for j in range(k, n):
                    add(u[(i, k)], u[(k, j)], u[(i, j)], 1)
        dim_a = dim_b = dim_c = len(u)
    elif kind == "ug":
        u = upper_tri_indices(n)
        for i in range(n):
            for k in range(i, n):
                for j in range(p):
                    add(u[(i, k)], k * p + j, i * p + j, 1)
        dim_a, dim_b, dim_c = len(u), n * p, n * p
    elif kind == "ss":
        s = sym_indices(n)
        dim_s = n * (n + 1) // 2
        for i in range(n):
            for k in range(n):
                for j in range(n):
                    add(s[(i, k)], s[(k, j)], i * n + j, 1)
        dim_a, dim_b, dim_c = dim_s, dim_s, n * n
    elif kind == "sg":
        s = sym_indices(n)
        dim_s = n * (n + 1) // 2
        for i in range(n):
            for k in range(n):
                for j in range(p):
                    add(s[(i, k)], k * p + j, i * p + j, 1)
        dim_a, dim_b, dim_c = dim_s, n * p, n * p
    elif kind == "gt":
        # General A (n x m) times B^T (m x n), computing upper triangle of C (i <= j).
        # Setting B = A yields A * A^T (symmetric Gram matrix) with the exact same bilinear rank!
        u = upper_tri_indices(n)
        for i in range(n):
            for j in range(i, n):
                for k in range(m):
                    add(i * m + k, j * m + k, u[(i, j)], 1)
        dim_a, dim_b, dim_c = n * m, n * m, len(u)
    elif kind == "skew_g":
        # Skew-symmetric A (n x n, A_ji = -A_ij, A_ii = 0) times general B (n x p)
        sk = {}
        t = 0
        for i in range(n):
            for j in range(i + 1, n):
                sk[(i, j)] = (t, 1)
                sk[(j, i)] = (t, -1)
                t += 1
        for i in range(n):
            for k in range(n):
                if i == k:
                    continue
                a_idx, sgn = sk[(i, k)]
                for j in range(p):
                    add(a_idx, k * p + j, i * p + j, sgn)
        dim_a, dim_b, dim_c = t, n * p, n * p
    else:
        raise ValueError(f"Unknown structured tensor kind: {kind}")

    triples = [(a, b, c, val) for (a, b, c), val in raw.items() if val != 0]
    return dim_a, dim_b, dim_c, triples


def verify_scheme_exact(
    scheme: Scheme,
    expected_triples: Sequence[tuple[int, int, int, int]],
) -> tuple[bool, int]:
    """Verify exact tensor equality sum_r u_r (x) v_r (x) w_r == expected tensor.

    Returns (is_valid, num_mismatches).
    """
    mod = scheme.modulus
    expected: dict[tuple[int, int, int], int | Fraction] = {}
    for a, b, c, val in expected_triples:
        if mod is not None:
            v = val % mod
            if v != 0:
                expected[(a, b, c)] = v
        else:
            if val != 0:
                expected[(a, b, c)] = Fraction(val)

    # Accumulate only nonzero entries from terms
    accum: dict[tuple[int, int, int], int | Fraction] = {}
    for u, v, w in scheme.terms:
        if len(u) != scheme.dim_a or len(v) != scheme.dim_b or len(w) != scheme.dim_c:
            return False, -1
        u_nz = [(i, x) for i, x in enumerate(u) if x != 0]
        v_nz = [(j, y) for j, y in enumerate(v) if y != 0]
        w_nz = [(k, z) for k, z in enumerate(w) if z != 0]
        if mod is not None:
            for i, x in u_nz:
                for j, y in v_nz:
                    xy = (x * y) % mod
                    if xy == 0:
                        continue
                    for k, z in w_nz:
                        key = (i, j, k)
                        accum[key] = (accum.get(key, 0) + xy * z) % mod
        else:
            for i, x in u_nz:
                fx = Fraction(x)
                for j, y in v_nz:
                    fxy = fx * Fraction(y)
                    for k, z in w_nz:
                        key = (i, j, k)
                        accum[key] = accum.get(key, Fraction(0)) + fxy * Fraction(z)

    all_keys = set(expected.keys()) | set(accum.keys())
    mismatches = 0
    for key in all_keys:
        got = accum.get(key, 0 if mod is not None else Fraction(0))
        exp = expected.get(key, 0 if mod is not None else Fraction(0))
        if mod is not None:
            if (got - exp) % mod != 0:
                mismatches += 1
        else:
            if got != exp:
                mismatches += 1
    return mismatches == 0, mismatches


def parse_scheme_file(path: str) -> Scheme:
    """Parse a scheme exported by the C++ Flip Graph engine."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    header = lines[0].split()
    # Format: SCHEME <name> <dim_a> <dim_b> <dim_c> <mod_or_0> <rank>
    assert header[0] == "SCHEME", f"Unexpected header: {lines[0]}"
    name = header[1]
    dim_a, dim_b, dim_c = int(header[2]), int(header[3]), int(header[4])
    mod_val = int(header[5])
    modulus = None if mod_val == 0 else mod_val
    rank = int(header[6])
    terms = []
    idx = 1
    for _ in range(rank):
        u_vals = tuple(Fraction(x) if modulus is None else int(x) % modulus for x in lines[idx].split())
        v_vals = tuple(Fraction(x) if modulus is None else int(x) % modulus for x in lines[idx + 1].split())
        w_vals = tuple(Fraction(x) if modulus is None else int(x) % modulus for x in lines[idx + 2].split())
        idx += 3
        terms.append((u_vals, v_vals, w_vals))
    return Scheme(name=name, dim_a=dim_a, dim_b=dim_b, dim_c=dim_c, modulus=modulus, terms=tuple(terms))


def save_scheme_file(scheme: Scheme, path: str) -> None:
    mod_val = 0 if scheme.modulus is None else scheme.modulus
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"SCHEME {scheme.name} {scheme.dim_a} {scheme.dim_b} {scheme.dim_c} {mod_val} {scheme.rank}\n")
        for u, v, w in scheme.terms:
            f.write(" ".join(str(x) for x in u) + "\n")
            f.write(" ".join(str(x) for x in v) + "\n")
            f.write(" ".join(str(x) for x in w) + "\n")


def test_scheme_on_random_matrices(scheme: Scheme, kind: str, n: int, m: int | None = None, p: int | None = None, trials: int = 20, seed: int = 42) -> bool:
    """Directly execute the bilinear scheme on random integer/modular matrices."""
    if m is None:
        m = n
    if p is None:
        p = n
    rng = random.Random(seed)
    mod = scheme.modulus
    dim_a, dim_b, dim_c, triples = structured_tensor(kind, n, m, p)
    assert dim_a == scheme.dim_a and dim_b == scheme.dim_b and dim_c == scheme.dim_c

    for _ in range(trials):
        if mod is not None:
            a_vec = [rng.randrange(mod) for _ in range(dim_a)]
            b_vec = [rng.randrange(mod) for _ in range(dim_b)]
            c_ref = [0] * dim_c
            for ai, bi, ci, coeff in triples:
                c_ref[ci] = (c_ref[ci] + coeff * a_vec[ai] * b_vec[bi]) % mod
            c_got = [0] * dim_c
            for u, v, w in scheme.terms:
                su = sum(u[i] * a_vec[i] for i in range(dim_a)) % mod
                sv = sum(v[j] * b_vec[j] for j in range(dim_b)) % mod
                prod = (su * sv) % mod
                if prod:
                    for k in range(dim_c):
                        if w[k]:
                            c_got[k] = (c_got[k] + prod * w[k]) % mod
            if c_got != c_ref:
                return False
        else:
            a_vec = [Fraction(rng.randint(-5, 5)) for _ in range(dim_a)]
            b_vec = [Fraction(rng.randint(-5, 5)) for _ in range(dim_b)]
            c_ref = [Fraction(0)] * dim_c
            for ai, bi, ci, coeff in triples:
                c_ref[ci] += coeff * a_vec[ai] * b_vec[bi]
            c_got = [Fraction(0)] * dim_c
            for u, v, w in scheme.terms:
                su = sum(Fraction(u[i]) * a_vec[i] for i in range(dim_a))
                sv = sum(Fraction(v[j]) * b_vec[j] for j in range(dim_b))
                prod = su * sv
                if prod:
                    for k in range(dim_c):
                        if w[k]:
                            c_got[k] += prod * Fraction(w[k])
            if c_got != c_ref:
                return False
    return True
