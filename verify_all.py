#!/usr/bin/env python3
"""Verify every exact matrix multiplication scheme in schemes/ using exact Fraction arithmetic."""

import re
import sys
from pathlib import Path
from fractions import Fraction

from tensor_core import (
    parse_scheme_file,
    structured_tensor,
    verify_scheme_exact,
    test_scheme_on_random_matrices,
)

PAT = re.compile(r"^(gg|uu|ug|gt|ss|sg|skew_g)_(\d+)x(\d+)x(\d+)_r(\d+)_.*\.scheme$")


def main() -> int:
    scheme_dir = Path(__file__).parent / "schemes"
    files = sorted(scheme_dir.glob("*.scheme"))
    if not files:
        print("No .scheme files found!", file=sys.stderr)
        return 1

    all_ok = True
    print(f"Verifying {len(files)} exact schemes in exact rational (Fraction) arithmetic...\n")
    print(f"{'Scheme':<36} {'Rank':>4} {'Ring':<10} {'Exact':>6} {'Rand':>6}")
    print("-" * 68)
    for f in files:
        m = PAT.match(f.name)
        if not m:
            print(f"Skipping unrecognized filename: {f.name}")
            continue
        kind, n_s, k_s, p_s, r_s = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
        scheme = parse_scheme_file(str(f))
        assert scheme.rank == r_s, f"Rank mismatch in {f.name}: {scheme.rank} vs {r_s}"

        _, _, _, expected_triples = structured_tensor(kind, n_s, k_s, p_s)
        exact_ok, mismatches = verify_scheme_exact(scheme, expected_triples)
        rand_ok = test_scheme_on_random_matrices(scheme, kind, n_s, k_s, p_s, trials=5)

        denoms = sorted({Fraction(c).denominator for term in scheme.terms for vec in term for c in vec})
        if denoms == [1]:
            ring = "Z"
        elif all((d & (d - 1)) == 0 for d in denoms):
            ring = f"Z[1/{max(denoms)}]"
        else:
            ring = "Q"

        print(f"{f.name:<36} {scheme.rank:>4} {ring:<10} {'PASS' if exact_ok else f'FAIL({mismatches})':>6} {'PASS' if rand_ok else 'FAIL':>6}")
        if not (exact_ok and rand_ok):
            all_ok = False

    print("-" * 68)
    if all_ok:
        print(f"ALL {len(files)}/{len(files)} SCHEMES VERIFIED 100% EXACT (0 MISMATCHES)!")
        return 0
    print("VERIFICATION FAILED!", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
