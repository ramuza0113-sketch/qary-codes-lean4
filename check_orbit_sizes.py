"""Fast anchor-fiber enumeration of exact 4-tuple orbit counts for all open q-ary cells."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

# Canonical order of the 15 Bell partitions of {0, 1, 2, 3}:
# First 5: 0 and 1 together (Block B: v1_r = v2_r = 0)
#   0: (0,1,2,3)   -> (0,0,0,0)
#   1: (0,1,2),(3) -> (0,0,0,*)
#   2: (0,1,3),(2) -> (0,0,*,0)
#   3: (0,1),(2,3) -> (0,0,a,a)
#   4: (0,1),(2),(3)->(0,0,a,b)
# Next 10: 0 and 1 apart (Block A: v1_r = 0, v2_r = 1)
#   5: (0,2,3),(1) -> (0,1,0,0)
#   6: (0,2),(1,3) -> (0,1,0,1)
#   7: (0,2),(1),(3)->(0,1,0,>=2)
#   8: (0,3),(1,2) -> (0,1,1,0)
#   9: (1,2,3),(0) -> (0,1,1,1)
#  10: (1,2),(0),(3)->(0,1,1,>=2)
#  11: (0,3),(1),(2)->(0,1,>=2,0)
#  12: (1,3),(0),(2)->(0,1,>=2,1)
#  13: (2,3),(0),(1)->(0,1,a>=2,a>=2)
#  14: (0),(1),(2),(3)->(0,1,a>=2,b>=2) [ONLY when q >= 4!]
PARTS_15 = [
    ((0, 1, 2, 3),),
    ((0, 1, 2), (3,)),
    ((0, 1, 3), (2,)),
    ((0, 1), (2, 3)),
    ((0, 1), (2,), (3,)),
    ((0, 2, 3), (1,)),
    ((0, 2), (1, 3)),
    ((0, 2), (1,), (3,)),
    ((0, 3), (1, 2)),
    ((1, 2, 3), (0,)),
    ((1, 2), (0,), (3,)),
    ((0, 3), (1,), (2,)),
    ((1, 3), (0,), (2,)),
    ((2, 3), (0,), (1,)),
    ((0,), (1,), (2,), (3,)),
]


def build_s4_maps(m: int) -> list[tuple[int, ...]]:
    pts = [tuple(sorted(tuple(sorted(blk)) for blk in p)) for p in PARTS_15[:m]]
    p_idx = {p: i for i, p in enumerate(pts)}
    maps = []
    for perm in itertools.permutations(range(4)):
        mp = [0] * m
        for i, p in enumerate(pts):
            np_p = tuple(sorted(tuple(sorted(perm[x] for x in blk)) for blk in p))
            mp[p_idx[np_p]] = i
        maps.append(tuple(mp))
    return maps


S4_MAPS = {3: build_s4_maps(14), 4: build_s4_maps(15), 5: build_s4_maps(15)}


def count_orbits_fast(q: int, n: int, d: int) -> tuple[int, int, float]:
    """Return `(num_orb3, num_orb4, elapsed_s)` using minimal-distance pair symmetry `t = d(0,1) <= all others`!"""
    t0 = time.perf_counter()
    m = 14 if q == 3 else 15
    s4_maps = S4_MAPS[q]

    # Count 3-word orbits first: partitions of {0,1,2} into <= q parts (`5` for all q >= 3!)
    # Wait: let's count 3-word orbits directly from single-fibers around `(v1, v2)`!
    orb3_set = set()
    orb4_set = set()

    for t in range(d, n + 1):
        nb = n - t
        # Single-word fiber around (v1, v2) at distance t:
        # u = (a0, a1, a2, b0) where:
        #   a0 + a1 + a2 = t  (counts of 0, 1, >=2 on Block A; note if q==2 then a2=0, here q>=3 so a2>=0)
        #   0 <= b0 <= nb     (count of 0 on Block B; b_nz = nb - b0)
        #   d(v1, alpha) = n - (a0 + b0) >= d  (and >= t if we only want 4-word min-dist t, wait: for orb3 we want >= d, for orb4 we can require >= t!)
        fibs_ge_t = []
        for b0 in range(max(0, n - d - t), min(nb, n - d) + 1):
            # Wait: a0 + b0 <= n - t => max a0 = n - t - b0 = nb - b0!
            pass
        # Let's enumerate all valid single-fibers with d(v1, alpha) >= d and d(v2, alpha) >= d:
        fibs_all = []
        for b0 in range(min(nb, n - d) + 1):
            max_a01 = min(t, n - d - b0)
            for a0 in range(max_a01 + 1):
                for a1 in range(min(t - a0, max_a01) + 1):
                    a2 = t - a0 - a1
                    d1 = n - (a0 + b0)
                    d2 = n - (a1 + b0)
                    fibs_all.append((a0, a1, a2, b0, d1, d2))
                    # Canonical 3-word orbit: 5 partitions of {0,1,2}:
                    # p000 = b0, p001 = nb - b0, p010 = a0, p101? Wait:
                    # {{0,1,2}}: b0
                    # {{0,1},{2}}: nb - b0
                    # {{0,2},{1}}: a0
                    # {{1,2},{0}}: a1
                    # {{0},{1},{2}}: a2
                    orb3_set.add((b0, tuple(sorted((nb - b0, a0, a1))), a2))

        # For 4-word orbits, every 4-subset has a pair achieving min distance `t`, so we ONLY need pairs of fibers with `d1 >= t, d2 >= t` AND `d(alpha, beta) >= t`!
        fibs_t = [(a0, a1, a2, b0) for (a0, a1, a2, b0, d1, d2) in fibs_all if d1 >= t and d2 >= t]
        nf = len(fibs_t)
        for i in range(nf):
            ua0, ua1, ua2, ub0 = fibs_t[i]
            ub1 = nb - ub0
            for j in range(i, nf):
                va0, va1, va2, vb0 = fibs_t[j]
                vb1 = nb - vb0
                # Max possible agreement between alpha and beta is:
                # min(ub0, vb0) + min(ub1, vb1) + min(ua0, va0) + min(ua1, va1) + min(ua2, va2)
                # Wait: we need AGREEMENT <= n - t = nb!!
                # Minimum possible agreement on Block B + Block A:
                min_b00 = max(0, ub0 + vb0 - nb)
                min_a00 = max(0, ua0 + va0 - t)
                if min_b00 + min_a00 > nb:
                    continue
                # Enumerate Block B counts: (b00, b01, b10, b11_eq, b11_neq)
                # Given ub0 = b00 + b10, vb0 = b00 + b01:
                for b00 in range(min_b00, min(ub0, vb0) + 1):
                    b10 = ub0 - b00
                    b01 = vb0 - b00
                    b_both_nz = nb - b00 - b10 - b01
                    for b_eq in range(min(b_both_nz, nb - b00) + 1):
                        b_neq = b_both_nz - b_eq
                        # If q == 2 then b_neq == 0; here q >= 3 so b_neq >= 0 is always valid!
                        rem_agree = nb - (b00 + b_eq)
                        if rem_agree < 0:
                            continue
                        # Now Block A: 3x3 nonnegative matrix M[r][c] (r,c in {0,1,2}) with row sums (ua0,ua1,ua2) and col sums (va0,va1,va2)
                        # Agreement on Block A is M00 + M11 + a_eq (where M22 = a_eq + a_neq; if q==3 then a_neq == 0 so a_eq == M22!)
                        for m00 in range(max(0, ua0 + va0 - t), min(ua0, va0, rem_agree) + 1):
                            for m01 in range(max(0, ua0 - m00 - va2), min(ua0 - m00, va1) + 1):
                                m02 = ua0 - m00 - m01
                                r_va0 = va0 - m00
                                r_va1 = va1 - m01
                                r_va2 = va2 - m02
                                for m10 in range(max(0, ua1 - r_va1 - r_va2), min(ua1, r_va0) + 1):
                                    for m11 in range(
                                        max(0, ua1 - m10 - r_va2),
                                        min(ua1 - m10, r_va1, rem_agree - m00) + 1,
                                    ):
                                        m12 = ua1 - m10 - m11
                                        m20 = r_va0 - m10
                                        m21 = r_va1 - m11
                                        m22 = r_va2 - m12
                                        if m20 < 0 or m21 < 0 or m22 < 0:
                                            continue
                                        max_aeq = min(m22, rem_agree - m00 - m11)
                                        min_aeq = m22 if q == 3 else 0
                                        if min_aeq > max_aeq:
                                            continue
                                        for a_eq in range(min_aeq, max_aeq + 1):
                                            a_neq = m22 - a_eq
                                            if q == 3:
                                                vec = (
                                                    b00, b01, b10, b_eq, b_neq,
                                                    m00, m01, m02, m10, m11, m12, m20, m21, a_eq,
                                                )
                                            else:
                                                vec = (
                                                    b00, b01, b10, b_eq, b_neq,
                                                    m00, m01, m02, m10, m11, m12, m20, m21, a_eq, a_neq,
                                                )
                                            orb4_set.add(min(tuple(vec[p] for p in mp) for mp in s4_maps))

    return len(orb3_set), len(orb4_set), time.perf_counter() - t0


def main() -> None:
    data = json.loads((Path(__file__).resolve().parent / "brouwer_qary_live.json").read_text(encoding="utf-8"))
    for q_str in ("3", "4", "5"):
        q = int(q_str)
        print(f"=== q = {q} ===", flush=True)
        for c in data[q_str]:
            if c["lb"] < c["closed_ub"]:
                if c["n"] - c["d"] >= 11 and q >= 4:
                    continue
                n3, n4, dt = count_orbits_fast(q, c["n"], c["d"])
                print(
                    f"  A_{q}({c['n']:2d},{c['d']:2d}) [{c['lb']:7d}..{c['closed_ub']:7d}] ({c['closed_reason']:12s}): "
                    f"|Omega_3|={n3:4d}, |Omega_4|={n4:6d} ({dt:.3f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
