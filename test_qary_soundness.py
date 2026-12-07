"""Rigorous Primal Code-Soundness & Literature-Benchmark Suite for `qary_codes.py`."""

from __future__ import annotations

import itertools
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

_ncpu = str(os.cpu_count() or 16)
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_k] = _ncpu
os.environ["EXACTSDP_GPU_SLEEP_RATIO"] = "0.0"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exactsdp"))

from exactsdp import certify_conic_dual_ldlt, solve_clarabel, verify_certificate_dict
from exactsdp.domains.qary_codes import (
    PARTS_15,
    _s4_perm_maps,
    build_qary_code_sdp,
    orbit_from_part_counts,
)


def make_linear_code_prime(p: int, gen_rows: list[list[int]]) -> list[tuple[int, ...]]:
    k = len(gen_rows)
    n = len(gen_rows[0])
    code = []
    for coeffs in itertools.product(range(p), repeat=k):
        word = tuple(sum(coeffs[r] * gen_rows[r][c] for r in range(k)) % p for c in range(n))
        code.append(word)
    return code


def make_f4_code(gen_rows: list[list[int]]) -> list[tuple[int, ...]]:
    # GF(4) = {0, 1, 2=omega, 3=omega^2}, addition = XOR, mul table:
    mul = [
        [0, 0, 0, 0],
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
    ]
    k = len(gen_rows)
    n = len(gen_rows[0])
    code = []
    for coeffs in itertools.product(range(4), repeat=k):
        w = []
        for c in range(n):
            acc = 0
            for r in range(k):
                acc ^= mul[coeffs[r]][gen_rows[r][c]]
            w.append(acc)
        code.append(tuple(w))
    return code


def empirical_Y_from_code(q: int, n: int, d: int, code: list[tuple[int, ...]], prob) -> list[Fraction]:
    """Compute exact rational `Y_C(omega) = q^n * y_C(omega)` by exact subcode counting on `code`."""
    M = len(code)
    assert M >= 1
    for i in range(M):
        for j in range(i + 1, M):
            dist = sum(1 for a, b in zip(code[i], code[j]) if a != b)
            assert dist >= d, f"Invalid test code: dist={dist} < d={d}"

    num_parts = 14 if q == 3 else 15
    p_idx_map = {p: idx for idx, p in enumerate(PARTS_15[:num_parts])}
    s4_maps = _s4_perm_maps(num_parts)

    # Count distinct k-element subsets of `code` in each orbit (`k = 1, 2, 3, 4`)!
    # Wait: recall `y(S) = (# of S' in Orb_G(S) with S' subseteq C) / |Orb_G(S)|`, and `Y(S) = q^n * y(S)`!
    # Equivalently, using ORDERED 4-tuples `(w0, w1, w2, w3) in C^4`:
    # For any ordered 4-tuple orbit `mu` (partition count vector):
    # `|Orb_G^{ord}(mu)| = q^n * multinom(n; mu) * prod_P prod_{b=1}^{|P|-1} (q - b)^{mu_P}`!
    # Wait: if `S` has size `k`, two ordered 4-tuples with the SAME underlying subset `S` and SAME `mu`?
    # Even simpler and 100% direct: compute `N_omega(C)` = number of UNORDERED subsets `S subseteq C` in orbit `omega`,
    # and divide by `|Orb_G(S)| / q^n`!
    name_to_vid = {v.name: idx for idx, v in enumerate(prob.vars)}
    # Recover `var_orbits` in exact order from `build_qary_code_sdp`? Let's reconstruct `orb -> vid` by probing `orbit_from_part_counts`:
    # Actually let's compute `|Orb_G(S)| / q^n` and `N_omega(C)` directly on subsets of size 1, 2, 3, 4!
    # Wait: `prob` doesn't store `orb_to_vid` in metadata yet — let's check by rebuilding the exact sorted list!
    from exactsdp.domains.qary_codes import canon_orb3, canon_orb4

    var_orbits = prob.metadata["var_orbits"]
    orbits_3_set = {o for o in var_orbits if o[0] == "3"}
    orbits_4_set = {o for o in var_orbits if o[0] == "4"}
    assert len(var_orbits) == len(prob.vars)
    orb_to_vid = {o: idx for idx, o in enumerate(var_orbits)}

    counts: dict[tuple, int] = {o: 0 for o in var_orbits}
    counts[("1",)] = M

    # Size 2 subsets
    for i, j in itertools.combinations(range(M), 2):
        t = sum(1 for a, b in zip(code[i], code[j]) if a != b)
        counts[("2", t)] += 1

    # Size 3 subsets
    if orbits_3_set:
        for i, j, k in itertools.combinations(range(M), 3):
            w0, w1, w2 = code[i], code[j], code[k]
            b0 = c01 = c02 = c12 = a2 = 0
            for r in range(n):
                e01 = w0[r] == w1[r]
                e02 = w0[r] == w2[r]
                e12 = w1[r] == w2[r]
                if e01 and e02:
                    b0 += 1
                elif e01:
                    c01 += 1
                elif e02:
                    c02 += 1
                elif e12:
                    c12 += 1
                else:
                    a2 += 1
            counts[("3", canon_orb3(b0, c01, c02, c12, a2))] += 1

    # Size 4 subsets
    if orbits_4_set:
        for i0, i1, i2, i3 in itertools.combinations(range(M), 4):
            ws = (code[i0], code[i1], code[i2], code[i3])
            vec = [0] * num_parts
            for r in range(n):
                groups: dict[int, list[int]] = {}
                for wi in range(4):
                    groups.setdefault(ws[wi][r], []).append(wi)
                pt = tuple(sorted(tuple(g) for g in groups.values()))
                vec[p_idx_map[pt]] += 1
            counts[("4", canon_orb4(tuple(vec), num_parts))] += 1

    # Convert `counts[o]` to `Y(o) = counts[o] / (|Orb_G(o)| / q^n)` in exact `Fraction`!
    Y = [Fraction(0, 1)] * len(var_orbits)
    for idx, o in enumerate(var_orbits):
        if o[0] == "1":
            rel_orb = Fraction(1, 1)
        elif o[0] == "2":
            t = o[1]
            rel_orb = Fraction(math.comb(n, t) * ((q - 1) ** t), 2)
        elif o[0] == "3":
            b0, (c01, c02, c12), a2 = o[1]
            mult = (
                math.comb(n, b0)
                * math.comb(n - b0, c01)
                * math.comb(n - b0 - c01, c02)
                * math.comb(n - b0 - c01 - c02, c12)
                * ((q - 1) ** (c01 + c02 + c12))
                * (((q - 1) * (q - 2)) ** a2)
            )
            n_sym = len(set(itertools.permutations((c01, c02, c12))))
            rel_orb = Fraction(mult * n_sym, 6)
        else:
            vec = o[1]
            rem, mult = n, 1
            for idx_p, cnt in enumerate(vec):
                if cnt:
                    n_blocks = len(PARTS_15[idx_p])
                    col_ways = 1
                    for b_k in range(1, n_blocks):
                        col_ways *= q - b_k
                    mult *= math.comb(rem, cnt) * (col_ways**cnt)
                    rem -= cnt
            n_sym = len({tuple(vec[p] for p in mp) for mp in s4_maps})
            rel_orb = Fraction(mult * n_sym, 24)
        Y[idx] = Fraction(counts[o], 1) / rel_orb
    return Y


def verify_primal_feasibility(q: int, n: int, d: int, code: list[tuple[int, ...]], levels: tuple[str, ...]) -> None:
    for lvl in levels:
        prob = build_qary_code_sdp(q, n, d, level=lvl)  # type: ignore[arg-type]
        Y = empirical_Y_from_code(q, n, d, code, prob)

        # Check all cuts in exact Fraction
        for cut in prob.linear_cuts:
            lhs = sum(Fraction(cv) * Y[vid] for vid, cv in cut.coeffs.items())
            rhs = Fraction(cut.rhs)
            assert lhs <= rhs, f"[FAIL CUT] q={q} ({n},{d}) lvl={lvl} cut={cut.tag}: lhs={lhs} > rhs={rhs}"

        # Check all PSD blocks
        min_eig_all = float("inf")
        for blk in prob.psd_blocks:
            dim = blk.dim
            M_fl = np.zeros((dim, dim), dtype=np.float64)
            for c in range(dim):
                base = (c * (c + 1)) // 2
                for r in range(c + 1):
                    cell = blk.upper_tri[base + r]
                    if cell:
                        val = sum(float(qv * (Fraction(1, 1) if vid == -1 else Y[vid])) for vid, qv in cell.items())
                        M_fl[r, c] = val
                        M_fl[c, r] = val
            eigs = np.linalg.eigvalsh(M_fl)
            min_eig = float(eigs[0])
            min_eig_all = min(min_eig_all, min_eig)
            scale_nrm = max(1.0, float(np.max(np.abs(M_fl))))
            assert min_eig >= -1e-9 * scale_nrm, (
                f"[FAIL PSD] q={q} ({n},{d}) lvl={lvl} blk={blk.tag}: min_eig={min_eig:.3e} (norm={scale_nrm:.3e})"
            )
        print(
            f"[PASS CODE] (n={n}, M={len(code)}, d={d})_{q} lvl={lvl:4s}: "
            f"{len(prob.psd_blocks):3d} blks (min_eig={min_eig_all:+.2e}), {len(prob.linear_cuts):4d} cuts OK!",
            flush=True,
        )


def main() -> None:
    print("=== Step 1: Primal Code Soundness Tests ===", flush=True)
    # 1. Ternary [4, 2, 3]_3 tetracode (M = 9 = A_3(4, 3))
    c_3_4_3 = make_linear_code_prime(3, [[1, 0, 1, 1], [0, 1, 1, 2]])
    verify_primal_feasibility(3, 4, 3, c_3_4_3, ("GST", "B3+", "LPS", "B4", "B4+", "A4+"))

    # 2. Quaternary [6, 3, 4]_4 hexacode-like MDS/extended code: wait over F_4, [5, 3, 3]_4 (M = 64 = A_4(5,3))!
    # Check [5, 2, 4]_4 (M = 16 = A_4(5,4)) and [5, 3, 3]_4? Over GF(4), max MDS length is q+1=5, so [5, 3, 3]_4 exists!
    # Generator of [5, 3, 3]_4: [I_3 | P] where every 2x2 and 1x1 minor? Wait: [5,3,3]_4 needs every 2 cols of H=[P^T | I_2] independent,
    # i.e. 3 projective points in PG(1, 4) besides (1,0),(0,1): (1,1), (1,2), (1,3)!!
    c_4_5_3 = make_f4_code([[1, 0, 0, 1, 1], [0, 1, 0, 1, 2], [0, 0, 1, 1, 3]])
    verify_primal_feasibility(4, 5, 3, c_4_5_3, ("GST", "B3+", "LPS", "B4", "B4+", "A4+"))

    # 3. Quinary [6, 2, 5]_5 Reed-Solomon MDS code (M = 25 = A_5(6, 5))
    c_5_6_5 = make_linear_code_prime(5, [[1, 1, 1, 1, 1, 0], [0, 1, 2, 3, 4, 1]])
    verify_primal_feasibility(5, 6, 5, c_5_6_5, ("GST", "B3+", "LPS", "B4", "B4+", "A4+"))

    print("\n=== Step 2: Literature Benchmarks & First New Hierarchy Tests ===", flush=True)
    benchmarks = [
        (3, 7, 3, ("GST", "B3+", "B4+", "A4+"), 111),
        (4, 6, 3, ("GST", "LPS", "B4+", "A4+"), 176),
        (4, 7, 4, ("GST", "LPS", "B4+", "A4+"), 155),
        (5, 7, 4, ("GST", "LPS", "B4+", "A4+"), 489),
        (5, 7, 5, ("GST", "LPS", "B4+", "A4+"), 87),
        (4, 8, 5, ("GST", "B3+", "B4+"), 128),
        (5, 8, 5, ("GST", "B3+", "B4+"), 435),
        (5, 8, 6, ("GST", "B3+", "B4+", "A4+"), 65),
        (3, 12, 5, ("GST", "B3+"), 1557),
    ]
    for q, n, d, lvls, best_known in benchmarks:
        for lvl in lvls:
            t0 = time.perf_counter()
            prob = build_qary_code_sdp(q, n, d, level=lvl)  # type: ignore[arg-type]
            t_build = time.perf_counter() - t0
            t1 = time.perf_counter()
            sol = solve_clarabel(prob, tol=1e-10)
            t_solve = time.perf_counter() - t1
            fl_val = sol.primal_obj
            fl_int = int(math.floor(fl_val + 1e-6))
            marker = " *** NEW WORLD RECORD CANDIDATE! ***" if fl_int < best_known else ""
            print(
                f"  A_{q}({n:2d},{d:2d}) [{lvl:4s}]: SDP={fl_val:10.4f} (floor={fl_int:5d} vs known={best_known:5d}) "
                f"[vars={len(prob.vars):5d}, blks={len(prob.psd_blocks):3d}, cuts={len(prob.linear_cuts):4d}, "
                f"build={t_build:.2f}s, solve={t_solve:.2f}s, status={sol.status}]{marker}",
                flush=True,
            )


if __name__ == "__main__":
    main()
