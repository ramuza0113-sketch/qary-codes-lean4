"""Standalone Zero-Float, Zero-Dependency Verifier for All 8 Certified Nonbinary Code
`A_q(n, d)` (`q in {3, 4, 5}`) World-Record Certificates (`certificates/*.json.xz`).

Imports ONLY Python standard library (`fractions`, `functools`, `itertools`, `json`,
`lzma`, `math`, `pathlib`, `sys`). For each certificate, this script performs TWO
complete zero-floating-point audits:
  1. Combinatorial Specification Reconstruction Audit (`verify_b3plus_problem_spec_stdlib`):
     Rebuilds the entire `X(omega_1) = 1` conditioned `B_{q,3}^+(n, d)` primal problem
     `(obj_offset, obj_scale, objective, psd_blocks, linear_cuts)` directly from the
     three integers `(q, n, d)` via exact integer Krawtchouk polynomials, Gijswijt's
     closed-form Terwilliger coefficients `alpha(i, j, t, p, a, k)`, recursive Plotkin /
     shortening subcode bounds, mixed-alphabet constant-composition fiber bounds, pair-fiber
     cliques, and 3-word Boolean RLT triangle cuts, asserting 100% exact match with the
     embedded `exactsdp.problem.v1` specification.
  2. Conic Weak-Duality & Bareiss `LDL^T` Audit (`verify_conic_dual_v1`):
     Verifies every active dual PSD block (`808` blocks total) via fraction-free Bareiss
     symmetric-pivoted integer `LDL^T` factorization and checks every dual cut multiplier
     (`9,145` cuts total) and variable dual defect in exact `fractions.Fraction`.
"""

from __future__ import annotations

import functools
import itertools
import json
import lzma
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(200000)

ROOT = Path(__file__).resolve().parent


def _assert_rat(x: Any) -> None:
    if type(x) is not Fraction:
        raise AssertionError(f"Expected exact fractions.Fraction, got {type(x)}")


def _q(pair: list[str] | tuple[str, str] | Fraction) -> Fraction:
    if type(pair) is Fraction:
        return pair
    return Fraction(int(pair[0]), int(pair[1]))


# ---------------------------------------------------------------------------
# Part 1: Pure-Stdlib Combinatorial Specification Reconstruction for `B_{q,3}^+`
# ---------------------------------------------------------------------------


def _canon_orb3(b0: int, c01: int, c02: int, c12: int, a2: int) -> tuple[int, tuple[int, int, int], int]:
    if c01 > c02:
        c01, c02 = c02, c01
    if c02 > c12:
        c02, c12 = c12, c02
    if c01 > c02:
        c01, c02 = c02, c01
    return (b0, (c01, c02, c12), a2)


@functools.lru_cache(maxsize=None)
def _krawtchouk_qary_int(q: int, n: int, k: int, x: int) -> int:
    qm1 = q - 1
    total = 0
    for j in range(k + 1):
        if j <= x and (k - j) <= (n - x):
            term = math.comb(x, j) * math.comb(n - x, k - j) * (qm1 ** (k - j))
            total = total - term if (j & 1) else total + term
    return total


@functools.lru_cache(maxsize=None)
def _beta_binary_terwilliger_int(m: int, i: int, j: int, k: int, t: int) -> int:
    if not (0 <= k <= i <= m - k and 0 <= k <= j <= m - k):
        return 0
    u_lo = max(t, k)
    u_hi = min(i, j, m - k)
    total = 0
    for u in range(u_lo, u_hi + 1):
        term = (
            math.comb(u, t)
            * math.comb(m - 2 * k, u - k)
            * math.comb(m - k - u, i - u)
            * math.comb(m - k - u, j - u)
        )
        total = total - term if ((u - t) & 1) else total + term
    return total


@functools.lru_cache(maxsize=None)
def _alpha_qary_terwilliger_int(q: int, n: int, i: int, j: int, t: int, p: int, a: int, k: int) -> int:
    if t < a or i < k or j < k or i > n + a - k or j > n + a - k:
        return 0
    bv = _beta_binary_terwilliger_int(n - a, i - a, j - a, k - a, t - a)
    if bv == 0:
        return 0
    g_lo = max(0, p - (t - a))
    g_hi = min(a, p)
    s_val = 0
    qm2 = q - 2
    for g in range(g_lo, g_hi + 1):
        e_qm2 = t - a - p + g
        pw = 1 if e_qm2 == 0 else (qm2**e_qm2)
        term = math.comb(a, g) * math.comb(t - a, p - g) * pw
        s_val = s_val - term if ((a - g) & 1) else s_val + term
    if s_val == 0:
        return 0
    return bv * ((q - 1) ** (i + j - t)) * s_val


def _min_binom2_sum_int(num_bins: int, total_items: int) -> int:
    if total_items <= 1 or num_bins <= 0:
        return 0
    quo, rem = divmod(total_items, num_bins)
    return (num_bins - rem) * (quo * (quo - 1) // 2) + rem * ((quo + 1) * quo // 2)


@functools.lru_cache(maxsize=None)
def _qary_fp_ub_int(q: int, n: int, d: int) -> int:
    if n <= 0:
        return 1
    if d <= 1:
        return q**n
    if d == 2:
        return q ** (n - 1)
    if d > n:
        return 1
    if d == n:
        return q
    ub = q * _qary_fp_ub_int(q, n - 1, d)
    if q * d > (q - 1) * n:
        plotkin_rat = (q * d) // (q * d - (q - 1) * n)
        ub = min(ub, plotkin_rat)
        for M in range(2, ub + 1):
            if (M * (M - 1) // 2) * (n - d) < n * _min_binom2_sum_int(q, M):
                ub = M - 1
                break
    return ub


def _canon_mixed_blocks(
    blocks: tuple[tuple[int, tuple[int, ...], int, int], ...] | list[tuple[int, tuple[int, ...], int, int]],
) -> tuple[tuple[int, tuple[int, ...], int, int], ...]:
    out = []
    for m_b, f_cnts, u_new, q_new in blocks:
        if m_b <= 0:
            continue
        if q_new == 0 and u_new > 0:
            return ((-1, (), 0, 0),)
        if q_new == 1:
            fc = list(f_cnts) + ([u_new] if u_new > 0 else [])
            u_n, q_n = 0, 0
        else:
            fc = [c for c in f_cnts if c > 0]
            u_n, q_n = u_new, (q_new if u_new > 0 else 0)
        if len(fc) == 1 and fc[0] == m_b and u_n == 0:
            continue
        fc.sort(reverse=True)
        out.append((m_b, tuple(fc), u_n, q_n))
    out.sort(reverse=True)
    return tuple(out)


def _mixed_fiber_concavity_ub_int(
    blocks: tuple[tuple[int, tuple[int, ...], int, int], ...],
    n_tot: int,
    d: int,
    max_k: int = 256,
) -> int:
    max_pair_agree_min = 0
    for m_b, f_cnts, u_new, q_new in blocks:
        if m_b <= 0:
            continue
        ag_b = max([0] + [2 * c - m_b for c in f_cnts])
        if q_new == 1:
            ag_b = max(ag_b, 2 * u_new - m_b)
        max_pair_agree_min += ag_b
    if n_tot - max_pair_agree_min < d:
        return 1
    for K in range(2, max_k + 1):
        min_agree = 0
        for m_b, f_cnts, u_new, q_new in blocks:
            for c in f_cnts:
                if c > 0:
                    min_agree += _min_binom2_sum_int(m_b, K * c)
            if u_new > 0 and q_new >= 1:
                min_agree += _min_binom2_sum_int(q_new * m_b, K * u_new)
        if (K * (K - 1) // 2) * (n_tot - d) < min_agree:
            return K - 1
    return 10**9


@functools.lru_cache(maxsize=None)
def _mixed_fiber_ub_int(
    canon_blocks: tuple[tuple[int, tuple[int, ...], int, int], ...],
    d: int,
    depth: int = 2,
    cap: int = 128,
) -> int:
    if canon_blocks == ((-1, (), 0, 0),):
        return 0
    if not canon_blocks or cap <= 1:
        return 1
    n_eff = sum(b[0] for b in canon_blocks)
    if n_eff < d:
        return 1
    ub = _mixed_fiber_concavity_ub_int(canon_blocks, n_eff, d, max_k=min(cap, 128))
    if ub <= 1:
        return ub
    if len(canon_blocks) >= 2:
        max_d_each = [m_b - max([0] + [2 * c - m_b for c in f_cnts]) for m_b, f_cnts, _, _ in canon_blocks]
        tot_max_d = sum(max_d_each)
        for idx, b_keep in enumerate(canon_blocks):
            other_d = tot_max_d - max_d_each[idx]
            if other_d < d:
                ub = min(
                    ub,
                    _mixed_fiber_ub_int(_canon_mixed_blocks((b_keep,)), d - other_d, depth=min(depth, 2), cap=min(ub, cap)),
                )
    if depth > 0 and ub > 1:
        for idx in range(min(len(canon_blocks), 3)):
            m_b, f_cnts, u_new, q_new = canon_blocks[idx]
            seen_c = set()
            for ci, c_val in enumerate(f_cnts):
                if c_val <= 0 or c_val in seen_c:
                    continue
                seen_c.add(c_val)
                nf = list(f_cnts)
                nf[ci] = c_val - 1
                nb = list(canon_blocks)
                nb[idx] = (m_b - 1, tuple(nf), u_new, q_new)
                sub_cap = (ub * c_val + m_b - 1) // m_b
                sub = _mixed_fiber_ub_int(_canon_mixed_blocks(nb), d, depth - 1, cap=min(128, sub_cap))
                ub = min(ub, (m_b * sub) // c_val)
            if u_new > 0 and q_new >= 2:
                nb = list(canon_blocks)
                nb[idx] = (m_b - 1, f_cnts, u_new - 1, q_new)
                sub_cap = (ub * u_new + q_new * m_b - 1) // (q_new * m_b)
                sub = _mixed_fiber_ub_int(_canon_mixed_blocks(nb), d, depth - 1, cap=min(128, sub_cap))
                ub = min(ub, (q_new * m_b * sub) // u_new)
    return ub


def verify_b3plus_problem_spec_stdlib(q: int, n: int, d: int, prob: dict[str, Any]) -> None:
    """Rebuild the exact `X(omega_1) = 1` `B_{q,3}^+(n, d)` specification from `(q, n, d)`
    in pure Python stdlib and assert 100% exact equality with `prob`.
    """
    d_list = list(range(d, n + 1))
    d_set_with_0 = {0} | set(d_list)
    orbits_1 = [("1",)]
    orbits_2 = [("2", t) for t in d_list]
    orbits_3_set: set[tuple] = set()
    t_single_fibers: dict[int, list[tuple[int, int, int, int]]] = {}
    for t in d_list:
        nb = n - t
        fibs = []
        for b0 in range(min(nb, n - d) + 1):
            max_a = min(t, n - d - b0)
            for a0 in range(max_a + 1):
                for a1 in range(min(t - a0, max_a) + 1):
                    a2 = t - a0 - a1
                    fibs.append((a0, a1, a2, b0))
                    orbits_3_set.add(("3", _canon_orb3(b0, nb - b0, a0, a1, a2)))
        t_single_fibers[t] = fibs

    var_orbits = orbits_1 + orbits_2 + sorted(orbits_3_set)
    orb_to_vid = {o: idx for idx, o in enumerate(var_orbits)}
    vid_1 = 0
    expected_nvars = len(var_orbits) - 1

    if int(prob["num_vars"]) != expected_nvars:
        raise AssertionError(f"num_vars mismatch: got {prob['num_vars']}, expected {expected_nvars}")
    if _q(prob["obj_offset"]) != Fraction(1, 1) or _q(prob["obj_scale"]) != Fraction(1, 1):
        raise AssertionError("obj_offset / obj_scale mismatch for X(omega_1)=1 conditioning")
    if prob.get("linear_eqs"):
        raise AssertionError("Unexpected linear_eqs in B_{q,3}^+ problem")
    for vinfo in prob["vars"]:
        if not vinfo["nonnegative"] or vinfo.get("upper_bound") is not None:
            raise AssertionError(f"Unexpected variable bounds in {vinfo}")

    expected_obj = {orb_to_vid[("2", t)] - 1: Fraction(math.comb(n, t) * ((q - 1) ** t), 1) for t in d_list}
    got_obj = {int(k): _q(v) for k, v in prob["objective"].items() if _q(v) != 0}
    if got_obj != expected_obj:
        raise AssertionError("Objective vector mismatch against combinatorial (q, n, d) formula")

    # Rebuild all combinatorial cutting planes on Y, then condition `Y(omega_1) = 1`:
    seen_cut_sigs: set[tuple[tuple[tuple[int, int], ...], int]] = set()
    raw_cuts: list[tuple[dict[int, int], int]] = []

    def _add_cut(coeffs: dict[int, int], rhs: int = 0) -> None:
        clean = {vid: val for vid, val in coeffs.items() if val != 0}
        if not clean:
            return
        if rhs == 0:
            g = 0
            for val in clean.values():
                g = math.gcd(g, abs(val))
            if g > 1:
                clean = {vid: val // g for vid, val in clean.items()}
        sig = (tuple(sorted(clean.items())), rhs)
        if sig not in seen_cut_sigs:
            seen_cut_sigs.add(sig)
            raw_cuts.append((clean, rhs))

    for k in range(1, n + 1):
        c_kr: dict[int, int] = {vid_1: -(((q - 1) ** k) * math.comb(n, k))}
        for t in d_list:
            kv = _krawtchouk_qary_int(q, n, k, t)
            if kv != 0:
                c_kr[orb_to_vid[("2", t)]] = -kv * math.comb(n, t) * ((q - 1) ** t)
        _add_cut(c_kr, 0)

    for t in d_list:
        ub_2 = _mixed_fiber_ub_int(_canon_mixed_blocks(((n, (n - t,), t, q - 1),)), d, depth=2)
        lhs_2 = math.comb(n, t) * ((q - 1) ** t)
        _add_cut({orb_to_vid[("2", t)]: lhs_2, vid_1: -ub_2}, 0)

    for z in range(0, min(8, n) + 1):
        for s in range(0, min(8 - z, n - z) + 1):
            if z == 0 and s == 0:
                continue
            ub_sub = _qary_fp_ub_int(q, n - z - s, d)
            cap_other = ub_sub - (1 if s == 0 else 0)
            rhs_coeff = math.comb(n, z) * math.comb(n - z, s) * ((q - 1) ** s) * cap_other
            c_sub: dict[int, int] = {vid_1: -rhs_coeff}
            active_terms = 0
            for t in d_list:
                if s <= t <= n - z:
                    w_t = math.comb(n - t, z) * math.comb(t, s) * math.comb(n, t) * ((q - 1) ** t)
                    if w_t > 0:
                        c_sub[orb_to_vid[("2", t)]] = w_t
                        active_terms += 1
            if active_terms >= 2 or (active_terms == 1 and cap_other == 0):
                _add_cut(c_sub, 0)

    best_f3: dict[tuple[int, int], tuple[int, int]] = {}
    fallback_f3: dict[int, tuple[int, int, int]] = {}
    seen_cliques: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
    for t in d_list:
        nb = n - t
        vid_2t = orb_to_vid[("2", t)]
        fibs_t = t_single_fibers[t]
        for a0, a1, a2, b0 in fibs_t:
            orb3 = ("3", _canon_orb3(b0, nb - b0, a0, a1, a2))
            vid_3 = orb_to_vid[orb3]
            lhs_3 = (
                math.comb(t, a0)
                * math.comb(t - a0, a1)
                * ((q - 2) ** a2)
                * math.comb(nb, b0)
                * ((q - 1) ** (nb - b0))
            )
            blocks_3 = _canon_mixed_blocks(((t, (a0, a1), a2, q - 2), (nb, (b0,), nb - b0, q - 1)))
            ub_3 = _mixed_fiber_ub_int(blocks_3, d, depth=2)
            g3 = math.gcd(lhs_3, ub_3)
            l3_r, u3_r = lhs_3 // g3, ub_3 // g3
            if vid_3 not in fallback_f3 or u3_r * fallback_f3[vid_3][1] < fallback_f3[vid_3][2] * l3_r:
                fallback_f3[vid_3] = (vid_2t, l3_r, u3_r)
            if ub_3 < lhs_3:
                prev = best_f3.get((vid_3, vid_2t))
                if prev is None or u3_r * prev[0] < prev[1] * l3_r:
                    best_f3[(vid_3, vid_2t)] = (l3_r, u3_r)

        if len(fibs_t) >= 2:

            def _max_dist_pair(u: tuple[int, int, int, int], v: tuple[int, int, int, int]) -> int:
                ua0, ua1, ua2, ub0 = u
                va0, va1, va2, vb0 = v
                min_ag_b = max(0, ub0 + vb0 - nb)
                if q == 3:
                    min_ag_a = max(0, ua0 + va0 - t, ua1 + va1 - t, ua2 + va2 - t)
                else:
                    min_ag_a = max(0, ua0 + va0 - t, ua1 + va1 - t)
                return n - (min_ag_a + min_ag_b)

            unit_fibs = [u for u in fibs_t if _max_dist_pair(u, u) < d]
            for su in unit_fibs:
                clq = [su]
                for ou in unit_fibs:
                    if ou != su and all(_max_dist_pair(ou, cu) < d for cu in clq):
                        clq.append(ou)
                if len(clq) >= 2:
                    c_clq: dict[int, int] = {vid_2t: -1}
                    for ca0, ca1, ca2, cb0 in clq:
                        v3 = orb_to_vid[("3", _canon_orb3(cb0, nb - cb0, ca0, ca1, ca2))]
                        mult = (
                            math.comb(t, ca0)
                            * math.comb(t - ca0, ca1)
                            * ((q - 2) ** ca2)
                            * math.comb(nb, cb0)
                            * ((q - 1) ** (nb - cb0))
                        )
                        c_clq[v3] = c_clq.get(v3, 0) + mult
                    sig = (vid_2t, tuple(sorted(c_clq.items())))
                    if sig not in seen_cliques:
                        seen_cliques.add(sig)
                        _add_cut(c_clq, 0)

    cov3 = {v3 for (v3, _) in best_f3}
    for vid_3, (vid_2t, l3_r, u3_r) in fallback_f3.items():
        if vid_3 not in cov3:
            best_f3[(vid_3, vid_2t)] = (l3_r, u3_r)
    for (vid_3, vid_2t), (l3_r, u3_r) in sorted(best_f3.items()):
        _add_cut({vid_3: l3_r, vid_2t: -u3_r}, 0)

    for o3 in sorted(orbits_3_set):
        vid_3 = orb_to_vid[o3]
        b0, (c01, c02, c12), a2 = o3[1]
        d_01 = c02 + c12 + a2
        d_02 = c01 + c12 + a2
        d_12 = c01 + c02 + a2
        seen_tri3: set[tuple[int, int]] = set()
        for da, db in ((d_01, d_02), (d_01, d_12), (d_02, d_12)):
            pair_k = (min(da, db), max(da, db))
            if pair_k in seen_tri3:
                continue
            seen_tri3.add(pair_k)
            c_t3: dict[int, int] = {vid_1: -1, vid_3: -1}
            v_a = orb_to_vid[("2", da)]
            v_b = orb_to_vid[("2", db)]
            c_t3[v_a] = c_t3.get(v_a, 0) + 1
            c_t3[v_b] = c_t3.get(v_b, 0) + 1
            _add_cut(c_t3, 0)

    expected_cuts_x1 = []
    for c_old, rhs_old in raw_cuts:
        c0_val = c_old.get(vid_1, 0)
        nc = {vid - 1: Fraction(cv, 1) for vid, cv in c_old.items() if vid > 0 and cv != 0}
        if nc:
            expected_cuts_x1.append((nc, Fraction(rhs_old - c0_val, 1)))

    got_cuts = [
        ({int(k): _q(v) for k, v in c["coeffs"].items() if _q(v) != 0}, _q(c["rhs"]))
        for c in prob.get("linear_cuts", [])
    ]
    if got_cuts != expected_cuts_x1:
        raise AssertionError(
            f"Linear cut specification mismatch against combinatorial (q, n, d) cuts: "
            f"got {len(got_cuts)}, expected {len(expected_cuts_x1)}"
        )

    # Rebuild all closed-form Terwilliger PSD blocks (`M_{3,{v_1}}` and homogeneous `M_{3,not v_1}`):
    valid_ijtp_m1: list[tuple[int, int, int, int, int]] = []
    valid_ijtp_m2: list[tuple[int, int, int, int, int, int | None]] = []
    for i_w in range(0, n + 1):
        for j_w in range(i_w, n + 1):
            for t_ov in range(max(0, i_w + j_w - n), i_w + 1):
                for p_eq in range(0, t_ov + 1):
                    d_ij = i_w + j_w - t_ov - p_eq
                    if 0 < d_ij < d:
                        continue
                    v_amb = vid_1 if d_ij == 0 else orb_to_vid[("2", d_ij)]
                    v_sub: int | None = None
                    if (i_w in d_set_with_0) and (j_w in d_set_with_0):
                        if i_w == 0 and j_w == 0:
                            v_sub = vid_1
                        elif i_w == 0:
                            v_sub = orb_to_vid[("2", j_w)]
                        elif j_w == 0 or d_ij == 0:
                            v_sub = orb_to_vid[("2", i_w)]
                        else:
                            v_sub = orb_to_vid.get(
                                ("3", _canon_orb3(n - i_w - j_w + t_ov, j_w - t_ov, i_w - t_ov, p_eq, t_ov - p_eq))
                            )
                    if v_sub is not None:
                        valid_ijtp_m1.append((i_w, j_w, t_ov, p_eq, v_sub))
                    if i_w >= 1 and j_w >= 1:
                        valid_ijtp_m2.append((i_w, j_w, t_ov, p_eq, v_amb, v_sub))

    expected_blocks: dict[str, tuple[int, list[dict[int, Fraction]]]] = {}
    for a_g in range(n + 1):
        for k_g in range(a_g, (n + a_g) // 2 + 1):
            rows_m1 = [i_w for i_w in range(k_g, n + a_g - k_g + 1) if i_w in d_set_with_0]
            if rows_m1:
                r_pos1 = {i_w: idx for idx, i_w in enumerate(rows_m1)}
                md1 = len(rows_m1)
                ut1: list[dict[int, int]] = [{} for _ in range(md1 * (md1 + 1) // 2)]
                for i_w, j_w, t_ov, p_eq, v_sub in valid_ijtp_m1:
                    bi, bj = r_pos1.get(i_w), r_pos1.get(j_w)
                    if bi is None or bj is None or t_ov < a_g:
                        continue
                    av = _alpha_qary_terwilliger_int(q, n, i_w, j_w, t_ov, p_eq, a_g, k_g)
                    if av != 0:
                        cidx = bj * (bj + 1) // 2 + bi
                        ut1[cidx][v_sub] = ut1[cidx].get(v_sub, 0) + av
                expected_blocks[f"D1_a{a_g}_k{k_g}"] = (
                    md1,
                    [
                        {(-1 if vid == 0 else vid - 1): Fraction(cv, 1) for vid, cv in cell.items() if cv != 0}
                        for cell in ut1
                    ],
                )

            rows_m2 = [i_w for i_w in range(max(1, k_g), n + a_g - k_g + 1)]
            if rows_m2:
                r_pos2 = {i_w: idx for idx, i_w in enumerate(rows_m2)}
                md2 = len(rows_m2)
                ut2: list[dict[int, int]] = [{} for _ in range(md2 * (md2 + 1) // 2)]
                for i_w, j_w, t_ov, p_eq, v_amb, v_sub in valid_ijtp_m2:
                    bi, bj = r_pos2.get(i_w), r_pos2.get(j_w)
                    if bi is None or bj is None or t_ov < a_g:
                        continue
                    av = _alpha_qary_terwilliger_int(q, n, i_w, j_w, t_ov, p_eq, a_g, k_g)
                    if av != 0:
                        cidx = bj * (bj + 1) // 2 + bi
                        ut2[cidx][v_amb] = ut2[cidx].get(v_amb, 0) + av
                        if v_sub is not None:
                            ut2[cidx][v_sub] = ut2[cidx].get(v_sub, 0) - av
                tag2 = "D1_comp_bordered_homog" if (a_g == 0 and k_g == 0) else f"D1_comp_a{a_g}_k{k_g}"
                expected_blocks[tag2] = (
                    md2,
                    [
                        {(-1 if vid == 0 else vid - 1): Fraction(cv, 1) for vid, cv in cell.items() if cv != 0}
                        for cell in ut2
                    ],
                )

    # Verify every PSD block in `prob["psd_blocks"]` is an exact positive-integer-GCD scaling
    # (or exact principal submatrix + positive rational scaling) of the closed-form Terwilliger block!
    for blk in prob.get("psd_blocks", []):
        tag = blk["tag"]
        if tag not in expected_blocks:
            raise AssertionError(f"Unknown PSD block tag {tag} not in closed-form Terwilliger specification")
        exp_dim, exp_ut = expected_blocks[tag]
        got_dim = int(blk["dim"])
        got_ut: list[dict[int, Fraction]] = [{} for _ in range(got_dim * (got_dim + 1) // 2)]
        for cell_idx, items in blk["cells"]:
            c_i = int(cell_idx)
            got_ut[c_i] = {int(vid_r): Fraction(int(ns), int(ds)) for vid_r, ns, ds in items if int(ns) != 0}

        if got_dim != exp_dim:
            raise AssertionError(f"PSD block {tag} dim mismatch: got {got_dim}, expected {exp_dim}")

        # Determine exact positive scaling factor `scale_q > 0` such that `exp_ut == scale_q * got_ut`:
        scale_q: Fraction | None = None
        for g_cell, e_cell in zip(got_ut, exp_ut):
            if set(g_cell.keys()) != set(e_cell.keys()):
                raise AssertionError(f"PSD block {tag} sparsity mismatch: {set(g_cell.keys())} != {set(e_cell.keys())}")
            for k_v, gv in g_cell.items():
                ev = e_cell[k_v]
                ratio = ev / gv
                if ratio <= 0:
                    raise AssertionError(f"Non-positive scaling ratio {ratio} in PSD block {tag}")
                if scale_q is None:
                    scale_q = ratio
                elif scale_q != ratio:
                    raise AssertionError(f"Inconsistent scaling in PSD block {tag}: {scale_q} != {ratio}")
        if scale_q is None:
            raise AssertionError(f"Empty PSD block {tag}")


# ---------------------------------------------------------------------------
# Part 2: Pure-Stdlib Bareiss `LDL^T` & Conic Weak-Duality Verifier
# ---------------------------------------------------------------------------


def verify_exact_ldlt_psd_stdlib(M_frac: list[list[Fraction]]) -> tuple[bool, Fraction]:
    """Pure Python stdlib zero-float fraction-free Bareiss symmetric-pivoted `LDL^T` PSD check."""
    dim = len(M_frac)
    if dim == 0:
        return True, Fraction(0, 1)
    den_lcm = 1
    for r in range(dim):
        _assert_rat(M_frac[r][r])
        if M_frac[r][r] != 0:
            den_lcm = math.lcm(den_lcm, M_frac[r][r].denominator)
        for c in range(r + 1, dim):
            _assert_rat(M_frac[r][c])
            if M_frac[r][c] != M_frac[c][r]:
                return False, Fraction(-1, 1)
            if M_frac[r][c] != 0:
                den_lcm = math.lcm(den_lcm, M_frac[r][c].denominator)

    A = [[0] * dim for _ in range(dim)]
    for r in range(dim):
        for c in range(r, dim):
            x = M_frac[r][c]
            iv = x.numerator * (den_lcm // x.denominator)
            A[r][c] = iv
            A[c][r] = iv

    prev_piv = 1
    min_piv = Fraction(A[0][0], den_lcm)
    for k in range(dim):
        piv_i = k
        piv_val = A[k][k]
        for i in range(k + 1, dim):
            if A[i][i] > piv_val:
                piv_val = A[i][i]
                piv_i = i
        if piv_val < 0:
            return False, Fraction(piv_val, den_lcm * prev_piv)
        if piv_i != k:
            A[k], A[piv_i] = A[piv_i], A[k]
            for row in A:
                row[k], row[piv_i] = row[piv_i], row[k]
        if piv_val == 0:
            for i in range(k, dim):
                for j in range(k, dim):
                    if A[i][j] != 0:
                        return False, Fraction(-1, 1)
            return True, Fraction(0, 1)
        dk = Fraction(piv_val, den_lcm * prev_piv)
        if k == 0 or dk < min_piv:
            min_piv = dk
        row_k = A[k]
        for i in range(k + 1, dim):
            row_i = A[i]
            mik = row_i[k]
            if prev_piv == 1:
                for j in range(i, dim):
                    val = piv_val * row_i[j] - mik * row_k[j]
                    row_i[j] = val
                    A[j][i] = val
            else:
                for j in range(i, dim):
                    num = piv_val * row_i[j] - mik * row_k[j]
                    val, rem = divmod(num, prev_piv)
                    if rem != 0:
                        raise AssertionError("Bareiss exact division invariant violated")
                    row_i[j] = val
                    A[j][i] = val
        prev_piv = piv_val
    return True, min_piv


def verify_conic_dual_v1(cert: dict[str, Any]) -> dict[str, Any]:
    prob = cert["problem"]
    if prob.get("schema") != "exactsdp.problem.v1":
        raise ValueError(f"Unexpected problem schema: {prob.get('schema')}")

    n_vars = int(prob["num_vars"])
    obj_scale = _q(prob["obj_scale"])
    obj_offset = _q(prob["obj_offset"])
    objective = {int(k): _q(v) for k, v in prob["objective"].items()}
    vars_info = prob["vars"]
    cuts_info = prob.get("linear_cuts", [])
    eqs_info = prob.get("linear_eqs", [])
    blocks_info = prob.get("psd_blocks", [])

    lam_obj = _q(cert["lam_obj"])
    if lam_obj <= 0:
        raise AssertionError(f"lam_obj must be strictly positive, got {lam_obj}")

    dual_const = Fraction(0, 1)
    r_vec = [Fraction(0, 1) for _ in range(n_vars)]

    psd_checked = 0
    for s_entry in cert.get("S_blocks_nonzero", []):
        k_idx = int(s_entry["idx"])
        blk = blocks_info[k_idx]
        dim = int(blk["dim"])
        if int(s_entry["dim"]) != dim:
            raise AssertionError(f"Block {k_idx} dim mismatch")
        ut = s_entry["upper_tri"]
        if len(ut) != (dim * (dim + 1)) // 2:
            raise AssertionError(f"Block {k_idx} upper_tri length mismatch")

        M_f = [[Fraction(0, 1) for _ in range(dim)] for _ in range(dim)]
        ie = 0
        for col in range(dim):
            for row in range(col + 1):
                qv = _q(ut[ie])
                ie += 1
                M_f[row][col] = qv
                M_f[col][row] = qv

        ok_psd, min_piv = verify_exact_ldlt_psd_stdlib(M_f)
        if not ok_psd:
            raise AssertionError(f"Block {k_idx} ({blk['tag']}) FAILED exact rational LDL^T: min_piv={min_piv}")
        psd_checked += 1

        for cell_idx, items in blk["cells"]:
            c_idx = int(cell_idx)
            col = (math.isqrt(8 * c_idx + 1) - 1) // 2
            row = c_idx - (col * (col + 1)) // 2
            s_rc = M_f[row][col]
            if s_rc == 0:
                continue
            mult_sym = s_rc if row == col else (2 * s_rc)
            for vid_raw, ns, ds in items:
                vid = int(vid_raw)
                coeff = Fraction(int(ns), int(ds))
                if vid == -1:
                    dual_const += mult_sym * coeff
                else:
                    r_vec[vid] += mult_sym * coeff

    cuts_checked = 0
    for y_entry in cert.get("y_cuts_nonzero", []):
        j = int(y_entry["idx"])
        yj = _q(y_entry["q"])
        if yj < 0:
            raise AssertionError(f"Negative cut multiplier y[{j}] = {yj}")
        cut = cuts_info[j]
        dual_const += yj * _q(cut["rhs"])
        for k_s, pair_v in cut["coeffs"].items():
            r_vec[int(k_s)] -= yj * _q(pair_v)
        cuts_checked += 1

    for m_entry in cert.get("mu_eqs_nonzero", []):
        i = int(m_entry["idx"])
        mui = _q(m_entry["q"])
        eq = eqs_info[i]
        dual_const += mui * _q(eq["rhs"])
        for k_s, pair_v in eq["coeffs"].items():
            r_vec[int(k_s)] -= mui * _q(pair_v)

    for u_entry in cert.get("y_var_ub_nonzero", []):
        vid = int(u_entry["vid"])
        yu = _q(u_entry["q"])
        if yu < 0:
            raise AssertionError(f"Negative variable upper-bound multiplier at vid={vid}")
        ub_pair = vars_info[vid].get("upper_bound")
        if ub_pair is None:
            raise AssertionError(f"Variable {vid} has no upper_bound")
        dual_const += yu * _q(ub_pair)
        r_vec[vid] -= yu

    for vid in range(n_vars):
        c_v = objective.get(vid, Fraction(0, 1))
        defect = r_vec[vid] + lam_obj * c_v
        if vars_info[vid]["nonnegative"]:
            if defect > 0:
                raise AssertionError(f"Positive dual defect on x_{vid}: {defect}")
        else:
            if defect != 0:
                raise AssertionError(f"Nonzero dual defect on free var x_{vid}: {defect}")

    proved_q = obj_offset + (obj_scale * dual_const) / lam_obj
    claimed_q = _q(cert["exact_rational_bound"])
    if proved_q != claimed_q:
        raise AssertionError(f"Exact rational bound mismatch: {proved_q} != {claimed_q}")

    floor_int = proved_q.numerator // proved_q.denominator
    if int(cert["proved_integer_floor"]) != floor_int:
        raise AssertionError("proved_integer_floor mismatch")

    return {
        "verified": True,
        "problem_name": prob["name"],
        "exact_bound": proved_q,
        "proved_integer_floor": floor_int,
        "psd_blocks_verified": psd_checked,
        "cuts_verified": cuts_checked,
    }


def main() -> None:
    ledger = json.loads((ROOT / "verified_qary_records.json").read_text(encoding="utf-8"))
    prim = ledger["primitive_upper_records"]
    tot_psd = 0
    tot_cuts = 0
    print(
        f"Verifying {len(prim)} primitive nonbinary code certificates (combinatorial spec + exact Q Bareiss LDL^T)...",
        flush=True,
    )
    for rec in prim:
        cpath = ROOT / rec["certificate_file"]
        cert = json.loads(lzma.decompress(cpath.read_bytes()).decode("utf-8"))
        verify_b3plus_problem_spec_stdlib(int(rec["q"]), int(rec["n"]), int(rec["d"]), cert["problem"])
        rep = verify_conic_dual_v1(cert)
        assert rep["verified"] is True
        assert rep["proved_integer_floor"] == rec["new_ub"]
        assert rep["proved_integer_floor"] < rec["prev_closed_ub"]
        tot_psd += rep["psd_blocks_verified"]
        tot_cuts += rep["cuts_verified"]
        print(
            f"  [PASS SPEC+Q] A_{rec['q']}({rec['n']:2d},{rec['d']:2d}) <= {rep['proved_integer_floor']:7d} "
            f"(was {rec['prev_closed_ub']:7d}, diff={rec['improvement']:+d}, "
            f"PSD={rep['psd_blocks_verified']:3d}, cuts={rep['cuts_verified']:4d})",
            flush=True,
        )
    print(
        f"\nALL {len(prim)} CERTIFICATES VERIFIED END-TO-END FROM (q, n, d) IN EXACT Q "
        f"({tot_psd} PSD blocks, {tot_cuts} cuts, ZERO floats).",
        flush=True,
    )


if __name__ == "__main__":
    main()
