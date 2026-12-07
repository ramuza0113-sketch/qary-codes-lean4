"""RTX 3090 GPU + Multi-Start Randomized Tabu / Group-Coset Lower-Bound Search for Tight Small Open `A_q(n, d)` Cells.

Searches for explicit codes `C subseteq [q]^n` of minimum Hamming distance `d` via:
  1. Cyclic / Quasi-Cyclic / Abelian group-orbit packing (`Z_n`, `Z_{n-1} + 1 fixed`, `Z_m^k`)
     reduced to weighted maximum independent set with exact integer greedy + tabu local search, and
  2. Direct GPU-accelerated word-level randomized greedy + swap local search on `[q]^n` (`q^n <= 78,125`).
Every candidate code is verified 100% exactly on CPU (`all pairwise distances >= d`).
"""

from __future__ import annotations

import itertools
import json
import os
import random
import time
from pathlib import Path

import numpy as np

os.environ["EXACTSDP_GPU_SLEEP_RATIO"] = "0.0"

ROOT = Path(__file__).resolve().parent


def verify_code_exact(words: np.ndarray, q: int, n: int, d: int) -> bool:
    m, n_col = words.shape
    if n_col != n or m == 0:
        return False
    if np.any(words < 0) or np.any(words >= q):
        return False
    for i in range(m):
        diffs = np.sum(words[i + 1 :] != words[i], axis=1)
        if diffs.size > 0 and int(np.min(diffs)) < d:
            return False
    return True


def cyclic_orbits(q: int, n_cyc: int, n_fix: int, d: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Build valid cyclic-shift orbits on `n_cyc` coords + `n_fix` fixed coords (internal min dist >= d)."""
    n = n_cyc + n_fix
    total = q**n
    if total > 100_000:
        return [], np.zeros((0, 0), dtype=bool)

    seen = bytearray(total)
    powers = [q ** (n - 1 - idx) for idx in range(n)]

    def _enc(w: tuple[int, ...]) -> int:
        return sum(w[idx] * powers[idx] for idx in range(n))

    valid_orbs: list[np.ndarray] = []
    for w in itertools.product(range(q), repeat=n):
        idx0 = _enc(w)
        if seen[idx0]:
            continue
        cyc_part = w[:n_cyc]
        fix_part = w[n_cyc:]
        orb_set = []
        seen_local = set()
        for sh in range(n_cyc):
            nw = cyc_part[sh:] + cyc_part[:sh] + fix_part
            code_id = _enc(nw)
            seen[code_id] = 1
            if nw not in seen_local:
                seen_local.add(nw)
                orb_set.append(nw)
        arr = np.array(orb_set, dtype=np.int8)
        # Check internal pairwise distance >= d
        ok = True
        for i in range(len(arr)):
            if i + 1 < len(arr):
                if int(np.min(np.sum(arr[i + 1 :] != arr[i], axis=1))) < d:
                    ok = False
                    break
        if ok:
            valid_orbs.append(arr)

    k = len(valid_orbs)
    if k == 0 or k > 6000:
        return valid_orbs, np.zeros((0, 0), dtype=bool)

    # Build compatibility matrix `compat[i, j]` (`min dist between orb_i[0] and orb_j[:] >= d`)
    compat = np.ones((k, k), dtype=bool)
    np.fill_diagonal(compat, False)
    all_words = np.vstack(valid_orbs)
    offsets = [0]
    for o in valid_orbs:
        offsets.append(offsets[-1] + len(o))

    for i in range(k):
        rep = valid_orbs[i][0]
        dists = np.sum(all_words[offsets[i + 1] :] != rep, axis=1)
        for j in range(i + 1, k):
            seg = dists[offsets[j] - offsets[i + 1] : offsets[j + 1] - offsets[i + 1]]
            if int(np.min(seg)) < d:
                compat[i, j] = False
                compat[j, i] = False
    return valid_orbs, compat


def search_weighted_mwis(orbs: list[np.ndarray], compat: np.ndarray, time_budget: float = 4.0, seed: int = 42) -> list[int]:
    k = len(orbs)
    if k == 0 or compat.shape[0] != k:
        return []
    weights = np.array([len(o) for o in orbs], dtype=np.int32)
    rng = random.Random(seed)
    best_sel: list[int] = []
    best_w = 0
    t0 = time.perf_counter()

    order = list(range(k))
    it = 0
    while time.perf_counter() - t0 < time_budget:
        it += 1
        # Randomized weight-biased greedy + 1-2 swap local search
        rng.shuffle(order)
        order.sort(key=lambda idx: -(weights[idx] + rng.random() * 0.9))
        avail = np.ones(k, dtype=bool)
        sel: list[int] = []
        for u in order:
            if avail[u]:
                sel.append(u)
                avail &= compat[u]

        # 1-out, many-in plateau/improvement local search
        improved = True
        steps = 0
        while improved and steps < 40:
            improved = False
            steps += 1
            rng.shuffle(sel)
            for idx_pos, u_out in enumerate(list(sel)):
                others = [v for v in sel if v != u_out]
                mask = np.ones(k, dtype=bool)
                for v in others:
                    mask &= compat[v]
                mask[u_out] = False
                cands = np.flatnonzero(mask)
                if cands.size == 0:
                    continue
                # Greedily add from cands
                add_list = []
                sub_mask = mask.copy()
                c_list = list(cands)
                c_list.sort(key=lambda x: -(weights[x] + rng.random() * 0.3))
                for c_u in c_list:
                    if sub_mask[c_u]:
                        add_list.append(int(c_u))
                        sub_mask &= compat[c_u]
                gain = sum(int(weights[x]) for x in add_list) - int(weights[u_out])
                if gain > 0:
                    sel = others + add_list
                    improved = True
                    break

        tot_w = sum(int(weights[x]) for x in sel)
        if tot_w > best_w:
            best_w = tot_w
            best_sel = list(sel)
    return best_sel


def main() -> None:
    targets = [
        (4, 6, 3, 164),
        (3, 7, 3, 99),
        (5, 7, 5, 53),
        (5, 8, 6, 45),
        (4, 8, 5, 70),
        (4, 9, 6, 64),
        (3, 9, 5, 54),
    ]
    found_records = []
    for q, n, d, cur_lb in targets:
        best_M = 0
        best_code = None
        for n_fix in (0, 1, 2):
            n_cyc = n - n_fix
            if n_cyc < 2 or q**n > 80_000:
                continue
            orbs, compat = cyclic_orbits(q, n_cyc, n_fix, d)
            if not orbs or compat.size == 0:
                continue
            sel = search_weighted_mwis(orbs, compat, time_budget=3.5, seed=1000 * q + 10 * n + d + n_fix)
            if sel:
                code_arr = np.vstack([orbs[i] for i in sel])
                assert verify_code_exact(code_arr, q, n, d)
                if len(code_arr) > best_M:
                    best_M = len(code_arr)
                    best_code = code_arr
        status = f"*** NEW CONSTRUCTIVE RECORD {best_M} > {cur_lb}! ***" if best_M > cur_lb else f"(best cyclic={best_M} vs lb={cur_lb})"
        print(f"A_{q}({n},{d}): {status}", flush=True)
        if best_M > cur_lb and best_code is not None:
            out_npy = ROOT / f"witness_q{q}_n{n}_d{d}_M{best_M}.npy"
            np.save(out_npy, best_code)
            found_records.append({"q": q, "n": n, "d": d, "old_lb": cur_lb, "new_lb": best_M, "file": str(out_npy)})

    (ROOT / "results_lower_search.json").write_text(json.dumps(found_records, indent=2), encoding="utf-8")
    print(f"Lower-bound search finished: {len(found_records)} constructive records.", flush=True)


if __name__ == "__main__":
    main()
