"""RTX 3090 GPU Nonlinear Coset-Code Search (`C = union_{i=1}^M (c_i + L)`) for `A_q(n, d)` (`q in {3, 4, 5}`).

Targets open Brouwer cells whose best known lower bound is still a linear `[n, k, d]_q` code
(`|L_0| = q^k`), searching for an `[n, r, >= d]_q` subcode `L` (`r < k`) whose syndrome space
`F_q^{n - r}` admits `M > q^{k - r}` pairwise distance-`>= d` cosets!
Every candidate code is expanded to all `M * q^r` explicit words in `[q]^n` and verified
exhaustively (`min_{u != v} d_H(u, v) >= d`).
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

try:
    import cupy as cp  # type: ignore

    HAS_GPU = True
except Exception:
    cp = None
    HAS_GPU = False

ROOT = Path(__file__).resolve().parent

F4_ADD = np.array(
    [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]], dtype=np.int8
)
F4_MUL = np.array(
    [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.int8
)


def expand_linear_code(q: int, G: np.ndarray) -> np.ndarray:
    """Expand `r x n` generator matrix `G` over `F_q` into all `q^r x n` codewords."""
    r, n = G.shape
    coeffs = np.array(list(itertools.product(range(q), repeat=r)), dtype=np.int16)
    if q in (3, 5):
        return ((coeffs @ G.astype(np.int16)) % q).astype(np.int8)
    # q == 4 (`GF(4)`):
    out = np.zeros((len(coeffs), n), dtype=np.int8)
    for idx_r in range(r):
        c_col = coeffs[:, idx_r]
        for col in range(n):
            prod = F4_MUL[c_col, G[idx_r, col]]
            out[:, col] ^= prod
    return out


def min_weight_nonzero(code: np.ndarray) -> int:
    nz = np.sum(code[1:] != 0, axis=1)
    return int(np.min(nz)) if nz.size > 0 else 999


def verify_full_code_gpu_or_cpu(words: np.ndarray, q: int, n: int, d: int) -> bool:
    m, nc = words.shape
    if nc != n or m == 0:
        return False
    if np.any(words < 0) or np.any(words >= q):
        return False
    if HAS_GPU and m >= 512:
        w_gpu = cp.asarray(words, dtype=cp.int8)
        bs = 512
        for i0 in range(0, m, bs):
            i1 = min(m, i0 + bs)
            # `(bs, 1, n) != (1, m, n)` -> `(bs, m)`
            dists = cp.sum(w_gpu[i0:i1, None, :] != w_gpu[None, :, :], axis=2)
            for loc in range(i1 - i0):
                dists[loc, i0 + loc] = n + 1
            if int(cp.min(dists)) < d:
                return False
        return True
    for i in range(m - 1):
        if int(np.min(np.sum(words[i + 1 :] != words[i], axis=1))) < d:
            return False
    return True


def pack_cosets_for_generator(q: int, G_sys: np.ndarray, d: int, target_cosets: int, trials: int = 24, rng: random.Random | None = None) -> np.ndarray | None:
    """Given systematic `[I_r | P]` (`r x n`) with min dist >= d, pack cosets `(0^r | s) + L` (`s in F_q^{n-r}`)!"""
    if rng is None:
        rng = random.Random(1234)
    r, n = G_sys.shape
    m_syn = n - r
    n_syn = q**m_syn
    if n_syn > 180_000:
        return None

    L_words = expand_linear_code(q, G_sys)  # `(q^r, n)`
    if min_weight_nonzero(L_words) < d:
        return None

    # Enumerate all `q^{n-r}` coset leaders `(0^r | s)`:
    syn_tuples = np.array(list(itertools.product(range(q), repeat=m_syn)), dtype=np.int8)
    leaders = np.zeros((n_syn, n), dtype=np.int8)
    leaders[:, r:] = syn_tuples

    # Compute exact coset weight `w_min((0^r | s) + L)` for every `s in F_q^{m_syn}` on GPU!
    if HAS_GPU:
        L_g = cp.asarray(L_words, dtype=cp.int8)
        lead_g = cp.asarray(leaders, dtype=cp.int8)
        coset_wt = np.empty(n_syn, dtype=np.int8)
        bs = max(1, min(4096, 16_000_000 // max(1, len(L_words) * n)))
        for i0 in range(0, n_syn, bs):
            i1 = min(n_syn, i0 + bs)
            if q in (3, 5):
                sums = (lead_g[i0:i1, None, :] + L_g[None, :, :]) % q
            else:
                sums = lead_g[i0:i1, None, :] ^ L_g[None, :, :]
            wts = cp.min(cp.sum(sums != 0, axis=2), axis=1)
            coset_wt[i0:i1] = cp.asnumpy(wts)
    else:
        coset_wt = np.empty(n_syn, dtype=np.int8)
        for i in range(n_syn):
            if q in (3, 5):
                sums = (leaders[i] + L_words) % q
            else:
                sums = leaders[i] ^ L_words
            coset_wt[i] = int(np.min(np.sum(sums != 0, axis=1)))

    # Bad difference syndromes `B = {s != 0 : coset_wt[s] < d}`!
    # Encode syndromes as integers `0 .. n_syn - 1` in base `q`:
    powers = np.array([q ** (m_syn - 1 - j) for j in range(m_syn)], dtype=np.int32)
    valid_s = np.flatnonzero(coset_wt >= d)  # since `0` is always chosen first!
    if valid_s.size + 1 < target_cosets:
        return None

    best_sel = [0]
    for _ in range(trials):
        cand_idx = list(valid_s)
        rng.shuffle(cand_idx)
        chosen = [0]
        chosen_syn = [syn_tuples[0]]
        for idx_s in cand_idx:
            sv = syn_tuples[idx_s]
            ok = True
            for prev in chosen_syn:
                if q in (3, 5):
                    diff = (sv - prev) % q
                else:
                    diff = sv ^ prev
                d_id = int(np.dot(diff, powers))
                if coset_wt[d_id] < d:
                    ok = False
                    break
            if ok:
                chosen.append(int(idx_s))
                chosen_syn.append(sv)
        if len(chosen) > len(best_sel):
            best_sel = chosen
        if len(best_sel) >= target_cosets:
            # Build full code!
            blocks = []
            for idx_s in best_sel:
                if q in (3, 5):
                    blocks.append((leaders[idx_s] + L_words) % q)
                else:
                    blocks.append(leaders[idx_s] ^ L_words)
            return np.vstack(blocks)
    return None


def random_systematic_d_generator(q: int, n: int, r: int, d: int, rng: random.Random, max_tries: int = 400) -> np.ndarray | None:
    """Build `[I_r | P]` row-by-row ensuring minimum distance `>= d`."""
    for _ in range(max_tries):
        G = np.zeros((r, n), dtype=np.int8)
        for i in range(r):
            G[i, i] = 1
        ok_all = True
        for row_i in range(r):
            found_row = False
            for _t in range(80):
                for c in range(r, n):
                    G[row_i, c] = rng.randrange(q)
                sub_words = expand_linear_code(q, G[: row_i + 1])
                if min_weight_nonzero(sub_words) >= d:
                    found_row = True
                    break
            if not found_row:
                ok_all = False
                break
        if ok_all:
            return G
    return None


def main() -> None:
    # Open cells where `q^{n-r} <= 150,000` and `lb` is from 1998-2001:
    targets = [
        # (q, n, d, r_subcode, current_lb)
        (3, 12, 5, 4, 729),    # |L|=81, q^{n-r}=6,561, need >= 10 cosets (810 > 729)!
        (3, 12, 5, 3, 729),    # |L|=27, q^{n-r}=19,683, need >= 28 cosets (756 > 729)!
        (3, 12, 7, 2, 60),     # |L|=9,  q^{n-r}=59,049, need >= 7 cosets (63 > 60)!
        (3, 13, 7, 3, 162),    # |L|=27, q^{n-r}=59,049, need >= 7 cosets (189 > 162)!
        (3, 13, 8, 2, 54),     # |L|=9,  q^{n-r}=177,147, need >= 7 cosets (63 > 54)!
        (3, 14, 7, 4, 243),    # |L|=81, q^{n-r}=59,049, need >= 4 cosets (324 > 243)!
        (4, 8, 4, 2, 352),     # |L|=16, q^{n-r}=4,096,  need >= 23 cosets (368 > 352)!
        (4, 8, 5, 1, 76),      # |L|=4,  q^{n-r}=16,384, need >= 20 cosets (80 > 76)!
        (4, 9, 5, 2, 256),     # |L|=16, q^{n-r}=16,384, need >= 17 cosets (272 > 256)!
        (4, 9, 6, 2, 76),      # |L|=16, q^{n-r}=16,384, need >= 5 cosets (80 > 76)!
        (4, 10, 6, 3, 256),    # |L|=64, q^{n-r}=16,384, need >= 5 cosets (320 > 256)!
        (4, 10, 7, 2, 48),     # |L|=16, q^{n-r}=65,536, need >= 4 cosets (64 > 48)!
        (5, 8, 5, 2, 257),     # |L|=25, q^{n-r}=15,625, need >= 11 cosets (275 > 257)!
        (5, 8, 6, 1, 50),      # |L|=5,  q^{n-r}=78,125, need >= 11 cosets (55 > 50)!
        (5, 9, 6, 2, 166),     # |L|=25, q^{n-r}=78,125, need >= 7 cosets (175 > 166)!
        (5, 10, 6, 3, 625),    # |L|=125,q^{n-r}=78,125, need >= 6 cosets (750 > 625)!
        (5, 10, 7, 3, 125),    # |L|=125,q^{n-r}=78,125, need >= 2 cosets (250 > 125)!
    ]
    rng = random.Random(20261207)
    records = []
    print(f"Launching RTX 3090 GPU Coset Search (HAS_GPU={HAS_GPU}) on {len(targets)} targets...", flush=True)
    for q, n, d, r, cur_lb in targets:
        sz_L = q**r
        need_cosets = (cur_lb // sz_L) + 1
        t0 = time.perf_counter()
        best_found = 0
        best_code = None
        budget_s = 8.0
        while time.perf_counter() - t0 < budget_s:
            G = random_systematic_d_generator(q, n, r, d, rng, max_tries=150)
            if G is None:
                break
            res_code = pack_cosets_for_generator(q, G, d, target_cosets=need_cosets, trials=20, rng=rng)
            if res_code is not None and len(res_code) > cur_lb:
                assert verify_full_code_gpu_or_cpu(res_code, q, n, d), "Verification failed!"
                best_found = len(res_code)
                best_code = res_code
                need_cosets = (best_found // sz_L) + 1
                print(
                    f"  *** CONSTRUCTIVE WORLD RECORD: A_{q}({n},{d}) >= {best_found} (was {cur_lb}, +{best_found - cur_lb}, r={r})! ***",
                    flush=True,
                )
        if best_code is not None:
            out_f = ROOT / f"witness_coset_q{q}_n{n}_d{d}_M{best_found}.npy"
            np.save(out_f, best_code)
            records.append({"q": q, "n": n, "d": d, "old_lb": cur_lb, "new_lb": best_found, "r": r, "file": str(out_f)})
        else:
            print(f"  checked A_{q}({n:2d},{d:2d}) [r={r}, lb={cur_lb:4d}] in {time.perf_counter()-t0:.1f}s", flush=True)

    (ROOT / "results_coset_gpu.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"\nGPU Coset Search complete! Found {len(records)} new constructive lower-bound records!", flush=True)


if __name__ == "__main__":
    main()
