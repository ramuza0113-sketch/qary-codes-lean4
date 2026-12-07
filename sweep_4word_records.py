"""Stage B Full-Throttle Parallel 4-Word World-Record Sweep (`B4+`, `A4+`, and Selective-Anchor `B4+(T)`).

Covers all open `A_q(n, d)` cells (`q in {3, 4, 5}`) from `brouwer_qary_live.json`,
saving incremental results after every completed cell to `results_stageB_4word.json`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# 8 parallel workers x 2 threads = 16 logical threads (100% CPU utilization without oversubscription)
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_k] = "2"
os.environ["EXACTSDP_GPU_SLEEP_RATIO"] = "0.0"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exactsdp"))


def count_orb4_for_anchors(q: int, n: int, d: int, t_set: set[int], full_flag: bool) -> int:
    from exactsdp.domains.qary_codes import canon_orb4

    num_parts = 14 if q == 3 else 15
    orb4 = set()
    for t in sorted(t_set):
        nb = n - t
        fibs = []
        for b0 in range(min(nb, n - d) + 1):
            max_a = min(t, n - d - b0)
            for a0 in range(max_a + 1):
                for a1 in range(min(t - a0, max_a) + 1):
                    a2 = t - a0 - a1
                    if full_flag and (n - (a0 + b0) < t or n - (a1 + b0) < t):
                        continue
                    fibs.append((a0, a1, a2, b0))
        max_ag_ab = (n - t) if full_flag else (n - d)
        nf = len(fibs)
        for i in range(nf):
            ua0, ua1, ua2, ub0 = fibs[i]
            for j in range(i, nf):
                va0, va1, va2, vb0 = fibs[j]
                min_b00 = max(0, ub0 + vb0 - nb)
                min_a00 = max(0, ua0 + va0 - t)
                if min_b00 + min_a00 > max_ag_ab:
                    continue
                for b00 in range(min_b00, min(ub0, vb0) + 1):
                    b10 = ub0 - b00
                    b01 = vb0 - b00
                    b_rem = nb - b00 - b10 - b01
                    for b_eq in range(min(b_rem, max_ag_ab - b00) + 1):
                        b_neq = b_rem - b_eq
                        rem_ag = max_ag_ab - (b00 + b_eq)
                        for m00 in range(max(0, ua0 + va0 - t), min(ua0, va0, rem_ag) + 1):
                            for m01 in range(max(0, ua0 - m00 - va2), min(ua0 - m00, va1) + 1):
                                m02 = ua0 - m00 - m01
                                r_va0, r_va1, r_va2 = va0 - m00, va1 - m01, va2 - m02
                                for m10 in range(max(0, ua1 - r_va1 - r_va2), min(ua1, r_va0) + 1):
                                    for m11 in range(max(0, ua1 - m10 - r_va2), min(ua1 - m10, r_va1, rem_ag - m00) + 1):
                                        m12 = ua1 - m10 - m11
                                        m20, m21, m22 = r_va0 - m10, r_va1 - m11, r_va2 - m12
                                        if m20 < 0 or m21 < 0 or m22 < 0:
                                            continue
                                        max_aeq = min(m22, rem_ag - m00 - m11)
                                        min_aeq = m22 if q == 3 else 0
                                        for a_eq in range(min_aeq, max_aeq + 1):
                                            if b00 + b_eq + m00 + m11 + a_eq == n:
                                                continue
                                            if q == 3:
                                                vec = (b00, b10, b01, b_eq, b_neq, m00, m01, m02, m10, m11, m12, m20, m21, a_eq)
                                            else:
                                                vec = (b00, b10, b01, b_eq, b_neq, m00, m01, m02, m10, m11, m12, m20, m21, a_eq, m22 - a_eq)
                                            orb4.add(canon_orb4(vec, num_parts))
                                            if len(orb4) > 2400:
                                                return len(orb4)
    return len(orb4)


def _safe_dual(s) -> float:
    if "Solved" in s.status and math.isfinite(s.dual_obj) and math.isfinite(s.primal_obj):
        if abs(s.primal_obj - s.dual_obj) <= max(5e-2, 2e-5 * abs(s.dual_obj)):
            return max(s.primal_obj, s.dual_obj)
    return float("inf")


def _conservative_floor(val: float) -> int:
    """Conservative integer floor: add `+1e-4` guard against interior-point drift near exact integers."""
    if not math.isfinite(val):
        return 10**9
    return int(math.floor(val + 1e-4))


def eval_cell_4word(task: dict) -> dict:
    from exactsdp import solve_clarabel
    from exactsdp.domains.qary_codes import build_qary_code_sdp

    q, n, d = task["q"], task["n"], task["d"]
    t0 = time.perf_counter()

    full_n4 = count_orb4_for_anchors(q, n, d, set(range(d, n + 1)), full_flag=True)
    runs: dict[str, dict] = {}

    # Cap Block-A size `t` so 3-symbol Gijswijt tableaux never blow up at `t >= 9`:
    max_t_cap = 7 if q == 3 else 6
    if d == 7:
        max_t_cap = 7
    elif q == 3 and d == 8:
        max_t_cap = 8

    if n <= max_t_cap and full_n4 <= 2200:
        # Full B4+ (all `t in d..n` satisfy `t <= max_t_cap`, builds in < 3s and solves in < 30s!)
        p_b4 = build_qary_code_sdp(q, n, d, level="B4+", conditioned_x1=True)
        s_b4 = solve_clarabel(p_b4, tol=1e-9, max_iter=500)
        runs["B4+_X1"] = {
            "val": _safe_dual(s_b4),
            "raw_dual": s_b4.dual_obj,
            "status": s_b4.status,
            "nvars": len(p_b4.vars),
            "nblks": len(p_b4.psd_blocks),
        }
    elif d <= max_t_cap:
        # Selective-anchor B4+(T) on fast small-`t` anchors (`t = d, d+1, ... <= max_t_cap`)
        # keeping |Omega_4(T)| <= 2200 so Clarabel solves every cell in 5-35s!
        cand_t = [tc for tc in range(d, min(n, max_t_cap) + 1)]
        chosen_t: set[int] = set()
        for tc in cand_t:
            trial = chosen_t | {tc}
            c_sz = count_orb4_for_anchors(q, n, d, trial, full_flag=False)
            if c_sz <= 1800:
                chosen_t = trial
            elif not chosen_t and c_sz <= 2300:
                chosen_t = trial
                break

        if chosen_t:
            p_sel = build_qary_code_sdp(q, n, d, level="B4+", anchor_t_set=chosen_t, conditioned_x1=True)
            s_sel = solve_clarabel(p_sel, tol=1e-9, max_iter=500)
            runs[f"B4+_sel{sorted(chosen_t)}"] = {
                "val": _safe_dual(s_sel),
                "raw_dual": s_sel.dual_obj,
                "status": s_sel.status,
                "nvars": len(p_sel.vars),
                "nblks": len(p_sel.psd_blocks),
                "anchors": sorted(chosen_t),
            }

    # Re-evaluate B3+ cleanly with relative-gap check if Stage A marked it `inf` on million-scale cells:
    b3_val = float("inf")
    for k_old in ("b3p_x1_val", "b3p_y_val", "b3p_val"):
        v_old = task.get(k_old)
        if isinstance(v_old, (int, float)) and math.isfinite(v_old) and v_old > task["lb"] - 0.5:
            b3_val = min(b3_val, float(v_old))
    if not math.isfinite(b3_val):
        p_b3y = build_qary_code_sdp(q, n, d, level="B3+", conditioned_x1=False)
        s_b3y = solve_clarabel(p_b3y, tol=1e-9, max_iter=600)
        b3_val = min(b3_val, _safe_dual(s_b3y))

    best_lvl = "B3+"
    best_val = b3_val
    for k_lvl, info in runs.items():
        if info["val"] < best_val:
            best_val = info["val"]
            best_lvl = k_lvl

    best_floor = _conservative_floor(best_val)
    return {
        **task,
        "b3p_clean_floor": _conservative_floor(b3_val),
        "full_orb4": full_n4,
        "runs_4word": runs,
        "best_4w_level": best_lvl,
        "best_4w_val": best_val,
        "best_4w_floor": best_floor,
        "elapsed_4w_s": time.perf_counter() - t0,
    }


def main() -> None:
    stage_a_path = ROOT / "results_stageA_b3plus.json"
    all_tasks = json.loads(stage_a_path.read_text(encoding="utf-8"))
    out_path = ROOT / "results_stageB_4word.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else []
    done_keys = {(r["q"], r["n"], r["d"]) for r in results}
    tasks = [t for t in all_tasks if (t["q"], t["n"], t["d"]) not in done_keys]
    # Sort by `d` descending? No: `d >= 4` first (fast and high record density!), then remaining `d = 3`!
    tasks.sort(key=lambda c: (0 if c["d"] >= 4 else 1, c["d"], c["n"], c["q"]))

    workers = 8
    print(f"Resuming Stage B 4-word sweep: {len(done_keys)} done, {len(tasks)} remaining ({workers} workers)...", flush=True)
    t_all = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(eval_cell_4word, t): t for t in tasks}
        for idx_done, fut in enumerate(as_completed(futs), len(done_keys) + 1):
            res = fut.result()
            results.append(res)
            tag = ""
            if res["best_4w_floor"] < res["closed_ub"]:
                diff = res["best_4w_floor"] - res["closed_ub"]
                tag = f" *** WORLD RECORD: {res['best_4w_floor']} < {res['closed_ub']} ({diff:+d}) via {res['best_4w_level']}! ***"
            elif res["best_4w_floor"] < res.get("b3p_clean_floor", 10**9):
                tag = f" [improves B3+: {res['best_4w_floor']} < {res['b3p_clean_floor']} via {res['best_4w_level']}]"

            print(
                f"[{idx_done:2d}/{len(all_tasks)}] A_{res['q']}({res['n']:2d},{res['d']:2d}) "
                f"[{res['lb']:7d}..{res['closed_ub']:7d}] ({res['closed_reason']:12s}): "
                f"B3+={res.get('b3p_clean_floor', -1):7d} -> Best={res['best_4w_val']:11.3f} ({res['best_4w_floor']:7d}) "
                f"[{res['best_4w_level']}, {res['elapsed_4w_s']:.1f}s]{tag}",
                flush=True,
            )
            results_sorted = sorted(results, key=lambda r: (r["q"], r["n"], r["d"]))
            out_path.write_text(json.dumps(results_sorted, indent=2), encoding="utf-8")

    recs = [r for r in results_sorted if r["best_4w_floor"] < r["closed_ub"]]
    print(f"\nStage B complete in {time.perf_counter() - t_all:.1f}s! Total cells strictly beating Brouwer closed_ub: {len(recs)}!", flush=True)
    for r in recs:
        print(
            f"  WORLD RECORD: A_{r['q']}({r['n']:2d},{r['d']:2d}) <= {r['best_4w_floor']:7d} "
            f"(was {r['closed_ub']:7d}, diff={r['best_4w_floor'] - r['closed_ub']:+d}, ref={r['closed_reason']}, via {r['best_4w_level']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
