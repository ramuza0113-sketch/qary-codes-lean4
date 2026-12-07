"""Stage A Sweep: Parallel Full-CPU Sweep of `GST` vs `B3+` across all 89 open `A_q(n, d)` cells."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_k] = "2"
os.environ["EXACTSDP_GPU_SLEEP_RATIO"] = "0.0"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exactsdp"))


def eval_cell_b3(task: dict) -> dict:
    from exactsdp import solve_clarabel
    from exactsdp.domains.qary_codes import build_qary_code_sdp

    q, n, d = task["q"], task["n"], task["d"]
    t0 = time.perf_counter()
    p_gst = build_qary_code_sdp(q, n, d, level="GST", conditioned_x1=True)
    s_gst = solve_clarabel(p_gst, tol=1e-10)
    p_b3p_x1 = build_qary_code_sdp(q, n, d, level="B3+", conditioned_x1=True)
    s_b3p_x1 = solve_clarabel(p_b3p_x1, tol=1e-10)
    p_b3p_y = build_qary_code_sdp(q, n, d, level="B3+", conditioned_x1=False)
    s_b3p_y = solve_clarabel(p_b3p_y, tol=1e-10)
    dt = time.perf_counter() - t0

    def _safe_dual(s) -> float:
        return s.dual_obj if ("Solved" in s.status and math.isfinite(s.dual_obj) and abs(s.primal_obj - s.dual_obj) < 1e-2) else float("inf")

    best_b3p = min(_safe_dual(s_b3p_x1), _safe_dual(s_b3p_y))
    best_mode = "X1" if _safe_dual(s_b3p_x1) <= _safe_dual(s_b3p_y) else "Y"
    gst_v = _safe_dual(s_gst)
    return {
        **task,
        "gst_val": gst_v,
        "gst_floor": int(math.floor(gst_v + 1e-6)) if math.isfinite(gst_v) else 10**9,
        "gst_status": s_gst.status,
        "b3p_val": best_b3p,
        "b3p_floor": int(math.floor(best_b3p + 1e-6)) if math.isfinite(best_b3p) else 10**9,
        "b3p_mode": best_mode,
        "b3p_x1_val": s_b3p_x1.dual_obj,
        "b3p_y_val": s_b3p_y.dual_obj,
        "b3p_status": s_b3p_x1.status if best_mode == "X1" else s_b3p_y.status,
        "num_vars_b3": len(p_b3p_y.vars),
        "elapsed_s": dt,
    }


def main() -> None:
    data = json.loads((ROOT / "brouwer_qary_live.json").read_text(encoding="utf-8"))
    tasks = []
    for q_str in ("3", "4", "5"):
        for c in data[q_str]:
            if c["lb"] < c["closed_ub"]:
                tasks.append(c)

    workers = max(2, min(12, (os.cpu_count() or 12) // 2))
    print(f"Launching GST vs B3+ sweep on {len(tasks)} open cells with {workers} parallel workers...", flush=True)
    results = []
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(eval_cell_b3, t): t for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            tag = ""
            if res["b3p_floor"] < res["closed_ub"]:
                tag = f" *** NEW RECORD BY B3+ ALONE: {res['b3p_floor']} < {res['closed_ub']}! ***"
            elif res["b3p_floor"] < res["gst_floor"]:
                tag = f" [beats GST: {res['b3p_floor']} < {res['gst_floor']}]"
            print(
                f"  A_{res['q']}({res['n']:2d},{res['d']:2d}) [{res['lb']:7d}..{res['closed_ub']:7d}] ({res['closed_reason']:12s}): "
                f"GST={res['gst_val']:11.3f} ({res['gst_floor']:7d}) | B3+={res['b3p_val']:11.3f} ({res['b3p_floor']:7d}) "
                f"[{res['elapsed_s']:.2f}s]{tag}",
                flush=True,
            )

    results.sort(key=lambda r: (r["q"], r["n"], r["d"]))
    out_path = ROOT / "results_stageA_b3plus.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    recs = [r for r in results if r["b3p_floor"] < r["closed_ub"]]
    print(f"\nStage A complete in {time.perf_counter() - t_all:.1f}s! B3+ alone beat Brouwer closed_ub on {len(recs)} cells!", flush=True)
    for r in recs:
        print(f"  RECORD: A_{r['q']}({r['n']},{r['d']}) <= {r['b3p_floor']} (was {r['closed_ub']}, {r['closed_reason']})", flush=True)


if __name__ == "__main__":
    main()
