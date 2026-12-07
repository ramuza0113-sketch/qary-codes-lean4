"""Targeted 4-Word `B4+({d})` Sniper Pass on Borderline & Record `A_q(n, d)` Cells.

Runs selective-anchor `B4+({d})` (`conditioned_x1=True`) in parallel on the 14 highest-leverage
cells (either existing `B3+` records or within `< 3.5` of Brouwer/GST 2006 records) and merges
any strict improvements directly into `results_stageB_4word.json`.
"""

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


def eval_sniper(spec: tuple[int, int, int, set[int]]) -> dict:
    from exactsdp import solve_clarabel
    from exactsdp.domains.qary_codes import build_qary_code_sdp

    q, n, d, tset = spec
    t0 = time.perf_counter()
    prob = build_qary_code_sdp(q, n, d, level="B4+", anchor_t_set=tset, conditioned_x1=True)
    t_build = time.perf_counter() - t0
    sol = solve_clarabel(prob, tol=1e-10, max_iter=700)
    dt = time.perf_counter() - t0
    ok = (
        "Solved" in sol.status
        and math.isfinite(sol.dual_obj)
        and math.isfinite(sol.primal_obj)
        and abs(sol.primal_obj - sol.dual_obj) <= max(5e-2, 2e-5 * abs(sol.dual_obj))
    )
    val = max(sol.primal_obj, sol.dual_obj) if ok else float("inf")
    fl = int(math.floor(val + 1e-4)) if math.isfinite(val) else 10**9
    return {
        "q": q,
        "n": n,
        "d": d,
        "tset": sorted(tset),
        "val": val,
        "floor": fl,
        "status": sol.status,
        "nvars": len(prob.vars),
        "nblks": len(prob.psd_blocks),
        "build_s": t_build,
        "total_s": dt,
    }


def main() -> None:
    sb_path = ROOT / "results_stageB_4word.json"
    rows = json.loads(sb_path.read_text(encoding="utf-8"))
    by_key = {(r["q"], r["n"], r["d"]): r for r in rows}

    targets: list[tuple[int, int, int, set[int]]] = [
        (3, 13, 8, {8}),
        (3, 14, 8, {8}),
        (3, 14, 9, {9}),
        (3, 15, 9, {9}),
        (3, 16, 9, {9}),
        (3, 16, 10, {10}),
        (3, 11, 4, {4}),
        (3, 12, 5, {5}),
        (3, 12, 4, {4}),
        (3, 13, 5, {5}),
        (4, 9, 4, {4}),
        (4, 10, 5, {5}),
    ]

    print(f"Launching 4-word B4+({{d}}) sniper pass on {len(targets)} high-leverage cells (6 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(eval_sniper, sp): sp for sp in targets}
        for fut in as_completed(futs):
            res = fut.result()
            key = (res["q"], res["n"], res["d"])
            row = by_key[key]
            lvl_tag = f"B4+_sel{res['tset']}"
            row.setdefault("runs_4word", {})[lvl_tag] = {
                "val": res["val"],
                "raw_dual": res["val"],
                "status": res["status"],
                "nvars": res["nvars"],
                "nblks": res["nblks"],
                "anchors": res["tset"],
            }
            old_best = row["best_4w_floor"]
            if res["val"] < row["best_4w_val"]:
                row["best_4w_val"] = res["val"]
                row["best_4w_floor"] = res["floor"]
                row["best_4w_level"] = lvl_tag

            note = ""
            if res["floor"] < row["closed_ub"] and old_best >= row["closed_ub"]:
                note = f" *** BRAND-NEW B4+ WORLD RECORD: {res['floor']} < {row['closed_ub']}! ***"
            elif res["floor"] < old_best:
                note = f" *** STRICT B4+ IMPROVEMENT OVER B3+: {res['floor']} < {old_best}! ***"
            print(
                f"  A_{res['q']}({res['n']:2d},{res['d']:2d}) [{lvl_tag:12s}, vars={res['nvars']:4d}, blks={res['nblks']:3d}]: "
                f"B3+={row.get('b3p_clean_floor')} -> B4+={res['val']:10.4f} (floor={res['floor']} vs closed_ub={row['closed_ub']}) "
                f"[{res['total_s']:.1f}s]{note}",
                flush=True,
            )
            sb_path.write_text(json.dumps(sorted(by_key.values(), key=lambda r: (r["q"], r["n"], r["d"])), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
