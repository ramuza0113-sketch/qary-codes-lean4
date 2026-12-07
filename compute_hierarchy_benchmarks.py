"""Compute exact hierarchy separation benchmarks (`GST`, `B3+`, `B4+`, `LPS`, `A4+`)
and save to `hierarchy_benchmarks.json` so Table 2 in `main.tex` is 100% script-generated.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

_ncpu = str(os.cpu_count() or 16)
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_k] = _ncpu
os.environ["EXACTSDP_GPU_SLEEP_RATIO"] = "0.0"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exactsdp"))

from exactsdp import certify_conic_dual_ldlt, solve_clarabel, verify_certificate_dict
from exactsdp.domains.qary_codes import build_qary_code_sdp


def eval_exact_or_dual(q: int, n: int, d: int, lvl: str, cx1: bool) -> dict:
    prob = build_qary_code_sdp(q, n, d, level=lvl, conditioned_x1=cx1)  # type: ignore[arg-type]
    sol = solve_clarabel(prob, tol=1e-10, max_iter=700)
    try:
        cert = certify_conic_dual_ldlt(prob, sol)
        rep = verify_certificate_dict(cert)
        assert rep["verified"] is True
        eb = rep["exact_bound"]
        return {
            "val": float(eb),
            "floor": int(rep["proved_integer_floor"]),
            "certified_q": True,
            "nvars": len(prob.vars),
            "nblks": len(prob.psd_blocks),
        }
    except Exception:
        val = max(sol.primal_obj, sol.dual_obj)
        return {
            "val": float(val),
            "floor": int(math.floor(val + 1e-4)),
            "certified_q": False,
            "nvars": len(prob.vars),
            "nblks": len(prob.psd_blocks),
        }


def main() -> None:
    cells = [
        (3, 4, 3, 9, 9, ("GST", "B3+", "B4+", "LPS", "A4+")),
        (5, 6, 5, 25, 25, ("GST", "B3+", "B4+", "LPS", "A4+")),
        (3, 7, 3, 99, 111, ("GST", "B3+", "B4+", "LPS", "A4+")),
        (5, 7, 5, 57, 87, ("GST", "B3+", "B4+", "LPS", "A4+")),
    ]
    out = []
    for q, n, d, lb, best_ub, lvls in cells:
        row: dict = {"q": q, "n": n, "d": d, "lb": lb, "best_known_ub": best_ub, "levels": {}}
        for lvl in lvls:
            cx1 = lvl in ("GST", "B3+", "B4+")
            res = eval_exact_or_dual(q, n, d, lvl, cx1)
            row["levels"][lvl] = res
            print(f"A_{q}({n},{d}) [{lvl:4s}]: {res['val']:.4f} (floor={res['floor']}, Q={res['certified_q']})", flush=True)
        out.append(row)
    (ROOT / "hierarchy_benchmarks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
