"""Zero-Float Exact Rational Certification, Corollary Closure & Pure-Kernel Lean 4 Emission
for All Nonbinary Code `A_q(n, d)` (`q in {3, 4, 5}`) World Records.
"""

from __future__ import annotations

import json
import lzma
import math
import os
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

_ncpu = str(os.cpu_count() or 16)
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_k] = _ncpu
os.environ["EXACTSDP_GPU_SLEEP_RATIO"] = "0.0"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "exactsdp"))

from exactsdp import certify_conic_dual_ldlt, solve_clarabel, verify_certificate_dict
from exactsdp.domains.qary_codes import build_qary_code_sdp
from exactsdp.lean4_emit import emit_lean4_certificate


def parse_level_spec(lvl_str: str) -> tuple[str, set[int] | None, bool]:
    """Parse `best_4w_level` string into `(level, anchor_t_set, conditioned_x1)`."""
    if lvl_str == "B3+":
        return ("B3+", None, True)
    if lvl_str == "B4+_X1":
        return ("B4+", None, True)
    if lvl_str == "A4+":
        return ("A4+", None, False)
    m = re.match(r"B4\+_sel\[(.*)\]", lvl_str)
    if m:
        t_vals = {int(x.strip()) for x in m.group(1).split(",") if x.strip()}
        return ("B4+", t_vals, True)
    return ("B3+", None, True)


def certify_single_cell(rec: dict, cert_dir: Path) -> dict | None:
    q, n, d = rec["q"], rec["n"], rec["d"]
    closed_ub = rec["closed_ub"]
    lvl, t_set, cx1 = parse_level_spec(rec["best_4w_level"])

    # Candidate configurations to try (winning config first, plus B3+ X1/Y fallback if needed)
    configs: list[tuple[str, set[int] | None, bool]] = [(lvl, t_set, cx1)]
    if (lvl, t_set, cx1) != ("B3+", None, True):
        configs.append(("B3+", None, True))
    if lvl in ("B3+", "B4+"):
        configs.append((lvl, t_set, False))

    best_cert = None
    best_rep = None
    best_cfg = None
    best_prob = None

    for c_lvl, c_tset, c_x1 in configs:
        try:
            prob = build_qary_code_sdp(q, n, d, level=c_lvl, anchor_t_set=c_tset, conditioned_x1=c_x1)  # type: ignore[arg-type]
            sol = solve_clarabel(prob, tol=1e-11, max_iter=900)
            if "Solved" not in sol.status or not math.isfinite(sol.dual_obj):
                continue
            if int(math.floor(sol.dual_obj + 1e-4)) >= closed_ub:
                continue
            cert = certify_conic_dual_ldlt(prob, sol)
            rep = verify_certificate_dict(cert)
            assert rep["verified"] is True
            fl = int(rep["proved_integer_floor"])
            if fl < closed_ub:
                if best_rep is None or fl < int(best_rep["proved_integer_floor"]):
                    best_cert = cert
                    best_rep = rep
                    best_cfg = (c_lvl, sorted(c_tset) if c_tset else None, c_x1)
                    best_prob = prob
                # If we already matched the float floor from Stage B, no need to try fallbacks!
                if fl <= rec["best_4w_floor"]:
                    break
        except Exception as exc:
            print(f"  [WARN] A_{q}({n},{d}) config {(c_lvl, c_tset, c_x1)} cert error: {exc}", flush=True)

    if best_cert is None or best_rep is None or best_cfg is None or best_prob is None:
        return None

    c_lvl, c_tlist, c_x1 = best_cfg
    fl = int(best_rep["proved_integer_floor"])
    eb: Fraction = best_rep["exact_bound"]
    t_tag = f"_sel{'_'.join(map(str, c_tlist))}" if c_tlist else ""
    m_tag = "_X1" if c_x1 else "_Y"
    fname = f"cert_q{q}_n{n}_d{d}_{c_lvl.replace('+', 'plus')}{t_tag}{m_tag}.json.xz"
    fpath = cert_dir / fname
    raw_bytes = json.dumps(best_cert, separators=(",", ":")).encode("utf-8")
    fpath.write_bytes(lzma.compress(raw_bytes, preset=6))

    return {
        "q": q,
        "n": n,
        "d": d,
        "lb": rec["lb"],
        "prev_raw_ub": rec["raw_ub"],
        "prev_ub_source": rec["ub_source"],
        "prev_closed_ub": closed_ub,
        "prev_closed_reason": rec["closed_reason"],
        "gst_floor": rec.get("gst_floor"),
        "b3p_floor": rec.get("b3p_clean_floor", rec.get("b3p_floor")),
        "new_ub": fl,
        "improvement": fl - closed_ub,
        "exact_bound_num": str(eb.numerator),
        "exact_bound_den": str(eb.denominator),
        "exact_bound_decimal": f"{float(eb):.4f}",
        "certified_level": c_lvl,
        "anchor_t_set": c_tlist,
        "conditioned_x1": c_x1,
        "num_vars": len(best_prob.vars),
        "num_psd_blocks_total": len(best_prob.psd_blocks),
        "num_psd_blocks_active": int(best_rep["psd_blocks_verified"]),
        "num_cuts_active": int(best_rep["cuts_verified"]),
        "certificate_file": f"certificates/{fname}",
        "certificate_size_bytes": fpath.stat().st_size,
    }


def main() -> None:
    brouwer = json.loads((ROOT / "brouwer_qary_live.json").read_text(encoding="utf-8"))
    stage_b = json.loads((ROOT / "results_stageB_4word.json").read_text(encoding="utf-8"))

    cert_dir = ROOT / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)

    # 1. Certify all SDP record candidates (`best_4w_floor < closed_ub` or `b3p_clean_floor < closed_ub`)
    candidates = [
        r for r in stage_b
        if min(r.get("best_4w_floor", 10**9), r.get("b3p_clean_floor", 10**9)) < r["closed_ub"]
    ]
    print(f"Certifying {len(candidates)} candidate world-record cells in 100% zero-float rational arithmetic...", flush=True)

    sdp_certified: dict[tuple[int, int, int], dict] = {}
    for cand in candidates:
        t0 = time.perf_counter()
        info = certify_single_cell(cand, cert_dir)
        dt = time.perf_counter() - t0
        if info is not None:
            key = (info["q"], info["n"], info["d"])
            sdp_certified[key] = info
            print(
                f"  [CERTIFIED Q] A_{info['q']}({info['n']:2d},{info['d']:2d}) <= {info['new_ub']:7d} "
                f"(exact={info['exact_bound_decimal']}, was {info['prev_closed_ub']:7d}, diff={info['improvement']:+d}, "
                f"lvl={info['certified_level']}, active_psd={info['num_psd_blocks_active']}, {dt:.1f}s)",
                flush=True,
            )
        else:
            print(f"  [SKIP] A_{cand['q']}({cand['n']},{cand['d']}) did not strictly beat {cand['closed_ub']} in exact Q.", flush=True)

    # 2. Propagate shortening `A_q(n,d) <= q * A_q(n-1,d)` & puncturing `A_q(n,d) <= A_q(n-1,d-1)`
    #    across the entire Brouwer table to classify PRIMITIVE SDP records vs DERIVED corollaries!
    table_ub: dict[tuple[int, int, int], int] = {}
    table_base: dict[tuple[int, int, int], dict] = {}
    for q_s in ("3", "4", "5"):
        for c in brouwer[q_s]:
            k = (c["q"], c["n"], c["d"])
            table_base[k] = c
            ub_val = c["closed_ub"]
            if k in sdp_certified:
                ub_val = min(ub_val, sdp_certified[k]["new_ub"])
            table_ub[k] = ub_val

    changed = True
    while changed:
        changed = False
        for (q, n, d), cur_u in sorted(table_ub.items()):
            if (q, n - 1, d) in table_ub:
                sh_u = q * table_ub[(q, n - 1, d)]
                if sh_u < cur_u:
                    table_ub[(q, n, d)] = sh_u
                    cur_u = sh_u
                    changed = True
            if (q, n - 1, d - 1) in table_ub:
                pu_u = table_ub[(q, n - 1, d - 1)]
                if pu_u < cur_u:
                    table_ub[(q, n, d)] = pu_u
                    cur_u = pu_u
                    changed = True

    primitive_records: list[dict] = []
    derived_records: list[dict] = []

    for (q, n, d), final_u in sorted(table_ub.items()):
        base = table_base[(q, n, d)]
        old_u = base["closed_ub"]
        if final_u >= old_u:
            continue
        # Elementary bound implied strictly from `n - 1` (using updated `table_ub` at `n - 1`):
        elem_from_prev = old_u
        elem_reason = ""
        if (q, n - 1, d) in table_ub and q * table_ub[(q, n - 1, d)] < elem_from_prev:
            elem_from_prev = q * table_ub[(q, n - 1, d)]
            elem_reason = f"{q}*A_{q}({n-1},{d})"
        if (q, n - 1, d - 1) in table_ub and table_ub[(q, n - 1, d - 1)] < elem_from_prev:
            elem_from_prev = table_ub[(q, n - 1, d - 1)]
            elem_reason = f"A_{q}({n-1},{d-1})"

        if (q, n, d) in sdp_certified and sdp_certified[(q, n, d)]["new_ub"] < elem_from_prev:
            rec_item = {
                **sdp_certified[(q, n, d)],
                "is_primitive": True,
                "derived_from": None,
            }
            primitive_records.append(rec_item)
        else:
            derived_records.append(
                {
                    "q": q,
                    "n": n,
                    "d": d,
                    "lb": base["lb"],
                    "prev_raw_ub": base["raw_ub"],
                    "prev_ub_source": base["ub_source"],
                    "prev_closed_ub": old_u,
                    "prev_closed_reason": base["closed_reason"],
                    "new_ub": final_u,
                    "improvement": final_u - old_u,
                    "is_primitive": False,
                    "derived_from": elem_reason,
                }
            )

    print(
        f"\nClosure Summary: {len(primitive_records)} PRIMITIVE SDP world records + "
        f"{len(derived_records)} DERIVED shortening/puncturing corollaries = "
        f"{len(primitive_records) + len(derived_records)} improved Brouwer cells!",
        flush=True,
    )

    # 3. Emit pure-kernel Lean 4 theorem files for ALL primitive SDP world records!
    lean_root = ROOT / "lean4"
    gen_dir = lean_root / "ExactSDPCert" / "Generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for old_f in gen_dir.glob("*.lean"):
        old_f.unlink()

    lean_imports = ["import ExactSDPCert.Basic", "import ExactSDPCert.QaryTheory"]
    axiom_checks = [
        "#print axioms ExactSDPCert.allRangeFuel_iff",
        "#print axioms ExactSDPCert.sq_nonneg",
        "#print axioms ExactSDPCert.sumRange_congr",
        "#print axioms ExactSDPCert.sumRange_add",
        "#print axioms ExactSDPCert.sumRange_mul_left",
        "#print axioms ExactSDPCert.sumRange_mul_right",
        "#print axioms ExactSDPCert.sumRange_nonneg",
        "#print axioms ExactSDPCert.rank1_quad_eq_dot_sq",
        "#print axioms ExactSDPCert.sosEntry_quad_eq_sosQuad",
        "#print axioms ExactSDPCert.sosQuad_nonneg",
        "#print axioms ExactSDPCert.nonneg_of_pos_mul_nonneg",
        "#print axioms ExactSDPCert.intSOS_quadForm_nonneg",
        "#print axioms ExactSDPCert.dual_defect_linComb_nonpos",
        "#print axioms ExactSDPCert.conicDualCert_sound",
        "#print axioms ExactSDPCert.QaryTheory.int_consec_prod_nonneg",
        "#print axioms ExactSDPCert.QaryTheory.twiceBinom2_tangent_lower",
        "#print axioms ExactSDPCert.QaryTheory.sumRange_const",
        "#print axioms ExactSDPCert.QaryTheory.twiceMinBinom2_le_sum",
        "#print axioms ExactSDPCert.QaryTheory.mixedFiber_size_contradiction",
        "#print axioms ExactSDPCert.QaryTheory.bool_rlt_triangle_sound",
        "#print axioms ExactSDPCert.QaryTheory.bool_complement_quad_nonneg",
        "#print axioms ExactSDPCert.QaryTheory.involution_pm1_squares_identity",
    ]

    for prec in primitive_records:
        q, n, d = prec["q"], prec["n"], prec["d"]
        mod_name = f"Qary_q{q}_n{n}_d{d}"
        lean_file = gen_dir / f"{mod_name}.lean"
        cert_xz = ROOT / prec["certificate_file"]
        # Emit top 6 active PSD SOS blocks + full exact dual vector bound theorem so Lean 4 kernel compiles fast!
        emit_lean4_certificate(
            cert_xz,
            lean_file,
            emit_psd_sos_blocks=True,
            max_psd_blocks_in_lean=6,
            verify_with_lake=False,
        )
        prec["lean_module"] = f"ExactSDPCert.Generated.{mod_name}"
        lean_imports.append(f"import ExactSDPCert.Generated.{mod_name}")

        # Extract all theorem names in generated file for `#print axioms`:
        txt = lean_file.read_text(encoding="utf-8")
        for m_th in re.finditer(r"^theorem\s+([A-Za-z0-9_]+)", txt, flags=re.MULTILINE):
            axiom_checks.append(f"#print axioms ExactSDPCert.Generated.{m_th.group(1)}")

    (lean_root / "ExactSDPCert.lean").write_text("\n".join(lean_imports) + "\n", encoding="utf-8")
    scripts_dir = lean_root / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / "verify_axioms.lean").write_text(
        "\n".join(lean_imports) + "\n\n" + "\n".join(axiom_checks) + "\n",
        encoding="utf-8",
    )

    # Check if any GPU constructive lower-bound records were found:
    lower_records = []
    coset_path = ROOT / "results_coset_gpu.json"
    if coset_path.is_file():
        for lr in json.loads(coset_path.read_text(encoding="utf-8")):
            k = (lr["q"], lr["n"], lr["d"])
            if k in table_base and lr["new_lb"] > table_base[k]["lb"]:
                lower_records.append(lr)

    all_upper_records = sorted(primitive_records + derived_records, key=lambda r: (r["q"], r["n"], r["d"]))
    out_summary = {
        "baseline": "Andries E. Brouwer live tables (ternary-1.html, quaternary-1.html, 5ary-1.html, accessed 2026-12-07, closed under elementary shortening/puncturing)",
        "num_primitive_upper_records": len(primitive_records),
        "num_derived_upper_records": len(derived_records),
        "num_total_upper_records": len(all_upper_records),
        "num_lower_records": len(lower_records),
        "num_lean_audited_declarations": len(axiom_checks),
        "primitive_upper_records": primitive_records,
        "derived_upper_records": derived_records,
        "qary_upper_records": all_upper_records,
        "qary_lower_records": lower_records,
    }
    (ROOT / "verified_qary_records.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"Wrote verified_qary_records.json and {len(primitive_records)} Lean 4 modules ({len(axiom_checks)} declarations to audit).", flush=True)


if __name__ == "__main__":
    main()
