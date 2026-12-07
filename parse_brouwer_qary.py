"""Parse Andries Brouwer's live q-ary code tables (q = 3, 4, 5) and compute elementary closure."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path


def qary_concavity_ub_int(q: int, n: int, d: int, max_m: int = 50000) -> int | None:
    """Exact integer Plotkin/column-convexity bound (Polak 2016 Proposition 1.1)."""
    if q * d <= (q - 1) * n:
        return None
    for M in range(2, max_m + 1):
        m = (M + q - 1) // q
        r = q * m - M
        lhs = (M * (M - 1) // 2) * (n - d)
        rhs = n * ((q - r) * (m * (m - 1) // 2) + r * ((m - 1) * (m - 2) // 2))
        if lhs < rhs:
            return M - 1
    return None


def parse_html_table(html_path: Path, q: int) -> dict[tuple[int, int], dict]:
    text = html_path.read_text(encoding="latin-1")
    table_match = re.search(r"<TABLE[^>]*>(.*?)</TABLE>", text, flags=re.S | re.I)
    assert table_match, f"No table in {html_path}"
    rows = re.findall(r"<TR>(.*?)</TR>", table_match.group(1), flags=re.S | re.I)

    d_cols: list[int] = []
    cells: dict[tuple[int, int], dict] = {}
    pending_ub: dict[int, tuple[int, int]] | None = None

    for row_html in rows:
        tds = [re.sub(r"<[^>]+>", "", td).strip() for td in re.findall(r"<TD>(.*?)</TD>", row_html, flags=re.S | re.I)]
        tds = [t for t in tds if t != "" or len(tds) > 1]
        if not tds or all(t == "" for t in tds):
            continue
        if tds[0] == "" and tds[1] == "" and len(tds) >= 3 and tds[2].isdigit():
            d_cols = [int(x) for x in tds[2:] if x.isdigit()]
            continue
        label = tds[0]
        vals = tds[2:]
        if label.isdigit():
            n_val = int(label)
            for idx, v_str in enumerate(vals):
                if idx < len(d_cols) and v_str.isdigit():
                    val = int(v_str)
                    d_val = d_cols[idx]
                    cells[(n_val, d_val)] = {"q": q, "n": n_val, "d": d_val, "lb": val, "raw_ub": val}
        elif label.endswith("ub"):
            n_val = int(label[:-2])
            pending_ub = {}
            for idx, v_str in enumerate(vals):
                if idx < len(d_cols) and v_str.isdigit():
                    pending_ub[d_cols[idx]] = (n_val, int(v_str))
        elif label.endswith("lb") and pending_ub is not None:
            n_val = int(label[:-2])
            for idx, v_str in enumerate(vals):
                if idx < len(d_cols) and d_cols[idx] in pending_ub:
                    d_val = d_cols[idx]
                    _, ub_val = pending_ub[d_val]
                    lb_val = ub_val if v_str == "=" else int(v_str)
                    cells[(n_val, d_val)] = {"q": q, "n": n_val, "d": d_val, "lb": lb_val, "raw_ub": ub_val}
            pending_ub = None

    # Parse attribution notes below the table
    after_table = text[table_match.end() :]
    paragraphs = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", p)).strip() for p in re.findall(r"<P>(.*?)</P>", after_table, flags=re.S | re.I)]
    default_src = {
        3: "BHOS1998",
        4: "BBKO2001",
        5: "BO2001",
    }[q]
    for c in cells.values():
        c["ub_source"] = default_src

    for p in paragraphs:
        src_tag = None
        if "Gijswijt" in p:
            src_tag = "GST2006"
        elif "Litjens" in p:
            src_tag = "LPS2017"
        elif "Polak" in p:
            src_tag = "Polak2016"
        elif "Lang, J. Quistorff" in p:
            src_tag = "LQS2007"
        elif "Bellini" in p:
            src_tag = "BGS2014"
        elif "Kaski" in p:
            src_tag = "KO2001"
        elif "Letourneau" in p:
            src_tag = "LH2004"
        elif "Kapralov" in p and "2026" in p:
            src_tag = "KK2026"
        elif "Kapralov" in p:
            src_tag = "Kapralov2000"
        elif "Hugh Pearse" in p:
            src_tag = "Pearse2026"
        elif "sterg" in p and "2000" in p:
            src_tag = "Ostergard2000"
        elif "sterg" in p and "1999" in p:
            src_tag = "Ostergard1999"
        if src_tag:
            # Only match upper bounds (`<=`, `\le`, `=`, or UTF-8/Mojibake <=, NOT `>=` lower bounds!)
            for m in re.finditer(rf"A\s*{q}\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*([^\dA]+?)\s*(\d+)", p):
                n_m, d_m, rel, val_m = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4))
                if ">" in rel or "≥" in rel or "\u2265" in rel:
                    continue
                if (n_m, d_m) in cells and cells[(n_m, d_m)]["raw_ub"] == val_m:
                    cells[(n_m, d_m)]["ub_source"] = src_tag

    # Close under elementary implications:
    # 1. A_q(d, d) = q, A_q(n, 1) = q^n, A_q(n, 2) = q^(n-1)
    # 2. Shortening: A_q(n, d) <= q * A_q(n - 1, d)
    # 3. Puncturing: A_q(n, d) <= A_q(n - 1, d - 1)
    # 4. Exact integer Plotkin/column-convexity bound
    for key, c in cells.items():
        c["closed_ub"] = c["raw_ub"]
        c["closed_reason"] = c["ub_source"]
        pc = qary_concavity_ub_int(q, c["n"], c["d"])
        if pc is not None and pc < c["closed_ub"]:
            c["closed_ub"] = pc
            c["closed_reason"] = f"Plotkin({pc})"

    changed = True
    while changed:
        changed = False
        for (n_val, d_val), c in sorted(cells.items()):
            # From (n-1, d)
            prev_ub = q if (n_val - 1 == d_val) else (cells[(n_val - 1, d_val)]["closed_ub"] if (n_val - 1, d_val) in cells else None)
            if prev_ub is not None and q * prev_ub < c["closed_ub"]:
                c["closed_ub"] = q * prev_ub
                c["closed_reason"] = f"{q}*A_{q}({n_val-1},{d_val})"
                changed = True
            # Puncturing (n-1, d-1)
            punc_ub = q ** (n_val - 2) if (d_val - 1 == 2) else (cells[(n_val - 1, d_val - 1)]["closed_ub"] if (n_val - 1, d_val - 1) in cells else None)
            if punc_ub is not None and punc_ub < c["closed_ub"]:
                c["closed_ub"] = punc_ub
                c["closed_reason"] = f"A_{q}({n_val-1},{d_val-1})"
                changed = True

    return cells


def main() -> None:
    root = Path(__file__).resolve().parent
    lit = root / "literature"
    files = {
        3: lit / "ternary-1.html",
        4: lit / "quaternary-1.html",
        5: lit / "5ary-1.html",
    }
    all_data: dict[str, list[dict]] = {}
    for q, fpath in files.items():
        cells = parse_html_table(fpath, q)
        open_cells = [c for c in sorted(cells.values(), key=lambda x: (x["n"], x["d"])) if c["lb"] < c["closed_ub"]]
        tightened = [c for c in cells.values() if c["closed_ub"] < c["raw_ub"]]
        print(f"=== q = {q}: total={len(cells)}, open={len(open_cells)}, elementary_tightened={len(tightened)} ===")
        for tc in tightened:
            print(f"  [TIGHTENED BY CLOSURE] A_{q}({tc['n']},{tc['d']}): raw_ub={tc['raw_ub']} ({tc['ub_source']}) -> closed_ub={tc['closed_ub']} ({tc['closed_reason']})")
        for oc in open_cells:
            print(f"  A_{q}({oc['n']:2d},{oc['d']:2d}) in [{oc['lb']:7d}, {oc['closed_ub']:7d}]  (raw={oc['raw_ub']}, src={oc['closed_reason']})")
        all_data[str(q)] = [cells[k] for k in sorted(cells)]

    out_json = root / "brouwer_qary_live.json"
    out_json.write_text(json.dumps(all_data, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
