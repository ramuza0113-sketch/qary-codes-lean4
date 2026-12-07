# Conditioned Quadruple Semidefinite Hierarchies, Mixed-Alphabet Constant-Composition Cutting Planes, and Exact Rational Upper Bounds for Nonbinary Error-Correcting Codes

**Author**: Katsutoshi Hashimoto (Independent Researcher, Kyoto, Japan; ORCID: [`0009-0009-8292-5085`](https://orcid.org/0009-0009-8292-5085))  
**Zenodo Preprint DOI**: [`10.5281/zenodo.24912280`](https://doi.org/10.5281/zenodo.24912280) | **Zenodo Software & Certificates DOI (`v1.0.0`)**: [`10.5281/zenodo.24912240`](https://doi.org/10.5281/zenodo.24912240)

This repository contains the complete pure-kernel **Lean 4** (`v4.35.0`) formalization, compressed zero-floating-point rational conic-dual certificates (`certificates/*.json.xz`), standalone zero-dependency rational verifier (`verify_all_certificates.py`), and hierarchy construction scripts for nonbinary error-correcting codes $A_q(n, d)$ ($q \in \{3, 4, 5\}$).

---

## Certified New Primitive Upper Bounds on $A_q(n, d)$

Compared against Andries E. Brouwer's live tables (`ternary-1.html`, `quaternary-1.html`, `5ary-1.html`, closed beforehand under elementary shortening $A_q(n,d) \le q A_q(n-1,d)$ and puncturing $A_q(n,d) \le A_q(n-1,d-1)$), we certify **8 new primitive upper bounds** across $q = 3, 4, 5$:

| Code $A_q(n, d)$ | Known LB | Prev. UB | Prior Source | **New Certified UB** | Improvement | Exact Rational $B_{\mathbb{Q}}$ | Active PSD Blocks |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| $A_3(11, 4)$ | $1,458$ | $2,561$ | Brouwer et al. (1998) | **2,524** | $-37$ | $2524.6159$ | $84 / 84$ |
| $A_3(12, 5)$ | $729$ | $1,557$ | Gijswijt–Schrijver–Tanaka (2006) | **1,556** | $-1$ | $1556.4159$ | $98 / 98$ |
| $A_3(13, 4)$ | $13,122$ | $19,270$ | Gijswijt–Schrijver–Tanaka (2006) | **19,185** | $-85$ | $19185.3158$ | $112 / 112$ |
| $A_3(14, 5)$ | $6,561$ | $10,624$ | Gijswijt–Schrijver–Tanaka (2006) | **10,557** | $-67$ | $10557.8171$ | $128 / 128$ |
| $A_3(16, 10)$ | $54$ | $114$ | Gijswijt–Schrijver–Tanaka (2006) | **113** | $-1$ | $113.1732$ | $158 / 158$ |
| $A_4(9, 4)$ | $1,152$ | $2,314$ | Gijswijt–Schrijver–Tanaka (2006) | **2,311** | $-3$ | $2311.1617$ | $60 / 60$ |
| $A_5(11, 3)$ | $468,750$ | $1,085,053$ | Lang–Quistorff–Schneider (2007) | **1,084,344** | $-709$ | $1084344.4972$ | $84 / 84$ |
| $A_5(11, 4)$ | $78,125$ | $217,013$ | Bogdanova–Östergård (2001) | **216,183** | $-830$ | $216183.5551$ | $84 / 84$ |

---

## Independent Verification (Zero Floating-Point Arithmetic)

### 1. Standalone Python Standard-Library Specification & Rational Verifier (`0` external packages)
Reconstructs the complete conditioned $B_{q,3}^+(n, d)$ combinatorial problem specification directly from $(q, n, d)$ and verifies all **808 active PSD blocks** via fraction-free integer Bareiss symmetric-pivoted $LDL^\top$ factorization and all **9,145 active linear cuts** over `fractions.Fraction`:

```bash
python verify_all_certificates.py
```

### 2. Pure-Kernel Lean 4 Formalization (`134` audited declarations, `0 sorry`, `0 native_decide`)
Requires only `Lean 4` (`leanprover/lean4:v4.35.0`, zero external dependencies):

```bash
cd lean4
lake build
lake env lean scripts/verify_axioms.lean
```

---

## License

Released under the [MIT License](LICENSE).
