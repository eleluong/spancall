# SpanCall Lean v3.3 — Unified Audit & Paper Export Report

- **Generated (UTC):** `2026-12-04T10:16:32.459766+00:00`
- **Git commit:** `92e2f04`
- **Audit status:** **`PASS`**
- **Eval manifest SHA256:** `06518f33fa059c4ae82b4dba4f17f8c7696828c15fd2ba68a110b405752c2218`
- **Template stamp:** `1e62a355a351ae531c64f137a5d66cf873de81c2987829243a1559cda6b25cf2`
- **Models evaluated:** `none`

## 1. Audit Checklist

| Check | Status | Details |
| :--- | :---: | :--- |
| Manifest SHA256 integrity | PASS | 12 splits verified |
| 100% `sample_id` coverage | PASS | 0 failure(s) across 10 files |
| LLM API error count | PASS | 0 total API error(s) |

## 2. Tier 1 Fair Eval — Headline Results

| Split | System | $n_F$ | `exact_F` | `hit_F` | `param_F1` | `false_hit_A` | `exact_all` | `lat_ms` (p90) | `tok_in` | `fallback` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fair_hermes_eval` | `spancall_v3_3` | 1277 | 0.637 | 0.909 | 0.760 | 0.642 | 0.514 | 157.8 (280.6) | 0.0 | — |
| `fair_xlam_eval` | `spancall_v3_3` | 1277 | 0.754 | 0.876 | 0.792 | 0.686 | 0.595 | 75.0 (123.2) | 0.0 | — |
| `macro_avg` | `spancall_v3_3` | 2554 | 0.696 | 0.893 | 0.776 | 0.664 | 0.554 | 116.4 (201.9) | 0.0 | — |

## 3. Tier 1 Fair Eval — Normal vs. Complex

| Split | Complexity | System | $n_F$ | `exact_F` | `hit_F` | `param_F1` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `fair_hermes_eval` | `normal` | `spancall_v3_3` | 1108 | 0.693 | 0.906 | 0.805 |
| `fair_hermes_eval` | `complex` | `spancall_v3_3` | 169 | 0.272 | 0.929 | 0.453 |
| `fair_xlam_eval` | `normal` | `spancall_v3_3` | 1108 | 0.836 | 0.874 | 0.836 |
| `fair_xlam_eval` | `complex` | `spancall_v3_3` | 169 | 0.219 | 0.893 | 0.460 |

## 4. Tier 2 Full ID, OOD & Adversarial Generalization (SpanCall v3.3)

| Split | $n$ | $n_F$ | `exact_F` | `hit_F` | `param_F1` | `false_hit_A` | `lat_ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_hermes_eval` | 1829 | 1367 | 0.609 | 0.895 | 0.733 | 0.639 | 157.6 |
| `full_xlam_eval` | 6811 | 4571 | 0.743 | 0.868 | 0.782 | 0.656 | 82.9 |
| `full_hermes_test_ood_schema` | 1599 | 1204 | 0.605 | 0.855 | 0.713 | 0.668 | 128.5 |
| `full_xlam_test_ood_schema` | 7227 | 5010 | 0.783 | 0.881 | 0.733 | 0.701 | 84.0 |
| `full_hermes_test_ood_para` | 1342 | 1341 | 0.657 | 0.867 | 0.747 | 1.000 | 126.1 |
| `full_xlam_test_ood_para` | 6876 | 6868 | 0.776 | 0.876 | 0.767 | 0.875 | 77.0 |
| `full_hermes_test_adversarial` | 500 | 0 | 0.000 | 0.000 | 0.000 | 0.812 | 187.2 |
| `full_xlam_test_adversarial` | 500 | 0 | 0.000 | 0.000 | 0.000 | 0.796 | 99.5 |
