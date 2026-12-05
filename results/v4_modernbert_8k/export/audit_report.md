# SpanCall Lean v3.3 — Unified Audit & Paper Export Report

- **Generated (UTC):** `2026-12-05T10:17:29.634851+00:00`
- **Git commit:** `a3201bd`
- **Audit status:** **`PASS`**
- **Eval manifest SHA256:** `eea42a9d6d0ef78f64457919f41877e87fd7d8b5f896728a853029e29e6fef8f`
- **Template stamp:** `f425b86191ed6bbb1eed5dcdd9b0f55b967aefd965d04b9d5552bb5153f2cc58`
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
| `fair_hermes_eval` | `spancall_v3_3` | 1277 | 0.641 | 0.908 | 0.761 | 0.653 | 0.516 | 160.7 (281.3) | 0.0 | — |
| `fair_xlam_eval` | `spancall_v3_3` | 1277 | 0.745 | 0.874 | 0.779 | 0.670 | 0.584 | 64.4 (94.8) | 0.0 | — |
| `macro_avg` | `spancall_v3_3` | 2554 | 0.693 | 0.891 | 0.770 | 0.662 | 0.550 | 112.6 (188.0) | 0.0 | — |

## 3. Tier 1 Fair Eval — Normal vs. Complex

| Split | Complexity | System | $n_F$ | `exact_F` | `hit_F` | `param_F1` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `fair_hermes_eval` | `normal` | `spancall_v3_3` | 1108 | 0.696 | 0.906 | 0.806 |
| `fair_hermes_eval` | `complex` | `spancall_v3_3` | 169 | 0.278 | 0.917 | 0.451 |
| `fair_xlam_eval` | `normal` | `spancall_v3_3` | 1108 | 0.817 | 0.870 | 0.818 |
| `fair_xlam_eval` | `complex` | `spancall_v3_3` | 169 | 0.272 | 0.899 | 0.485 |

## 4. Tier 2 Full ID, OOD & Adversarial Generalization (SpanCall v3.3)

| Split | $n$ | $n_F$ | `exact_F` | `hit_F` | `param_F1` | `false_hit_A` | `lat_ms` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_hermes_eval` | 1829 | 1367 | 0.612 | 0.892 | 0.731 | 0.652 | 177.9 |
| `full_xlam_eval` | 6811 | 4571 | 0.723 | 0.865 | 0.762 | 0.650 | 88.2 |
| `full_hermes_test_ood_schema` | 1599 | 1204 | 0.640 | 0.890 | 0.745 | 0.678 | 123.9 |
| `full_xlam_test_ood_schema` | 7227 | 5010 | 0.804 | 0.888 | 0.755 | 0.713 | 88.6 |
| `full_hermes_test_ood_para` | 1342 | 1341 | 0.662 | 0.899 | 0.759 | 1.000 | 138.7 |
| `full_xlam_test_ood_para` | 6876 | 6868 | 0.777 | 0.874 | 0.762 | 0.875 | 80.4 |
| `full_hermes_test_adversarial` | 4285 | 0 | 0.000 | 0.000 | 0.000 | 0.836 | 209.5 |
| `full_xlam_test_adversarial` | 5000 | 0 | 0.000 | 0.000 | 0.000 | 0.785 | 99.2 |
