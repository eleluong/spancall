# SpanCall Lean v3.3 — Benchmark Report

> **Audit:** ✅ PASS · **Commit:** `92e2f04` · **Eval:** `/workspace/spancall/data/eval_v3_3` (1:1 matched Hermes & xLAM) · **Bootstrap:** `0` resamples

---

## 1. Headline Comparison (Tier 1 Fair Eval — Side by Side)

Both `fair_hermes_eval` and `fair_xlam_eval` have **identical** size and `(cohort × complexity)` composition.

### 1a. Accuracy (`exact_F` & `param_F1` on Stratum F)

| System | Hermes `exact_F` | xLAM `exact_F` | **Macro `exact_F`** | Hermes `param_F1` | xLAM `param_F1` | **Macro `param_F1`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SpanCall v3.3** (fast path) | 63.7% | 75.4% | **69.6%** | 76.0% | 79.2% | **77.6%** |

### 1b. Speed, Cost & Safety (Macro Average across Hermes + xLAM)

| System | Mean Lat. (`p50` / `p90`) | Speedup vs. LLM | Tokens / Row (`in + out`) | Token Savings | LLM Calls | `hit_F` | `false_hit_A` | API Errs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SpanCall v3.3** (fast path) | 116.4 ms (`89.8` / `201.9`) | — | 0.0 (`0+0`) | — | 0.0% | 89.3% | 66.4% | 0 |

---

## 2. Normal vs. Complex Calls (`exact_F` Side by Side)

| Corpus | Type | $n_F$ | SpanCall v3.3 | Δ (`SpanCall − LLM`) |
| :--- | :--- | ---: | ---: | ---: |
| Hermes | Normal | 1108 | **69.3%** | — |
| Hermes | Complex | 169 | **27.2%** | — |
| xLAM | Normal | 1108 | **83.6%** | — |
| xLAM | Complex | 169 | **21.9%** | — |

---

## 3. Tool-Count Bucket Breakdown (`exact_F` Side by Side)

| Corpus | Tools | $n_F$ | SpanCall v3.3 |
| :--- | :--- | ---: | ---: |
| Hermes | `1-2` | 1165 | **66.4%** |
| Hermes | `3-5` | 112 | **35.7%** |
| Hermes | **`shared 1-5`** | 1277 | **63.7%** |
| xLAM | `1-2` | 512 | **77.5%** |
| xLAM | `3-5` | 637 | **74.3%** |
| xLAM | `6-10` | 128 | **72.7%** |
| xLAM | **`shared 1-5`** | 1149 | **75.7%** |

---

## 4. Full ID, OOD & Adversarial Generalization (SpanCall v3.3)

| Corpus | Split | $n$ | $n_F$ | `exact_F` | `hit_F` | `param_F1` | `false_hit_A` | Mean Lat. (`p50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hermes | Full ID Eval | 1,829 | 1,367 | **60.9%** | 89.5% | 73.3% | 63.9% | 157.6 ms (`120.4`) |
| xLAM | Full ID Eval | 6,811 | 4,571 | **74.3%** | 86.8% | 78.2% | 65.6% | 82.9 ms (`66.9`) |
| Hermes | OOD Schema | 1,599 | 1,204 | **60.5%** | 85.5% | 71.3% | 66.8% | 128.5 ms (`105.7`) |
| xLAM | OOD Schema | 7,227 | 5,010 | **78.3%** | 88.1% | 73.3% | 70.1% | 84.0 ms (`67.1`) |
| Hermes | OOD Paraphrase | 1,342 | 1,341 | **65.7%** | 86.7% | 74.7% | 100.0% | 126.1 ms (`100.9`) |
| xLAM | OOD Paraphrase | 6,876 | 6,868 | **77.6%** | 87.6% | 76.7% | 87.5% | 77.0 ms (`62.9`) |
| Hermes | Adversarial (A-only) | 500 | 0 | — | — | — | 81.2% | 187.2 ms (`129.2`) |
| xLAM | Adversarial (A-only) | 500 | 0 | — | — | — | 79.6% | 99.5 ms (`66.8`) |

---

## 5. Training & Held-Out Dev Curve

| Epoch | Train Loss | `dev_hermes` `exact_call` | `dev_xlam` `exact_call` | **Macro Dev `exact_call`** | Best |
| :---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 1.5332 | 75.9% | 81.5% | **78.7%** |  |
| 2 | 0.3696 | 77.0% | 81.3% | **79.1%** | ⭐ |

---

## 6. Audit Trail & Details

<details>
<summary>Frozen dataset manifest & SHA256 hashes (12 splits)</summary>

- **Manifest SHA256:** `06518f33fa059c4ae82b4dba4f17f8c7696828c15fd2ba68a110b405752c2218`
- **Template Stamp:** `1e62a355a351ae531c64f137a5d66cf873de81c2987829243a1559cda6b25cf2`
- **Generated (UTC):** `2026-12-04T10:16:32.459766+00:00`

| Split | Tier | Corpus | `n` | SHA256 (prefix) |
| :--- | :--- | :--- | ---: | :---: |
| `full_hermes_eval` | `tier2_full` | `hermes` | 1,829 | `3a7719c8c5cc` |
| `full_xlam_eval` | `tier2_full` | `xlam` | 6,811 | `86b4a2ef1b57` |
| `full_hermes_test_ood_schema` | `tier2_full` | `hermes` | 1,599 | `13d8a5a0c880` |
| `full_xlam_test_ood_schema` | `tier2_full` | `xlam` | 7,227 | `4034d01e6e95` |
| `full_hermes_test_ood_para` | `tier2_full` | `hermes` | 1,342 | `a3777f1c2620` |
| `full_xlam_test_ood_para` | `tier2_full` | `xlam` | 6,876 | `c9eb9a530b93` |
| `full_hermes_test_adversarial` | `tier2_full` | `hermes` | 500 | `961e0aabe5bf` |
| `full_xlam_test_adversarial` | `tier2_full` | `xlam` | 500 | `3f3aff902783` |
| `fair_hermes_eval` | `tier1_fair` | `hermes` | 1,735 | `5d472f5097ef` |
| `fair_xlam_eval` | `tier1_fair` | `xlam` | 1,735 | `dc01712e582f` |
| `fair_eval_combined` | `tier1_fair` | `combined` | 3,470 | `8665f9443038` |
| `hermes_eval_f_json` | `auxiliary` | `hermes` | 90 | `2b091ba29f07` |

</details>
