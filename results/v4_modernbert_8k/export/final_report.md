# SpanCall Lean v3.3 — Benchmark Report

> **Audit:** ✅ PASS · **Commit:** `a3201bd` · **Eval:** `/workspace/spancall/data/eval_v3_3` (1:1 matched Hermes & xLAM) · **Bootstrap:** `0` resamples

---

## 1. Headline Comparison (Tier 1 Fair Eval — Side by Side)

Both `fair_hermes_eval` and `fair_xlam_eval` have **identical** size and `(cohort × complexity)` composition.

### 1a. Accuracy (`exact_F` & `param_F1` on Stratum F)

| System | Hermes `exact_F` | xLAM `exact_F` | **Macro `exact_F`** | Hermes `param_F1` | xLAM `param_F1` | **Macro `param_F1`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SpanCall v3.3** (fast path) | 64.1% | 74.5% | **69.3%** | 76.1% | 77.9% | **77.0%** |

### 1b. Speed, Cost & Safety (Macro Average across Hermes + xLAM)

| System | Mean Lat. (`p50` / `p90`) | Speedup vs. LLM | Tokens / Row (`in + out`) | Token Savings | LLM Calls | `hit_F` | `false_hit_A` | API Errs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SpanCall v3.3** (fast path) | 112.6 ms (`79.9` / `188.0`) | — | 0.0 (`0+0`) | — | 0.0% | 89.1% | 66.2% | 0 |

---

## 2. Normal vs. Complex Calls (`exact_F` Side by Side)

| Corpus | Type | $n_F$ | SpanCall v3.3 | Δ (`SpanCall − LLM`) |
| :--- | :--- | ---: | ---: | ---: |
| Hermes | Normal | 1108 | **69.6%** | — |
| Hermes | Complex | 169 | **27.8%** | — |
| xLAM | Normal | 1108 | **81.7%** | — |
| xLAM | Complex | 169 | **27.2%** | — |

---

## 3. Tool-Count Bucket Breakdown (`exact_F` Side by Side)

| Corpus | Tools | $n_F$ | SpanCall v3.3 |
| :--- | :--- | ---: | ---: |
| Hermes | `1-2` | 1165 | **66.9%** |
| Hermes | `3-5` | 112 | **34.8%** |
| Hermes | **`shared 1-5`** | 1277 | **64.1%** |
| xLAM | `1-2` | 512 | **74.8%** |
| xLAM | `3-5` | 637 | **74.7%** |
| xLAM | `6-10` | 128 | **71.9%** |
| xLAM | **`shared 1-5`** | 1149 | **74.8%** |

---

## 4. Full ID, OOD & Adversarial Generalization (SpanCall v3.3)

| Corpus | Split | $n$ | $n_F$ | `exact_F` | `hit_F` | `param_F1` | `false_hit_A` | Mean Lat. (`p50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hermes | Full ID Eval | 1,829 | 1,367 | **61.2%** | 89.2% | 73.1% | 65.2% | 177.9 ms (`112.6`) |
| xLAM | Full ID Eval | 6,811 | 4,571 | **72.3%** | 86.5% | 76.2% | 65.0% | 88.2 ms (`66.1`) |
| Hermes | OOD Schema | 1,599 | 1,204 | **64.0%** | 89.0% | 74.5% | 67.8% | 123.9 ms (`97.7`) |
| xLAM | OOD Schema | 7,227 | 5,010 | **80.4%** | 88.8% | 75.5% | 71.3% | 88.6 ms (`66.9`) |
| Hermes | OOD Paraphrase | 1,342 | 1,341 | **66.2%** | 89.9% | 75.9% | 100.0% | 138.7 ms (`103.5`) |
| xLAM | OOD Paraphrase | 6,876 | 6,868 | **77.7%** | 87.4% | 76.2% | 87.5% | 80.4 ms (`61.6`) |
| Hermes | Adversarial (A-only) | 4,285 | 0 | — | — | — | 83.6% | 209.5 ms (`131.1`) |
| xLAM | Adversarial (A-only) | 5,000 | 0 | — | — | — | 78.5% | 99.2 ms (`70.6`) |

---

## 5. Training & Held-Out Dev Curve

| Epoch | Train Loss | `dev_hermes` `exact_call` | `dev_xlam` `exact_call` | **Macro Dev `exact_call`** | Best |
| :---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 2.0251 | 82.2% | 83.6% | **82.9%** |  |
| 2 | 0.4533 | 84.8% | 84.8% | **84.8%** | ⭐ |

---

## 6. Audit Trail & Details

<details>
<summary>Frozen dataset manifest & SHA256 hashes (12 splits)</summary>

- **Manifest SHA256:** `eea42a9d6d0ef78f64457919f41877e87fd7d8b5f896728a853029e29e6fef8f`
- **Template Stamp:** `f425b86191ed6bbb1eed5dcdd9b0f55b967aefd965d04b9d5552bb5153f2cc58`
- **Generated (UTC):** `2026-12-05T10:17:29.634851+00:00`

| Split | Tier | Corpus | `n` | SHA256 (prefix) |
| :--- | :--- | :--- | ---: | :---: |
| `full_hermes_eval` | `tier2_full` | `hermes` | 1,829 | `3a7719c8c5cc` |
| `full_xlam_eval` | `tier2_full` | `xlam` | 6,811 | `86b4a2ef1b57` |
| `full_hermes_test_ood_schema` | `tier2_full` | `hermes` | 1,599 | `13d8a5a0c880` |
| `full_xlam_test_ood_schema` | `tier2_full` | `xlam` | 7,227 | `4034d01e6e95` |
| `full_hermes_test_ood_para` | `tier2_full` | `hermes` | 1,342 | `a3777f1c2620` |
| `full_xlam_test_ood_para` | `tier2_full` | `xlam` | 6,876 | `c9eb9a530b93` |
| `full_hermes_test_adversarial` | `tier2_full` | `hermes` | 4,285 | `2195be3735c7` |
| `full_xlam_test_adversarial` | `tier2_full` | `xlam` | 5,000 | `52b660cf5a34` |
| `fair_hermes_eval` | `tier1_fair` | `hermes` | 1,735 | `5d472f5097ef` |
| `fair_xlam_eval` | `tier1_fair` | `xlam` | 1,735 | `dc01712e582f` |
| `fair_eval_combined` | `tier1_fair` | `combined` | 3,470 | `8665f9443038` |
| `hermes_eval_f_json` | `auxiliary` | `hermes` | 90 | `2b091ba29f07` |

</details>
