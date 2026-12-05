# SpanCall v4 ModernBERT-8K — Regression & Bug Post-Mortem

**Date:** 2026-12-05
**Affected runs:**
- Dec 2 run (`d415483`): `notebooks/spancall_v4_modernbert_8k_trained.ipynb` (`hermes_agent_traces` 20% + `hermes` + `xlam`, 2 epochs, `effective_batch_size=256`)
- Dec 4 run (`92e2f04`): `results/v4_modernbert_8k/export/final_report.md` (`hermes` + `xlam`, 2 epochs logged)
- Baseline: v3.3 (`42d53c2`), `results/v3_3/export/audit_report.md` (`hermes` + `xlam`, 3 epochs)

---

## 1. Observed Regressions

### Tier 1 Fair Eval (`exact_F` / `param_F1`)

| Split | Metric | v3.3 (`42d53c2`) | v4 Dec 2 (`d415483`) | v4 Dec 4 (`92e2f04`) | Δ (Dec 4 vs v3.3) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `fair_hermes_eval` | `exact_F` | **74.3%** | 66.2% | 63.7% | **-10.6 pp** |
| | `param_F1` | **80.4%** | 77.0% | 76.0% | -4.4 pp |
| | `hit_F` / `false_hit_A` | 87.9% / 63.8% | 90.2% / 60.3% | 90.9% / 64.2% | +3.0 / +0.4 pp |
| `fair_xlam_eval` | `exact_F` | **76.6%** | 74.5% | 75.4% | -1.2 pp |
| | `param_F1` | **79.8%** | 77.8% | 79.2% | -0.6 pp |
| **Macro Avg** | **`exact_F`** | **75.5%** | **70.3%** | **69.6%** | **-5.9 pp** |

### Training Dev Curves (`exact_call` / `span_acc`)

| Run | Epochs | `dev_hermes` `exact_call` | `dev_hermes` `span_acc` | `dev_xlam` `exact_call` | Macro Dev `exact_call` |
| :--- | :---: | ---: | ---: | ---: | ---: |
| v3.3 (`42d53c2`) | 3 | **87.6%** | **92.5%** | **87.2%** | **87.4%** |
| v4 Dec 2 (`d415483`) | 2 | 76.4% | 84.6% | 84.2% | 77.7% *(3-split)* |
| v4 Dec 4 (`92e2f04`) | 2 | 77.0% | — | 81.3% | 79.1% |

### Per-Sample Error Breakdown (`fair_hermes_eval`, Stratum F, `n=1260`)

Comparing `results/v3_3/preds_fair_hermes_eval_twostep.jsonl` vs. `results/v4_modernbert_8k/preds_fair_hermes_eval_twostep.jsonl`:
- `v3.3` right / `v4` wrong: **175** | `v4` right / `v3.3` wrong: **41** (net **-134**)
- Regression categories (out of 175):
  - `wrong_value_span`: **76** (43.4%)
  - `span_boundary_error`: **73** (41.7%)
  - `missing_keys`: **18** (10.3%)
  - `abstained` (`low_joint_margin`: 4, `schema_invalid`: 2): **6** (3.4%)
  - `mixed_value_error`: **2** (1.1%)
  - **`wrong_tool`: 0** (0.0%)

**85.1% of regressions are pure span-pointer extraction errors**, with zero tool-selection regressions (`dev_hermes` `tool_acc` = 100% in both v3.3 and v4). Removing `hermes_agent_traces` in the Dec 4 run did not resolve the drop.

---

## 2. Root Cause 1 — Accidental Activation of `layerwise_decay: 0.85` (Underfitting)

1. **Silent LLRD bug in v3.3:** In `spancall/lean/trainer.py` (`build_lean_optimizer_groups`), layer parameter names were previously constructed without the layer index:
   ```python
   full = f"{attr}.{name}"   # v3.3: never matched layers.0.*, layers.1.*, ...
   ```
   Because none of ModernBERT-large's 28 layers matched `layer_index`, **all 28 layers trained at the full `learning_rate_encoder = 3.0e-5` (effective `layerwise_decay = 1.0`)** in v3.3.

2. **Commit `76f7c44a` ("fix train issues", Dec 2) fixed the naming to `f"{attr}.{l}.{name}"`**, which suddenly activated `layerwise_decay: 0.85` from `configs/v4_modernbert_8k.yaml:65` across all 28 layers of ModernBERT-large:
   - Layer 27: $3.0 \times 10^{-5} \times 0.85^{1} = 2.55 \times 10^{-5}$
   - Layer 14: $3.0 \times 10^{-5} \times 0.85^{14} = 3.08 \times 10^{-6}$ (10× smaller)
   - Layer 0:  $3.0 \times 10^{-5} \times 0.85^{28} = 3.17 \times 10^{-7}$ (**95× smaller** — logged as `lr=3.73e-07` in v4 Cell 11)
   - Embeddings: $3.0 \times 10^{-5} \times 0.85^{29} = 2.69 \times 10^{-7}$ (**111× smaller**)

3. **Compounded by shorter training:** Both v4 runs completed only **2 epochs** (Dec 2 ran `effective_batch_size=256`, only 1,518 total optimizer steps), compared to v3.3's **3 epochs**. Lower transformer layers and embeddings barely adapted for span extraction, explaining why `span_acc` stalled ~8 pp below v3.3 even after removing `hermes_agent_traces`.

4. **Same hazard in UltraBERT-32K config:** `configs/v4_ultrabert_32k.yaml:67` also sets `layerwise_decay: 0.85` across UltraBERT-380M's 24 layers ($0.85^{24} = 0.020$, crushing layer-0 LR to `6.0e-7`).

### Recommended Fix
- Set `layerwise_decay: 1.0` (matching v3.3's effective schedule; or `0.95–0.98` at most for 24–28 layer backbones) in:
  - `configs/v4_modernbert_8k.yaml`
  - `configs/v4_ultrabert_32k.yaml`
- Keep `num_epochs: 3` and `effective_batch_size: 128` to match v3.3's optimizer step budget.

---

## 3. Root Cause 2 — `bad_boundary` 100% Abstention on Multi-Line Tool Schemas (`hermes_agent_traces_eval`)

In the Dec 2 notebook's held-out two-step eval (Cell 15), `hermes_agent_traces_eval` (`n=2000`) returned:
- `hit_rate = 0.0000`, `param_f1 = 0.0000`, `exact_payload_match = 0.0590` (= `118/2000` rows with `n_calls == 0` matched by abstaining), `wall = 10.4s`.

**Cause:** Every row failed inside `tokenize_offset_mapping` before reaching the model:
```text
SanitizeError: sanitize abstain: bad_boundary (entry string@4696:4708 straddles a token)
```

In `span_template/parser.py:237-240`:
```python
    # User utterance line — all tokens targetable (selectable).
    if not stripped.startswith("<|ctx_recent|>"):
        add(0, stripped, stripped, "utterance", True, kind="string")
        return
```
1. **Off-by-leading-whitespace bug:** `add(0, stripped, ...)` anchors `char_start` at column `0` (including leading whitespace) while using `len(stripped)`. In `hermes_agent_traces`, the `patch` tool's multi-line description includes a unified-diff example `"\n context line\n"` (1 leading space). `parser.py` emits `char_start=4696, char_end=4708` → `' context lin'`, cutting mid-token through `line` (`lin` | `e`) and triggering `SanitizeError: bad_boundary` on **100% of samples containing `patch`**. (During training with `pack_tools=6`, this also caused `429/1904` `tensorize_none` drops on `dev_hermes_agent_traces`.)
2. **Misclassified segment:** Continuation lines of multi-line tool descriptions fall through to the utterance branch and are tagged `segment="utterance", selectable=True` instead of non-selectable tool schema text.

### Recommended Fix
- **Remove agent reasoning traces (`hermes_agent_traces`) from eval as well** (matching their removal from v4 training) to avoid confusion from out-of-distribution/deprecated splits in future runs and reports.
- In `span_template/parser.py:239`, still fix the underlying bug by computing `rel = len(line) - len(line.lstrip())` instead of hardcoding `0` (and verify parity in `rust/crates/spancall-pipeline/src/template.rs`), since any multi-line tool description or utterance with leading whitespace can trigger `bad_boundary`.
- Prevent multi-line tool descriptions from falling through to the `segment="utterance", selectable=True` branch.
- Add a unit test in `span_template/test_template.py` covering leading whitespace in multi-line tool descriptions and utterances.
