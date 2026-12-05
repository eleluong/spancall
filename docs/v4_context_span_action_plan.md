# SpanCall v4 — Context-Span Regression: Findings & Action Plan

**Date:** 2026-12-05
**Companion to:** `docs/v4_modernbert_8k_regression_analysis.md`
**Scope:** What the existing post-mortem does *not* cover, plus a concrete action
plan for the dominant failure mode (context-span disambiguation, list
truncation, boundary errors). The 20% data subsample in the v4 quick-iteration
runs is intentional and is **not** treated as a bug here.

---

## 1. Method

Both versions were re-scored on the same frozen eval data (`data/eval_v3_3`,
template stamp `1e62a355…`) with `spancall.eval.toolcall.evaluator.ToolCallEvaluator`,
restricted to common `sample_id`s. Re-scored v4 numbers match
`results/v4_modernbert_8k/export/final_report.json` exactly (methodology validated).

## 2. Authoritative aggregate comparison (exact_F, stratum F)

| Split | exact_F v3.3 → v4 | Δ | hit_F v3.3 → v4 | param_F1 v3.3 → v4 |
| :--- | :--- | ---: | :--- | :--- |
| fair_hermes_eval | 0.7431 → 0.6374 | **−10.6 pp** | 0.8794 → 0.9092 (+3.0) | 0.8039 → 0.7600 |
| fair_xlam_eval | 0.7659 → 0.7541 | −1.2 pp | 0.8833 → 0.8763 | 0.7975 → 0.7917 |
| full_hermes_eval | 0.7081 → 0.6086 | −10.0 pp | 0.8727 → 0.8954 | 0.7763 → 0.7330 |
| full_xlam_eval | 0.7574 → 0.7427 | −1.5 pp | 0.8714 → 0.8676 | 0.7929 → 0.7819 |
| hermes_ood_schema | 0.7110 → 0.6055 | **−10.6 pp** | 0.8347 → 0.8555 | 0.7741 → 0.7131 |
| xlam_ood_schema | 0.7990 → 0.7828 | −1.6 pp | 0.8870 → 0.8806 | 0.7535 → 0.7325 |
| hermes_ood_para | 0.7353 → 0.6570 | −7.8 pp | 0.8337 → 0.8665 | 0.7787 → 0.7468 |
| xlam_ood_para | 0.7927 → 0.7765 | −1.6 pp | 0.8799 → 0.8759 | 0.7804 → 0.7670 |

Paradox: Hermes **hit_F rises while exact_F collapses** — v4 commits more often
but extracts wrong values (precision-at-hit dropped). Tool selection is not the
problem.

## 3. Per-example dig (new evidence beyond the post-mortem)

### 3.1 Flip counts (exact payload match, stratum F)

| Split | nF | v3.3✓→v4✗ (lost) | v4✓→v3.3✗ (gained) | net |
| :--- | ---: | ---: | ---: | ---: |
| fair_hermes_eval | 1277 | 178 | 43 | −135 (= −10.6 pp) |
| full_hermes_test_ood_schema | 1204 | 191 | 64 | −127 |
| full_hermes_test_ood_para | 1341 | 163 | 58 | −105 |
| fair_xlam_eval | 1277 | 37 | 22 | −15 |

- **170/178 fair_hermes regressions are `hit → hit`**: same tool, wrong payload.
  Only ~6 involve abstain/tool changes. Zero systematic tool-selection regression.
- Per-param categories of the committed-wrong Hermes regressions:
  wrong string span 91, string truncation 24 (`"Los Angeles"→"Los"`),
  string over-extension 20 (`"Celsius"→"Fahrenheit to Celsius"`),
  **list truncation 18** (`["chicken","broccoli"]→["chicken"]`),
  missing param 18, entity swap 8.
- xLAM losses are dominated by list truncation (11) + entity swaps (10).
- Complexity: Hermes normal −10.5 pp, complex −11.2 pp (complex exact_F only 27.2%).

### 3.2 Where the wrong spans come from (KEY NEW FINDING)

Tracing all 94 wrong-string param mismatches in fair_hermes regressions back to
the model inputs (`utterance`, `recent_context`, `tools`):

| Origin of the wrong value | Count | Share |
| :--- | ---: | ---: |
| Wrong span **within `recent_context`** (e.g. GT `"Inception"` in reply_1, v4 copies `"The Dark Knight"` from an older tool_call in reply_2) | 51 | 54.3% |
| Picks current utterance while GT value lives only in context | 27 | 28.7% |
| Wrong span within the utterance itself | 12 | 12.8% |
| **Schema-token leak** (`"tool_call"`, tool names copied into payloads) | 4 | 4.3% |

Context matters because **53.7% of Hermes F rows (490/913 with string GT params)
have GT values that exist only in `recent_context`**. This explains the
Hermes (−10 pp) vs xLAM (−1.5 pp) asymmetry: xLAM is single-turn.

Loss rate rises with input length (fair_hermes exact_F Δ by input-char quartile):
**−5.0 / −11.9 / −14.1 / −11.3 pp**; lost rows average 4.14 context entries vs
3.15 overall. Signature: long-range, multi-turn copy/disambiguation — exactly
what under-trained lower layers (accidental LLRD, see companion doc) + less
training data would degrade.

### 3.3 Other caveats not in the post-mortem

- **Dev-curve columns are different dev sets:** v3.3 `dev_hermes` n=669 /
  `dev_xlam` n=2384 vs v4 n=1239 / n=1805 (HF `v4` config re-partitioned).
  Directionally valid, but not the same rows.
- **Partial fixes already landed:** `configs/v4_modernbert_8k.yaml:65` and
  `configs/v4_ultrabert_32k.yaml:67` now read `layerwise_decay: 1.0`;
  both still have `num_epochs: 2` (post-mortem recommends 3).
- **Trainer default trap:** `spancall/lean/trainer.py:320` still defaults
  `layerwise_decay` to **0.85** when the key is absent — any config omitting it
  silently re-arms the same bug. Default to 1.0 or log effective per-layer LRs.
- **Safety is bad in BOTH versions:** `false_hit_A` ≈ 0.64 (fair) and 0.78–0.82
  (adversarial); v4 slightly worse on fair_hermes (0.638 → 0.642). Separate work
  item from this regression.
- **Adversarial comparability:** v3.3 preds cover 4,285/5,000 rows vs v4's
  500-row subsets; local `data/eval_v3_3` adversarial files differ from the
  frozen 500-row manifest. Common-id re-score: hermes 0.8230 → 0.8243,
  xlam 0.7787 → 0.7754 (flat).
- **Labeling artifact:** the v4 export says "v3.3" because
  `scripts/export_v3_3_results.py` hardcodes the system name.

---

## 4. Action plan (works within the 20% quick-iteration budget)

Goal: make the failure modes **visible and trainable even in small runs**.
Ordered by impact/effort.

### Item 1 — Fix the selectable-mask leak (removes schema-token errors by construction)

4.3% of wrong-string regressions copy literal schema text into payloads. Only
possible because multi-line tool-description continuation lines fall into the
`segment="utterance", selectable=True` branch in `span_template/parser.py:237`.

- Tag continuation lines of tool descriptions as
  `segment="tool_schema", selectable=False`.
- Fix the leading-whitespace offset: `rel = len(line) - len(line.lstrip())`
  instead of hardcoded `0` (also verify Rust parity in
  `rust/crates/spancall-pipeline/src/template.rs`).
- Add a regression test in `span_template/test_template.py` asserting no
  candidate span ever overlaps schema text.

No training needed — eliminates the error class outright.

### Item 2 — "Same-tool context distractor" augmentation (targets the 54.3% majority)

The dominant failure is picking a value from an **older tool_call/reply for the
same tool+param**. Existing `_distractor_variants()`
(`spancall/data/augment.py:227`) only injects *irrelevant* rows from a generic
pool; `_swap_variants()` (`augment.py:171`) only swaps within the utterance.
Neither supervises the context case. Add two variant types:

- **`ctx_value_distractor_f`**: prepend 1–2 synthetic `recent_context` entries
  that are prior calls of the *same GT tool* with a *different value for the
  same param* (alternate value drawn from another sample's GT for that param).
  GT stays pointed at the correct entry.
- **`ctx_swap_f`**: for rows whose GT value lives in context, swap values
  between two context entries and move the GT span accordingly (mirror of the
  utterance swap, incl. `swap_negatives` metadata for hard-negative training).

Gate behind the existing `stratum_mix` (e.g. split `swap_distractor_f: 0.10`
into utterance/context halves) so the mix budget doesn't change.

### Item 3 — Frozen "context canary" dev slice (~200 rows, seconds per epoch)

So a 20%-data quick run immediately shows whether a fix works:

- Filter `fair_hermes_eval` F rows where a GT string exists **only** in
  `recent_context` (490 candidates) + all array-param rows + the 178 regression
  `sample_id`s from this analysis; sample ~200 stratified across the three groups.
- Add as `dev_ctx_canary` in `training.eval_splits`
  (`scripts/build_v4_modernbert_8k_train_notebook.py:459`); log `exact_call`
  per epoch next to `dev_hermes`.
- Split `span_acc` by source segment (utterance vs ctx_recent) in
  `spancall/lean/eval_p1.py` — one extra counter keyed on the candidate's
  segment. That single number would have caught this regression at epoch 1.

### Item 4 — List truncation: tune the decoder gate, not the loss

Training already keeps ALL element positives
(`spancall/lean/tensorize.py:1157`, A-1) and the loss keeps gradient on every
element (`spancall/lean/loss.py:146`). Truncation happens at decode:
`select_list_choices()` (`spancall/lean/decode.py:367`) unions elements above
`top.prob * rel_threshold`; an underconfident model drops element 2.

- Instrument: for the 29 list-truncation regression ids (18 Hermes + 11 xLAM),
  dump per-element probs to see how far below the gate they fall.
- If just under the gate: lower `rel_threshold` for array params, or add a
  schema-driven floor (`minItems`, or keep extracting while next-best disjoint
  element prob > absolute τ).
- Add these ids as decode unit tests (input probs → expected full list).

### Item 5 — Boundary truncation/extension guards

- Decode-side: snap predicted char spans to word boundaries when a span ends
  mid-word (tokenizer offset mapping knows token boundaries; a span ending
  inside a multi-token word is almost always wrong). Validate against the 44
  truncation/extension regression ids and against v3.3's correct rows (zero
  false positives requirement).
- Training-side: most tied to under-trained lower layers. With
  `layerwise_decay: 1.0` already applied, re-run the 20% quick test **before**
  adding anything else — items 4–5 may shrink on their own; the Item 3 canary
  will quantify it.

### Suggested order for the next quick run

1. Parser selectable-mask fix (Item 1) — pure bug fix, no downside.
2. Canary slice + segment-split `span_acc` (Item 3) — measurement first.
3. Re-run 20% quick train with LLRD=1.0 → read canary numbers.
4. Then add context augmentations (Item 2) and decode gate changes
   (Items 4–5), measuring each against the canary to attribute gains.

---

## 5. Reproduction

All comparisons run with `.venv/bin/python` from the repo root (system python3
lacks jinja2). Pattern:

```python
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from spancall.eval.llm_parity import load_samples, lean_pred_row
from spancall.eval.toolcall.evaluator import ToolCallEvaluator

ev = ToolCallEvaluator()
samples, raw = load_samples(Path('data/eval_v3_3/fair_hermes_eval.jsonl'))
a = {r['sample_id']: lean_pred_row(r) for r in map(json.loads,
     open('results/v3_3/preds_fair_hermes_eval_twostep.jsonl'))}
b = {r['sample_id']: lean_pred_row(r) for r in map(json.loads,
     open('results/v4_modernbert_8k/preds_fair_hermes_eval_twostep.jsonl'))}
for s in samples:
    if s.sample_id in a and s.sample_id in b and s.stratum.value == 'F':
        gt = ev._first_gt(s)
        r3 = ev._score_one(s, a[s.sample_id], gt)
        r4 = ev._score_one(s, b[s.sample_id], gt)
        # r3['correct'] / r4['correct'] = exact tool+payload match
```

Note: v4 tier-2 pred files carry a `" (1)"` filename suffix; v4 adversarial
preds are 500-row subsets (compare on common ids only).
