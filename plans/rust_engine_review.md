# Rust Engine Review

Scope: `rust/crates/{spancall-model, spancall-pipeline, spancall-server}` (Candle inference port of the Python SpanCall pipeline).

## Architecture Summary

```mermaid
graph TD
    A[spancall-server: axum HTTP + Unix socket] --> B[batcher.rs WorkerHandle: dedicated OS thread]
    B --> C[spancall-pipeline RustResolver: template, tokenize, candidate masks, joint decode, cast]
    C --> D[spancall-model SpanCallEngine: encoder + heads]
    D --> E[ModernBertEncoder]
    D --> F[UltraBertEncoder]
    D --> G[ToolHead + LeanPointerHead: always F32]
```

The layering is clean: model = tensor in/out, pipeline = typed resolve request/result, server = transport. The worker-thread-per-engine design correctly isolates blocking GPU/CPU compute from tokio. Mixed-precision invariant (backbone BF16/F16, heads F32) is enforced at load via two `VarBuilder`s over the same safetensors file. Parity tests against exported PyTorch fixtures exist and auto-skip without `SPANCALL_PARITY_DIR`.

## Findings

### High

1. **`resolve_focused` is O(n²) on encode for multi-call paths** — [`resolver.rs`](../rust/crates/spancall-pipeline/src/resolver.rs:276): for each admitted call, the full Step-2 input is re-rendered and **re-encoded** from scratch. With `max_calls > 1` the encoder runs per call on nearly identical sequences. The batched `forward_step2` API exists but is unused by the resolver. Consider batching admitted calls into a single padded batch, or caching encoder output for the Step-1 sequence when contexts match.

2. **No server-side request validation / size caps** — [`api.rs`](../rust/crates/spancall-server/src/api.rs:124): `step1`/`step2`/`resolve` accept unbounded `input_ids` (seq len beyond `max_position_embeddings` will fail only inside Candle with an opaque tensor error) and unbounded batch. Malformed shapes (ragged rows) panic or error deep in tensor reshape. Add early validation: batch ≤ N, seq ≤ `max_position_embeddings`, rectangular inputs, positions in range → `400 Bad Request` instead of `500`.

3. **Exhaustive DFS joint search with weak node budget guard** — [`decode.rs`](../rust/crates/spancall-pipeline/src/decode.rs:272): `dfs` silently *returns* (truncates) when `nodes > max_nodes = 50_000`, and every completed assignment is pushed to `ranked` (memory grows with `top_k^params`). With `top_k=5` and 10+ params, worst case is 5^10 ≈ 9.7M nodes; budget hit silently drops the true best assignment with no feature flag recorded. At minimum record `budget_exhausted` in `last_refusals`/features; better, use best-first (heap) search so truncation is graceful and near-optimal.

### Medium

4. **Attention mask semantics diverge between backbones** — ModernBERT uses `[B, 1, L, L]` additive mask ([`modernbert.rs:284`](../rust/crates/spancall-model/src/modernbert.rs:284)); UltraBERT uses `[B, 1, 1, L]` key-side bias ([`ultrabert.rs:463`](../rust/crates/spancall-model/src/ultrabert.rs:463)). That matches each HF reference, but `SpanCallEncoder::forward` gives no contract for which mask layout callers must supply — currently both happen to take `[B, L]` binary, which is fine, but document it on the trait to prevent future misuse.

5. **Padding-invariance not guaranteed for heads** — [`heads.rs:185`](../rust/crates/spancall-model/src/heads.rs:185): `gather_token_embeddings` clamps out-of-range positions to `l-1` (last token, often PAD). RoPE + dense attention means PAD rows influence non-PAD hidden states only via softmax (masked, OK), but gathered *PAD-position* embeddings are garbage-but-finite. The pointer head's validity masking covers `-1` slots; engine-level `forward_step*` never validates that caller positions are non-PAD. Fine for parity fixtures; risky for the raw HTTP endpoints.

6. **`get_local_attention_mask` is O(L²) on CPU per forward, per sequence length** — [`modernbert.rs:296`](../rust/crates/spancall-model/src/modernbert.rs:296): allocates and fills `L×L` f32 in Rust loops on every call (32k context → 4 GB — wait, 32768² × 4B = 4 GB). This is a **real bug for the 32k UltraBERT config path if the same pattern is reused**; ModernBERT path is bounded by 8k (256 MB still heavy). Cache per `(L, window)` in a `OnceLock`/`HashMap`, or build a band mask on device.

7. **`-1e4` additive mask constant is unsafe in F16** — additive `-1e4` overflows f16 range (max 65504) and is catastrophic in the ModernBERT F16/Metal path? Actually `-1e4` fits f16 (≈-10000, representable) but with limited precision; combined with the `* (-1e4)` multiplication done in f64 then cast — OK. However for BF16 the constant after softmax of large logits can saturate. Verify parity at F16 on Metal explicitly, since parity test only runs F32 CPU.

8. **Error handling asymmetry** — [`resolver.rs`](../rust/crates/spancall-pipeline/src/resolver.rs:21): `PipelineError` wraps only `anyhow::Error` and is **never used**; all failures flow through `LeanResolveResult::abstain` string reasons. Step-1/step-2 errors become `abstain` rather than distinguishable `error` status — an OOM or CUDA error is indistinguishable from a model abstention in `status`. Consider a real error variant surfaced to the server as 500/503.

9. **`decode_detailed` ranked list retains full choice vectors** — every ranked entry clones `Vec<LeanValueChoice>` plus sortkeys; for large search spaces this multiplies memory. Keep only top-2 (needed for `delta`) during search via best/second tracking.

### Low / Style

10. **Timing fields leak into the domain types** — `enc_ms`/`heads_ms` in `Step1Output`/`Step2Output` mixes transport concerns with inference; fine for research, but a `Timings` side-struct would keep the model crate pure.

11. **`resolver.rs` `resolve_focused` is ~530 lines** — the list-decode branch, scalar-cast branch, and guard logic should be extracted into functions; it mirrors the Python monolith, but Rust can do better cheaply.

12. **`ultrabert.rs` dead `let _ = l;`** ([line 476](../rust/crates/spancall-model/src/ultrabert.rs:476)) — remove.

13. **`BackboneKind::from_str_lossy` defaults to ModernBert for unknown strings** — a typo'd `backbone_type` silently loads the wrong architecture class (weight-load will then fail with confusing missing-tensor errors). Prefer explicit error on unknown values.

14. **Unsafe mmap with weak safety comment** — [`engine.rs:53`](../rust/crates/spancall-model/src/engine.rs:53): the "weights immutable" invariant is a comment, not enforced. Acceptable, but note that both `VarBuilder`s mmap the same file — the heads builder casting F32 from a BF16 file triggers an upcast copy at load; verify memory behavior for large backbones.

15. **Unix-socket path in `main.rs` blocks the tokio runtime?** No — accept loop is async; but the `#[cfg(not(unix))]` bail is unreachable dead code after `#[cfg(unix)]` block without early return; it's fine but the control flow relies on the unix block looping forever. Restructure into a helper function for clarity.

## What is done well

- Faithful port of the Python semantics (two-step resolve, short-circuits, collapse guard, margin gating, list decode) with parity fixtures as the safety net.
- Consistent Metal-safety `.contiguous()` discipline in the heads.
- F32-only heads invariant matches the training export; documented and enforced structurally.
- Worker-thread isolation is the right pattern for Candle under tokio.
- Health/info endpoints expose model + device metadata — good ops hygiene.

## Extended review (pipeline crates, pass 2)

### High

E1. **Silent fallback date `2026-01-01`** — [`template.rs:50`](../rust/crates/spancall-pipeline/src/template.rs:50): `parse_date_or_default` swallows an unparseable `now` string and silently anchors all relative date resolution (`today`, `next_mon`, …) to a hardcoded date. A caller passing `now: "2026-3-14"` (non-padded) or a timestamp with a non-ISO prefix gets wrong dates with zero signal. Return an error or at least record a `now_fallback: true` feature in the resolve result.

E2. **`tokenize_legend` is O(entries × tokens)** — [`tokenizer.rs:61`](../rust/crates/spancall-pipeline/src/tokenizer.rs:61): each entry rescans the full token-offset list linearly, with a `slice_chars` + whitespace check per candidate token. With ~2000 candidate entries over an 8k-token sequence this is ~16M iterations plus substring allocations per resolve call. The `starts`/`ends` offset vectors are sorted — use `partition_point` binary search (as [`TokenIndex`](../rust/crates/spancall-pipeline/src/masks.rs:28) already does) to make it O(entries × log tokens).

### Medium

E3. **`CharIndex` re-allocated per cast** — [`cast.rs:86`](../rust/crates/spancall-pipeline/src/cast.rs:86): `extract_original` rebuilds `CharIndex::new(&output.norm.norm)` (two full scans) on every parameter cast, and `parse_rendered` builds one `CharIndex` per line. `SpanTemplateOutput` should cache the norm `CharIndex` alongside `norm2orig`.

E4. **`unflatten_args` silently drops values on type collision** — [`cast.rs:401`](../rust/crates/spancall-pipeline/src/cast.rs:401): if a nested path root already holds a non-object (e.g. scalar param `filter` plus nested `filter.min`), the nested value is discarded with no error and no log. This is a silent payload-corruption path; record the dropped keys or fail validation.

E5. **`ctx_meta` parser can mis-anchor tokens** — [`template.rs:377`](../rust/crates/spancall-pipeline/src/template.rs:377): for each `raw_tok` from `body.split(" | ")`, `line[search_from..].find(tok)` is unanchored substring search; a token that is a substring of an earlier token could match at a stale position. Compute offsets arithmetically from cumulative split-token lengths — both O(n) and correct by construction.

E6. **Numeric cast multipliers can wrap** — [`cast.rs:325`](../rust/crates/spancall-pipeline/src/cast.rs:325): `cast_integer` computes `(base as f64 * m) as i64`; values near `i64::MAX` after k/m/b scaling wrap silently. Use `i64::checked_mul`. Also document that `m` means millions (not minutes) in this domain.

E7. **Context truncation is O(n²) with repeated re-encode** — [`context.rs:268`](../rust/crates/spancall-pipeline/src/context.rs:268) and [`context.rs:291`](../rust/crates/spancall-pipeline/src/context.rs:291): repeated `Vec::remove(0)` front-removal plus the tokenizer loop re-encodes the whole joined row string after every removal. Use a `VecDeque` + prefix sums of per-row token counts.

E8. **Marker detection is NFKC-based but output keeps original code points** — [`sanitize.rs:126`](../rust/crates/spancall-pipeline/src/sanitize.rs:126): detection catches fullwidth `＜｜ｓｅｐ｜＞` (unit-tested — good), but the emitted `norm` keeps original code points, so visually confusable sequences pass into model input as plain text. Consistent with the Python side presumably; flagging for awareness.

### Low

E9. **`enum_ok` string coercion laxity** — [`cast.rs:473`](../rust/crates/spancall-pipeline/src/cast.rs:473): the `es == val_str` path lets a payload string match a numeric enum entry via `to_string()`. Decide whether that laxity is intended.

E10. **Hardcoded decoder constants** — [`resolver.rs:524`](../rust/crates/spancall-pipeline/src/resolver.rs:524): `top_k=5` and list-decode thresholds `(32, 0.25, 0.35)` are literals not sourced from `ResolveConfig`/`ResolveOptions`; they will drift from Python when the Python defaults change. Hoist into config.

E11. **Parity tests silently skip** — [`parity_test.rs:44`](../rust/crates/spancall-model/tests/parity_test.rs:44) and [`pipeline_parity_test.rs:69`](../rust/crates/spancall-pipeline/tests/pipeline_parity_test.rs:69) return `Ok(())` when `SPANCALL_PARITY_DIR` is unset, so CI without the env var runs zero assertions while appearing green. Print a skip notice or add a strict mode.

### Testing assessment

- Unit tests exist only for `sanitize` and `heads` — none for `template` parsing (the trickiest offset code), `cast` (numeric/enum/date edge cases), `decode` (refusal logic, list selection), or `context` (budget truncation). All are pure functions with golden-test potential using the Python implementation as oracle.
- Recommend property-style tests: `CharIndex` roundtrip, `norm2orig` monotonicity, `snap_word_boundaries` boundary rejection, `unflatten_args` roundtrip.

## Priority fix list

All items below have been implemented and verified (`cargo test --workspace`: 20 tests pass, zero warnings).

1. ✅ Cache / device-build the O(L²) local attention masks (correctness + memory for 32k) — [`ModernBertEncoder::local_attention_mask()`](rust/crates/spancall-model/src/modernbert.rs:395) memoises per `(L, window, dtype)`.
2. ✅ Fix silent `2026-01-01` date fallback — [`parse_date()`](rust/crates/spancall-pipeline/src/template.rs:51) returns `(date, fell_back)`; resolver emits a `now_fallback` feature + `tracing::warn`.
3. ✅ Batch Step-2 across admitted calls — [`resolve_many_focused()`](rust/crates/spancall-pipeline/src/resolver.rs:436) prepares every call, length-sorts, and packs padded forwards capped by `max_tokens_per_batch` into [`forward_step2_ragged()`](rust/crates/spancall-model/src/engine.rs:198).
4. ✅ Input validation at the HTTP boundary — [`validate_shapes()`](rust/crates/spancall-pipeline/src/schema.rs:365) / [`validate_candidate_matrices()`](rust/crates/spancall-pipeline/src/schema.rs:421) run in `forward_step1`/`forward_step2`, returning 400 on empty/ragged/misaligned batches and out-of-range positions/seq-length.
5. ✅ Best-first joint search + budget-exhaustion signal — [`LeanJointDecoder::search()`](rust/crates/spancall-pipeline/src/decode.rs:267) explores a sorted frontier, sets `last_budget_exhausted`, surfaced as the `joint_budget_exhausted` feature.
6. ✅ O(entries × tokens) legend alignment → binary search — [`tokenize_legend()`](rust/crates/spancall-pipeline/src/tokenizer.rs:51) uses `partition_point` for start/end token lookup.
7. ✅ Distinguish engine errors from abstains — [`LeanResolveResult::error()`](rust/crates/spancall-pipeline/src/schema.rs:351) sets `status="error"`; [`result_status()`](rust/crates/spancall-server/src/api.rs:101) maps it to HTTP 503 while abstains stay 200.
8. ✅ Unit tests for template/cast/decode/context; make parity-skip visible — 16 new tests in [`tests/unit_tests.rs`](rust/crates/spancall-pipeline/tests/unit_tests.rs:1); parity tests now print a `[skipped]` notice when `SPANCALL_PARITY_DIR` is unset.

9. ✅ checked integer multiplier cast (`checked_mul` instead of f64 truncation) — [`cast_integer()`](rust/crates/spancall-pipeline/src/cast.rs:310).
10. ✅ Context truncation without re-encoding — [`drop_prefix_to_budget()`](rust/crates/spancall-pipeline/src/context.rs:260).
11. ✅ Decoder constants hoisted into `ResolveOptions` (`decoder_top_k`, `list_decode_*`, `joint_search_max_nodes`, `pad_token_id`, `max_tokens_per_batch`).
