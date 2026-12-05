#!/usr/bin/env python3
"""Build ``notebooks/spancall_v4_eval.ipynb``.

Dedicated, model-agnostic SpanCall v4 evaluation notebook. Loads any released
or local SpanCall checkpoint (ModernBERT-8K, UltraBERT-32K, or v3.3) via
``spancall.hub.load_resolver`` and runs the complete evaluation checklist:

1. **HF ``v4`` Held-Out Two-Step Eval** (``hermes_agent_traces_eval``,
   ``hermes_eval``, ``xlam_eval``) with stratified F/A metrics, latency p50/p95,
   and the 7-bucket error taxonomy.
2. **Frozen ``v3.3`` Tier 1 & Tier 2 Fair Eval + Audited Export**
   (``fair_*``, ``full_*``, ``ood_schema``, ``ood_para``, ``adversarial``) via
   ``scripts/build_fair_eval_v3_3.py`` + ``scripts/export_v3_3_results.py``
   (``audit_report.md``, ``final_report.json``, ``tables/*.csv``, ``latex/*.tex``).
3. **16-Task Extended τ-bench Agentic Eval** (offline deterministic mock by
   default, plus optional live OpenAI-compatible LLM run).
4. **Unified Summary & Results Archive** (``.tar.gz``).

Usage::

    python scripts/build_v4_eval_notebook.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _md(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


CELLS: List[Dict[str, Any]] = [
    _md(
        """# SpanCall **v4** — Comprehensive Evaluation Suite

Standalone evaluation notebook for any SpanCall checkpoint (HF Hub repo ID or local directory — ModernBERT-8K, UltraBERT-32K, or v3.3):
1. **Load Resolver & Inspect Config:** Loads the checkpoint via `spancall.hub.load_resolver` and prints `resolve_config.json` (backbone, `max_seq_len`, `resolve_mode`, attention kernel, dtype).
2. **HF `v4` Held-Out Two-Step Eval:** Evaluates `hermes_agent_traces_eval`, `hermes_eval`, and `xlam_eval` (`Exact Call`, `Tool Acc`, `Param F1`, `Hit Rate`, `Prec@Hit`, `FalseHit@A`, `p50/p95` latency, stratified `F/A` breakdown, and 7-bucket error taxonomy).
3. **Frozen `v3.3` Tier 1 & Tier 2 Fair Eval + LLM Parity Comparison + Audited Export:** Auto-builds `data/eval_v3_3/` from HF `v4` splits if missing, runs two-step SpanCall inference on all 10 splits, optionally runs (or reuses cached) OpenAI-compatible LLM baselines via `scripts/eval_llm_local.py`, and runs `scripts/export_v3_3_results.py` (`audit_report.md` with side-by-side SpanCall vs. LLM vs. Hybrid Fallback tables, `final_report.json`, CSV/LaTeX tables).
4. **16-Task Extended τ-bench Agentic Eval:** Runs offline deterministic verification (`llm_only`, `router_schema`, `prefetch_router`, `shadow`) and optionally a live OpenAI-compatible LLM run (`RUN_TAU_LLM = True`).
5. **Unified Checklist & Archive:** Verifies every expected artifact exists and writes `<RESULTS_DIR>.tar.gz`."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Configure Evaluation"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"

# Try installing prebuilt FlashAttention-2 wheel on Ampere+ CUDA; falls back cleanly to SDPA.
INSTALL_FLASH_ATTN = True

cwd = Path.cwd().resolve()
if (cwd / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd
elif (cwd.parent / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd.parent
elif (cwd / "spancall" / "spancall" / "__init__.py").is_file():
    PROJECT_ROOT = cwd / "spancall"
else:
    print(f"Cloning repository from {GIT_REPO_URL} (branch={GIT_BRANCH})...")
    subprocess.check_call(["git", "clone", "--branch", GIT_BRANCH, GIT_REPO_URL])
    PROJECT_ROOT = cwd / "spancall"

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if (PROJECT_ROOT / ".git").is_dir():
    res = subprocess.run(["git", "pull", "origin", GIT_BRANCH], check=False)
    if res.returncode != 0:
        print("git pull note: continuing with local files")

print(f"SpanCall project root: {PROJECT_ROOT}")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "-e", ".[model,data,agent]",
    "transformers>=5.20", "datasets", "huggingface_hub", "tqdm", "openai",
])
if INSTALL_FLASH_ATTN:
    _fa = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"], check=False)
    if _fa.returncode != 0:
        print("flash-attn prebuilt wheel unavailable for this torch/CUDA build; falling back to SDPA")

import torch
import transformers
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
"""
    ),
    _code(
        """from getpass import getpass

# --- Checkpoint to Evaluate (HF Hub repo ID OR local checkpoint directory) ---
CHECKPOINT_SOURCE    = "convoicon/spancall-lean-v4-modernbert-8k"
RUN_LABEL            = "v4_modernbert_8k_eval"
ATTN_IMPLEMENTATION  = "auto"    # "auto" | "flash_attention_2" | "sdpa" | "eager"
TORCH_DTYPE          = "bf16" if (torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else ("fp16" if torch.cuda.is_available() else "fp32")
TRUST_REMOTE_CODE    = None      # None = inherit from resolve_config.json (True for UltraBERT, False for ModernBERT)

# --- Evaluation Suites ---
HF_DATASET_ID        = "convoicon/spancall"
HF_DATASET_CONFIG    = "v4"
V4_EVAL_SOURCES      = ["hermes", "xlam"]  # Add "hermes_agent_traces" if evaluating agentic traces
MAX_V4_EVAL_ROWS     = 2000      # Per-source cap on HF v4 *_eval splits (0 = full split)

RUN_V4_EVAL          = True      # Section 2: HF v4 held-out *_eval splits
RUN_V3_3_EVAL        = True      # Section 3a/3c: Frozen v3.3 Tier 1 & Tier 2 + export_v3_3_results.py
RUN_LLM_PARITY       = False     # Section 3b: Run OpenAI-compatible LLM baseline on frozen Tier 1 splits (resumable)
RUN_TAU_OFFLINE      = True      # Section 4a: 16-task τ-bench with offline DeterministicTauRetailBackend
RUN_TAU_LLM          = False     # Section 4b: 16-task τ-bench with real OpenAI-compatible LLM

# --- Hardware / Batching (safe for ~12 GB VRAM) ---
EVAL_BATCH_SIZE      = 8         # Increase to 16-32 on A100-40GB
EVAL_WORKERS         = min(8, os.cpu_count() or 2)
EVAL_V3_3_DIR        = str(PROJECT_ROOT / "data" / "eval_v3_3")
ADV_LIMIT            = 500
SEED                 = 42

# --- Optional LLM Baseline & Live τ-bench Config ---
# Defaults to the Hugging Face Inference Providers router, keyed by HF_TOKEN.
LLM_MODEL            = os.environ.get("BASE_LLM_MODEL", "google/gemma-4-26B-A4B-it")
LLM_API_BASE         = os.environ.get("BASE_URL", "https://router.huggingface.co/v1")
LLM_PARITY_SPLITS    = ["fair_hermes_eval", "fair_xlam_eval"]
LLM_PARITY_CONCURRENCY = 8
EXISTING_LLM_DIR     = ""        # Optional: path to cached results/.../llm/ dir to compare at $0 API cost

# --- Output Directory ---
RESULTS_DIR          = str(PROJECT_ROOT / "results" / RUN_LABEL)
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HF_TOKEN = os.environ.get("HF_TOKEN") or getpass("Hugging Face token [optional — Enter to skip]: ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

# The HF router accepts a Hugging Face token as the API key; fall back to it.
OPENAI_API_KEY = (
    os.environ.get("OPENAI_API_KEY")
    or os.environ.get("API_KEY")
    or os.environ.get("HF_INFERENCE_TOKEN")
    or os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGING_FACE_TOKEN")
    or ""
)
if (RUN_LLM_PARITY or RUN_TAU_LLM) and not OPENAI_API_KEY:
    OPENAI_API_KEY = getpass("API key (HF token) for LLM comparison / live τ-bench: ").strip()
if OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

print(f"Checkpoint={CHECKPOINT_SOURCE} | device={DEVICE} | dtype={TORCH_DTYPE} | out={RESULTS_DIR}")
"""
    ),
    _md("## 1. Load SpanCall Resolver & Inspect `resolve_config.json`"),
    _code(
        """import json
import time
from IPython.display import Markdown, display
from spancall.hub import _resolve_file, load_resolver

_cfg_path = _resolve_file(CHECKPOINT_SOURCE, "resolve_config.json", HF_TOKEN or None)
with open(_cfg_path, encoding="utf-8") as _fh:
    RESOLVE_CFG = json.load(_fh)
print("resolve_config.json:")
print(json.dumps(RESOLVE_CFG, indent=2))

resolver = load_resolver(
    CHECKPOINT_SOURCE,
    device=DEVICE,
    token=HF_TOKEN or None,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    trust_remote_code=TRUST_REMOTE_CODE,
)
print(
    f"Loaded resolver | backbone={RESOLVE_CFG.get('backbone_name')} | "
    f"max_seq_len={resolver.max_seq_len} | resolve_mode={getattr(resolver, 'resolve_mode', 'two_step')}"
)


def _res_to_pred_dict(s, res):
    return {
        "sample_id": s.sample_id,
        "stratum": s.stratum.value,
        "hit": bool(res.hit),
        "status": getattr(res, "status", "hit" if res.hit else "abstain"),
        "tool_name": res.tool_name,
        "payload": res.payload,
        "payload_partial": getattr(res, "payload_partial", {}),
        "calls": [c.as_dict() for c in (getattr(res, "calls", None) or [])],
        "confidence": float(getattr(res, "confidence", res.accept_score) or 0.0),
        "joint_margin": float(getattr(res, "joint_margin", 0.0) or 0.0),
        "abstain_reason": res.abstain_reason,
        "latency_ms": float(getattr(res, "latency_ms", 0.0) or 0.0),
    }
"""
    ),
    _md("## 2. HF `v4` Held-Out Two-Step Evaluation (`hermes_agent_traces_eval`, `hermes_eval`, `xlam_eval`)"),
    _code(
        """from datasets import load_dataset
from spancall.data.schema import UnifiedSample, hf_row_to_sample_dict
from spancall.eval.llm_parity import latency_percentiles
from spancall.eval.toolcall.evaluator import ToolCallEvaluator

v4_eval_summary = {}

if not RUN_V4_EVAL:
    print("[v4-eval] Skipped (RUN_V4_EVAL=False).")
else:
    _tc_eval = ToolCallEvaluator()
    _md_rows = [
        "| Split | n | Exact Call | Tool Acc | Param F1 | Hit Rate | Prec@Hit | FalseHit@A | p50/p90 ms | Wall (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    _err_rows = [
        "| Split | wrong_tool | wrong_value | entity_swap | dup_span | date_misparse | extra_call | missing_call |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for src in V4_EVAL_SOURCES:
        split_name = f"{src}_eval"
        try:
            ds_ev = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=split_name)
        except Exception as exc:
            print(f"[v4-eval] {split_name} unavailable ({exc}) — skipped")
            continue
        ds_ev = ds_ev.filter(lambda x: x["n_calls"] <= 1)
        if MAX_V4_EVAL_ROWS and len(ds_ev) > MAX_V4_EVAL_ROWS:
            ds_ev = ds_ev.select(range(MAX_V4_EVAL_ROWS))
        samples = [UnifiedSample.from_hf_row(row) for row in ds_ev]
        if not samples:
            continue
        batch_in = [
            {
                "candidate_schemas": s.tools,
                "utterance": s.utterance,
                "recent_context": s.recent_context,
                "now": s.current_time_iso,
            }
            for s in samples
        ]
        t0 = time.perf_counter()
        results = resolver.resolve_candidates_batch(
            batch_in, batch_size=EVAL_BATCH_SIZE, num_workers=EVAL_WORKERS
        )
        wall_s = time.perf_counter() - t0
        preds = [_res_to_pred_dict(s, res) for s, res in zip(samples, results)]

        out_p = Path(RESULTS_DIR) / f"preds_v4_{split_name}_twostep.jsonl"
        with out_p.open("w", encoding="utf-8") as out_fh:
            for rec in preds:
                out_fh.write(json.dumps(rec, default=str) + "\\n")

        m = _tc_eval.evaluate(samples, preds)
        lat = latency_percentiles([p["latency_ms"] for p in preds])
        p50_ms = float(lat.get("p50", 0.0) or 0.0)
        p90_ms = float(lat.get("p90", 0.0) or 0.0)
        p99_ms = float(lat.get("p99", 0.0) or 0.0)
        v4_eval_summary[split_name] = {
            "n": int(m.total_samples),
            "exact_payload_match": float(m.exact_payload_match),
            "tool_accuracy": float(m.tool_accuracy),
            "param_f1": float(m.param_f1),
            "hit_rate": float(m.hit_rate),
            "precision_at_hit": float(m.precision_at_hit),
            "false_hit_rate_on_a": float(m.false_hit_rate_on_a),
            "ece": float(m.ece),
            "latency_p50_ms": round(p50_ms, 2),
            "latency_p90_ms": round(p90_ms, 2),
            "latency_p99_ms": round(p99_ms, 2),
            "wall_s": round(wall_s, 1),
            "metrics_by_stratum": m.metrics_by_stratum,
            "errors": {
                "wrong_tool": int(m.error_wrong_tool),
                "wrong_value": int(m.error_wrong_value),
                "entity_swap": int(m.error_entity_swap),
                "duplicate_span": int(m.error_duplicate_span),
                "date_misparse": int(m.error_date_misparse),
                "extra_call": int(m.error_extra_call),
                "missing_call": int(m.error_missing_call),
            },
        }
        _md_rows.append(
            f"| `{split_name}` | {m.total_samples} | {m.exact_payload_match:.4f} | "
            f"{m.tool_accuracy:.4f} | {m.param_f1:.4f} | {m.hit_rate:.4f} | "
            f"{m.precision_at_hit:.4f} | {m.false_hit_rate_on_a:.4f} | "
            f"{p50_ms:.1f}/{p90_ms:.1f} | {wall_s:.1f} |"
        )
        _err_rows.append(
            f"| `{split_name}` | {m.error_wrong_tool} | {m.error_wrong_value} | "
            f"{m.error_entity_swap} | {m.error_duplicate_span} | {m.error_date_misparse} | "
            f"{m.error_extra_call} | {m.error_missing_call} |"
        )
        print(f"[v4-eval] {split_name:<26} n={len(samples):>5} exact={m.exact_payload_match:.4f} wall={wall_s:.1f}s -> {out_p}")

    with open(Path(RESULTS_DIR) / "v4_eval_summary.json", "w", encoding="utf-8") as fh:
        json.dump(v4_eval_summary, fh, indent=2)
        fh.write("\\n")

    display(Markdown("### HF `v4` Held-Out Two-Step Evaluation\\n" + "\\n".join(_md_rows)))
    display(Markdown("### 7-Bucket Error Taxonomy (False Hits)\\n" + "\\n".join(_err_rows)))
"""
    ),
    _md("## 3a. Frozen `v3.3` Tier 1 & Tier 2 SpanCall Predictions"),
    _code(
        """from spancall.eval.llm_parity import verify_eval_manifest

if not RUN_V3_3_EVAL:
    print("[v3.3-eval] Skipped (RUN_V3_3_EVAL=False).")
else:
    _manifest_path = Path(EVAL_V3_3_DIR) / "manifest.json"
    if not _manifest_path.is_file():
        _v3_3_raw = Path(PROJECT_ROOT) / "data" / "v3_3_raw_from_hf"
        _v3_3_raw.mkdir(parents=True, exist_ok=True)
        _v3_3_src_splits = [
            "hermes_eval",
            "xlam_eval",
            "hermes_test_ood_schema",
            "xlam_test_ood_schema",
            "hermes_test_ood_para",
            "xlam_test_ood_para",
            "hermes_test_adversarial",
            "xlam_test_adversarial",
        ]
        for _sp in _v3_3_src_splits:
            _dst = _v3_3_raw / f"{_sp}.jsonl"
            if _dst.is_file():
                continue
            try:
                _ds = load_dataset(HF_DATASET_ID, HF_DATASET_CONFIG, split=_sp)
            except Exception as _exc:
                print(f"[v3.3-eval] HF split {_sp} unavailable ({_exc}) — skipped")
                continue
            with _dst.open("w", encoding="utf-8") as _fh:
                for _row in _ds:
                    _fh.write(json.dumps(hf_row_to_sample_dict(_row), ensure_ascii=False) + "\\n")
            print(f"[v3.3-eval] Exported {_sp:<26} n={len(_ds):>5} -> {_dst}")
        subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "build_fair_eval_v3_3.py"),
                "--data-dir", str(_v3_3_raw),
                "--out-dir", EVAL_V3_3_DIR,
                "--seed", str(SEED),
                "--adv-limit", str(ADV_LIMIT),
            ],
            check=True,
        )

    _v3_3_manifest = verify_eval_manifest(EVAL_V3_3_DIR)
    print("[v3.3-eval] Verified frozen eval manifest:", len(_v3_3_manifest["splits"]), "splits")

    V3_3_TARGET_SPLITS = [
        "fair_hermes_eval",
        "fair_xlam_eval",
        "full_hermes_eval",
        "full_xlam_eval",
        "full_hermes_test_ood_schema",
        "full_xlam_test_ood_schema",
        "full_hermes_test_ood_para",
        "full_xlam_test_ood_para",
        "full_hermes_test_adversarial",
        "full_xlam_test_adversarial",
    ]
    for _sp in V3_3_TARGET_SPLITS:
        if _sp not in _v3_3_manifest["splits"]:
            print(f"[v3.3-eval] {_sp} not in manifest — skipped")
            continue
        _src = Path(EVAL_V3_3_DIR) / _v3_3_manifest["splits"][_sp]["filename"]
        _out_p = Path(RESULTS_DIR) / f"preds_{_sp}_twostep.jsonl"
        _samples = []
        with _src.open(encoding="utf-8") as _fh:
            for _line in _fh:
                if _line.strip():
                    _samples.append(UnifiedSample.from_dict(json.loads(_line)))
        _batch_in = [
            {
                "candidate_schemas": s.tools,
                "utterance": s.utterance,
                "recent_context": s.recent_context,
                "now": s.current_time_iso,
            }
            for s in _samples
        ]
        _t0 = time.perf_counter()
        _results = resolver.resolve_candidates_batch(
            _batch_in, batch_size=EVAL_BATCH_SIZE, num_workers=EVAL_WORKERS
        )
        _wall_s = time.perf_counter() - _t0
        with _out_p.open("w", encoding="utf-8") as _out_fh:
            for _s, _res in zip(_samples, _results):
                _out_fh.write(json.dumps(_res_to_pred_dict(_s, _res), default=str) + "\\n")
        print(f"[v3.3-eval] {_sp:<30} n={len(_samples):>5} wall={_wall_s:.1f}s -> {_out_p}")
"""
    ),
    _md("## 3b. (Optional) LLM Baseline Comparison (`scripts/eval_llm_local.py`) & Audited Export (`export_v3_3_results.py`)"),
    _code(
        """import shutil

if not RUN_V3_3_EVAL:
    print("[v3.3-export] Skipped (RUN_V3_3_EVAL=False).")
else:
    if EXISTING_LLM_DIR and Path(EXISTING_LLM_DIR).is_dir():
        _dst_llm = Path(RESULTS_DIR) / "llm"
        shutil.copytree(EXISTING_LLM_DIR, _dst_llm, dirs_exist_ok=True)
        print(f"[llm-parity] Copied cached LLM predictions from {EXISTING_LLM_DIR} -> {_dst_llm}")

    if RUN_LLM_PARITY:
        if not OPENAI_API_KEY:
            print("[llm-parity] Skipped (OPENAI_API_KEY not set).")
        else:
            _llm_cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "eval_llm_local.py"),
                "--eval-dir", EVAL_V3_3_DIR,
                "--results-dir", RESULTS_DIR,
                "--splits", *LLM_PARITY_SPLITS,
                "--model", LLM_MODEL,
                "--api-key-env", "OPENAI_API_KEY",
                "--concurrency", str(LLM_PARITY_CONCURRENCY),
            ]
            if LLM_API_BASE:
                _llm_cmd.extend(["--base-url", LLM_API_BASE])
            subprocess.run(_llm_cmd, check=True)
    else:
        print("[llm-parity] Live LLM baseline skipped (set RUN_LLM_PARITY=True or EXISTING_LLM_DIR to compare against LLMs).")

    EXPORT_DIR = Path(RESULTS_DIR) / "export"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "export_v3_3_results.py"),
            "--eval-dir", EVAL_V3_3_DIR,
            "--results-dir", RESULTS_DIR,
            "--out-dir", str(EXPORT_DIR),
            "--bootstrap-n", "0",
        ],
        check=True,
    )
    print((EXPORT_DIR / "audit_report.md").read_text(encoding="utf-8"))
"""
    ),
    _md("## 4. 16-Task Extended τ-bench Agentic Evaluation (Offline Deterministic + Optional Live LLM)"),
    _code(
        """from scripts.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite

ext_tasks = build_extended_tau_retail_suite()
TAU_MODES = ["llm_only", "router_schema", "prefetch_router", "shadow"]

if RUN_TAU_OFFLINE:
    tau_off_summaries, _ = run_simple_tau_retail(
        resolver=resolver,
        backend=DeterministicTauRetailBackend(),
        modes=TAU_MODES,
        tasks=ext_tasks,
        skip_risk_tiers=("high",),
    )
    with open(Path(RESULTS_DIR) / "tau_bench_offline.json", "w", encoding="utf-8") as _fh:
        json.dump(tau_off_summaries, _fh, indent=2, default=str)
        _fh.write("\\n")
    display(Markdown("### 16-Task Extended τ-bench (Offline Deterministic Backend)\\n" + _format_markdown_table(tau_off_summaries)))
else:
    print("[tau-offline] Skipped (RUN_TAU_OFFLINE=False).")

if RUN_TAU_LLM:
    if not OPENAI_API_KEY:
        print("[tau-llm] Skipped (OPENAI_API_KEY not set).")
    else:
        from spancall.agent.backends.openai_adapter import OpenAIAPIBackend

        _llm_backend = OpenAIAPIBackend(
            model_id=LLM_MODEL,
            api_base=LLM_API_BASE or None,
            api_key=OPENAI_API_KEY,
        )
        tau_llm_summaries, _ = run_simple_tau_retail(
            resolver=resolver,
            backend=_llm_backend,
            modes=TAU_MODES,
            tasks=ext_tasks,
            skip_risk_tiers=("high",),
        )
        with open(Path(RESULTS_DIR) / "tau_bench_llm.json", "w", encoding="utf-8") as _fh:
            json.dump(tau_llm_summaries, _fh, indent=2, default=str)
            _fh.write("\\n")
        display(Markdown(f"### 16-Task Extended τ-bench (Live LLM: `{LLM_MODEL}`)\\n" + _format_markdown_table(tau_llm_summaries)))
else:
    print("[tau-llm] Skipped (set RUN_TAU_LLM=True + OPENAI_API_KEY to run live LLM agentic eval).")
"""
    ),
    _md("## 5. Unified Artifact Checklist & Results Archive"),
    _code(
        """import shutil
import tarfile

_src_manifest = Path(EVAL_V3_3_DIR) / "manifest.json"
if _src_manifest.is_file():
    shutil.copy2(_src_manifest, Path(RESULTS_DIR) / "eval_manifest.json")

_expected = [
    ("HF v4 summary", Path(RESULTS_DIR) / "v4_eval_summary.json", RUN_V4_EVAL),
    ("v3.3 audit report", Path(RESULTS_DIR) / "export" / "audit_report.md", RUN_V3_3_EVAL),
    ("v3.3 final_report.json", Path(RESULTS_DIR) / "export" / "final_report.json", RUN_V3_3_EVAL),
    ("v3.3 manifest snapshot", Path(RESULTS_DIR) / "eval_manifest.json", RUN_V3_3_EVAL),
    ("τ-bench offline", Path(RESULTS_DIR) / "tau_bench_offline.json", RUN_TAU_OFFLINE),
    ("τ-bench live LLM", Path(RESULTS_DIR) / "tau_bench_llm.json", RUN_TAU_LLM),
]
print(f"=== Evaluation Artifact Checklist ({RESULTS_DIR}) ===")
for _label, _path, _enabled in _expected:
    if not _enabled:
        _status = "SKIPPED"
    elif _path.is_file():
        _status = f"OK ({_path.stat().st_size:,} bytes)"
    else:
        _status = "MISSING"
    print(f"  {_label:<26} : {_status}")

_archive = Path(RESULTS_DIR).with_suffix(".tar.gz")
with tarfile.open(_archive, "w:gz") as _tar:
    _tar.add(RESULTS_DIR, arcname=Path(RESULTS_DIR).name)
print(f"\\n[archive] Wrote {_archive}")
"""
    ),
]


def build_notebook(out_path: Path) -> None:
    from scripts._notebook_guard import guard_code_cells

    guard_code_cells(CELLS)
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "colab": {
                "gpuType": "A100",
                "toc_visible": True,
                "provenance": [],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    build_notebook(Path("notebooks/spancall_v4_eval.ipynb"))
