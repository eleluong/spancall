#!/usr/bin/env python3
"""Build ``notebooks/spancall_v4_ultrabert_32k_train.ipynb``.

End-to-end Colab/GPU training notebook for SpanCall v4 on ``dmis-lab/UltraBERT-380M``
(native 32K bidirectional MLM encoder) with complex multi-turn trajectory unrolling
from ``lambda/hermes-agent-reasoning-traces`` (``kimi`` + ``glm-5.1``) alongside
``hermes`` and ``xlam``.

Usage::

    python scripts/build_v4_ultrabert_train_notebook.py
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
        """# SpanCall **v4** — Long-Context Training on `dmis-lab/UltraBERT-380M` (16K–32K)

End-to-end training & verification notebook for **SpanCall v4**:
1. **Backbone Compatibility & 1K–32K Scaling Probe:** Verifies `dmis-lab/UltraBERT-380M` (`trust_remote_code=True`, fast tokenizer offsets, marker resizing, backward gradient flow, latency & VRAM up to 32K).
2. **Complex Multi-Turn Data Preparation:** Ingests and unrolls `lambda/hermes-agent-reasoning-traces` (`kimi` + `glm-5.1`, stripping `<think>` blocks, flattening `tool_output` rows, and emitting `post_tool_stop` abstention turns) alongside `hermes` and `xlam`.
3. **Long-Context Tensorization:** Packs 3–12 candidate tools + up to 12K tokens of `<|ctx_recent|>` with live progress and token-length percentiles.
4. **Training (`LeanTrainer`):** Trains `UltraBERT-380M` in `bf16` with macro-averaged dev early stopping across separated corpora (`dev_hermes_agent`, `dev_hermes`, `dev_xlam`).
5. **Agentic Verification & Hub Export:** Persists `resolve_config.json` (with `trust_remote_code: true`), runs an immediate 16-task τ-bench `prefetch_router` sanity check, and optionally pushes to Hugging Face Hub."""
    ),
    _md("## 0. Pull Code, Install Dependencies & Configure Run"),
    _code(
        """import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Set before any transformers import to prevent fork contention
import subprocess
import sys
from pathlib import Path

GIT_REPO_URL = "https://github.com/eleluong/spancall.git"
GIT_BRANCH   = "main"

# Set True on Ampere+ CUDA (A100/L4/H100) for FlashAttention-2 unpadding.
INSTALL_FLASH_ATTN = False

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
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "flash-attn", "--no-build-isolation"])

import torch
import transformers
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
print("torch:", torch.__version__, "| transformers:", transformers.__version__)
"""
    ),
    _code(
        """from getpass import getpass

# --- Backbone & Long-Context Config ---
BACKBONE            = "dmis-lab/UltraBERT-380M"
TRUST_REMOTE_CODE   = True
MAX_SEQ_LEN         = 16384     # Raise to 32768 on A100-80GB / H100 after Section 1 probe
CONTEXT_BUDGET_TOK  = 12288
ATTN_IMPLEMENTATION = "auto"    # "auto" | "flash_attention_2" | "sdpa" | "eager"
TORCH_DTYPE         = "bf16"    # "bf16" | "fp16" | "fp32"
PACK_TOOLS          = 12
MAX_SPAN_WIDTH      = 16
MAX_CANDS           = 1024
MAX_DEV_ROWS        = 2000      # Per-source cap on dev rows to keep tensorization & eval fast

# --- Data & Training Knobs ---
DATA_SOURCES        = ["hermes_agent_traces", "hermes", "xlam"]
DATA_FRACTION       = 0.2       # Fraction of each source's train split to tensorize & train on (1.0 = full)
NUM_WORKERS         = max(8, min(12, os.cpu_count() or 8))  # Force min 8 parallel workers for prepare_data & tensorization
# Set TRACE_LIMIT (e.g. 500) for a fast end-to-end smoke run; None = full dataset.
TRACE_LIMIT         = None
NUM_EPOCHS          = 3
MICRO_BATCH_SIZE    = 8
EFFECTIVE_BATCH     = 128
MAX_TOKENS_PER_BATCH = 16384
GRAD_CHECKPOINTING  = True      # Recommended for 16K-32K training
SEED                = 42

# --- Output & Optional HF Hub Push ---
EXPERIMENT_NAME     = "spancall_v4_ultrabert_32k"
DATA_DIR            = str(PROJECT_ROOT / "data" / f"processed_v4_f{int(round(DATA_FRACTION * 100))}")
TENSOR_DIR          = str(PROJECT_ROOT / "data" / f"tensorized_v4_ultrabert_f{int(round(DATA_FRACTION * 100))}")
RESULTS_DIR         = str(PROJECT_ROOT / "results" / "v4_ultrabert")
HF_REPO_ID          = "convoicon/spancall-lean-v4-ultrabert"
HF_PUSH_PRIVATE     = True

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HF_TOKEN = getpass("Hugging Face token [optional — Enter to skip]: ").strip()
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

print(f"Backbone={BACKBONE} (trust_remote_code={TRUST_REMOTE_CODE}) | max_seq_len={MAX_SEQ_LEN} | device={DEVICE}")
"""
    ),
    _md("## 1. Backbone Compatibility & 1K–32K Scaling Probe (`UltraBERT-380M`)"),
    _code(
        """from IPython.display import Markdown, display
from scripts.probe_backbone import _format_report, probe_backbone

PROBE_SEQ_LENS = [1024, 4096, 8192, 16384, 32768]
probe_report = probe_backbone(
    BACKBONE,
    trust_remote_code=TRUST_REMOTE_CODE,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    device=DEVICE,
    seq_lens=PROBE_SEQ_LENS,
    iters=3,
    check_backward=True,
)
display(Markdown("### Backbone Probe Report\\n" + _format_report(probe_report)))
import gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

ok_lens = [r["seq_len"] for r in probe_report["benchmarks"] if r.get("status") == "ok"]
if ok_lens and MAX_SEQ_LEN not in ok_lens:
    print(f"WARNING: Configured MAX_SEQ_LEN={MAX_SEQ_LEN} did not pass probe. Max passing len={max(ok_lens)}.")
"""
    ),
    _md("## 2. Prepare Complex Multi-Turn Data (`lambda/hermes-agent-reasoning-traces` + `hermes` + `xlam`)"),
    _code(
        """import json
import yaml
from pathlib import Path

with open("configs/v4_ultrabert_32k.yaml", "r", encoding="utf-8") as fh:
    v4_cfg = yaml.safe_load(fh)

v4_cfg["model"]["backbone_name"] = BACKBONE
v4_cfg["model"]["trust_remote_code"] = TRUST_REMOTE_CODE
v4_cfg["model"]["max_seq_len"] = MAX_SEQ_LEN
v4_cfg["model"]["max_span_width"] = MAX_SPAN_WIDTH
v4_cfg["model"]["attn_implementation"] = ATTN_IMPLEMENTATION
v4_cfg["model"]["torch_dtype"] = TORCH_DTYPE
v4_cfg["data"]["pack_tools"] = PACK_TOOLS
v4_cfg["data"]["recent"]["context_budget_tokens"] = CONTEXT_BUDGET_TOK

if TRACE_LIMIT is not None:
    for src in v4_cfg["data"]["sources"]:
        src["limit"] = int(TRACE_LIMIT)

COLAB_CFG_PATH = str(PROJECT_ROOT / "configs" / "colab_v4_ultrabert_32k.yaml")
with open(COLAB_CFG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(v4_cfg, fh, sort_keys=False)

from scripts.prepare_data import main as prepare_data_main

FORCE_REBUILD_DATA = False
if FORCE_REBUILD_DATA or not (Path(DATA_DIR) / "prepare_report.json").is_file():
    prep_argv = [
        "--config", COLAB_CFG_PATH,
        "--sources", *DATA_SOURCES,
        "--output_dir", DATA_DIR,
        "--seed", str(SEED),
        "--fraction", str(DATA_FRACTION),
        "--workers", str(NUM_WORKERS),
    ]
    print("Running prepare_data:", " ".join(prep_argv), flush=True)
    prepare_data_main(prep_argv)
else:
    print(f"Reusing existing prepared data in {DATA_DIR}")

report_path = Path(DATA_DIR) / "prepare_report.json"
if report_path.is_file():
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    print("\\nPrepare report summary:")
    for src_name, src_rep in (rep.get("sources") or {"single": rep}).items():
        splits = src_rep.get("splits") or {}
        tr_info = splits.get("train") or {}
        dv_info = splits.get("dev") or {}
        print(
            f"  [{src_name}] train={tr_info.get('count', 0)} (F={tr_info.get('stratum_f', 0)}, A={tr_info.get('stratum_a', 0)}) | "
            f"dev={dv_info.get('count', 0)}"
        )
"""
    ),
    _md("## 3. Long-Context Tensorization (`tensorize_sample_lean` @ `MAX_SEQ_LEN`)"),
    _code(
        """os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Prevent Rust Rayon thread contention across forked workers
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
from pathlib import Path
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from span_template.sanitize import SPECIAL_MARKER_TOKENS
from spancall.data.schema import UnifiedSample
from spancall.lean.tensorize import ToolPool, has_positive_targets, tensorize_sample_lean
from spancall.model.masks import CandidateMaskBuilder

tok = AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, trust_remote_code=TRUST_REMOTE_CODE)
tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_MARKER_TOKENS)})
if hasattr(tok, "model_max_length"):
    tok.model_max_length = MAX_SEQ_LEN
mask_builder = CandidateMaskBuilder(max_seq_len=MAX_SEQ_LEN, max_span_width=MAX_SPAN_WIDTH)

data_root = Path(DATA_DIR)
tensor_root = Path(TENSOR_DIR)
tensor_root.mkdir(parents=True, exist_ok=True)


def _read_jsonl_lines(path: Path):
    if not path.is_file():
        return []
    return [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# Collect train & dev files per configured source
train_lines = []
dev_by_source = {}
pool_tools = []
for src in DATA_SOURCES:
    tr_p = data_root / f"{src}_train.jsonl"
    dv_p = data_root / f"{src}_dev.jsonl"
    tr_l = _read_jsonl_lines(tr_p)
    dv_l = _read_jsonl_lines(dv_p)
    print(f"Source {src:<20}: train_rows={len(tr_l):6d} | dev_rows={len(dv_l):5d}")
    train_lines.extend(tr_l)
    if dv_l:
        if MAX_DEV_ROWS and len(dv_l) > MAX_DEV_ROWS:
            dv_l = dv_l[:MAX_DEV_ROWS]
        dev_by_source[f"dev_{src}"] = dv_l
    for raw in tr_l[:2000]:
        pool_tools.extend(UnifiedSample.from_dict(json.loads(raw)).tools)

pool = ToolPool(pool_tools, seed=SEED)
print(f"Combined ToolPool size: {len(pool)} tools")


def _serialize_row(row):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in row.items()}


def _tensorize_one(task):
    i, line, is_train = task
    sample = UnifiedSample.from_dict(json.loads(line))
    if sample.n_calls > 1:
        return None, 0, "multi_call"
    row = tensorize_sample_lean(
        sample,
        tokenizer=tok,
        mask_builder=mask_builder,
        max_seq_len=MAX_SEQ_LEN,
        max_cands=MAX_CANDS,
        tool_pool=pool,
        pack_tools=PACK_TOOLS,
        k_recent=64,
        context_budget_tokens=CONTEXT_BUDGET_TOK,
        jitter=is_train,
        jitter_seed=(SEED + i) if is_train else SEED,
        jitter_min_tools=3,
        include_abstain=True,
    )
    if row is None:
        return None, 0, "tensorize_none"
    if is_train and not has_positive_targets(row) and not bool(row.get("is_abstain", 0)):
        return None, 0, "no_positive_targets"
    inp = row.get("input_ids")
    n_tok = int(inp.numel()) if hasattr(inp, "numel") else len(inp or [])
    return json.dumps(_serialize_row(row), ensure_ascii=False), n_tok, None


def _tensorize_chunk(chunk_task):
    start_idx, chunk_lines, is_train = chunk_task
    out_lines = []
    lens = []
    drops = {}
    for offset, line in enumerate(chunk_lines):
        out_line, n_tok, drop_reason = _tensorize_one((start_idx + offset, line, is_train))
        if drop_reason is not None:
            drops[drop_reason] = drops.get(drop_reason, 0) + 1
            continue
        out_lines.append(out_line)
        lens.append(n_tok)
    return out_lines, lens, drops


def _tensorize_split(split_name: str, lines, is_train: bool):
    t0 = time.perf_counter()
    out_path = tensor_root / f"{split_name}.jsonl"
    kept = 0
    drops = Counter()
    seq_lens = []
    chunk_size = 128
    chunks = [
        (i, lines[i : i + chunk_size], is_train)
        for i in range(0, len(lines), chunk_size)
    ]
    use_fork = NUM_WORKERS > 1 and len(lines) >= 128 and "fork" in multiprocessing.get_all_start_methods()
    with out_path.open("w", encoding="utf-8") as fh:
        if use_fork:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=NUM_WORKERS, mp_context=ctx) as ex:
                for out_lines, lens, c_drops in tqdm(
                    ex.map(_tensorize_chunk, chunks),
                    total=len(chunks),
                    desc=f"tensorize:{split_name} ({NUM_WORKERS}w)",
                    unit="chunk",
                ):
                    drops.update(c_drops)
                    seq_lens.extend(lens)
                    if out_lines:
                        fh.write("\\n".join(out_lines) + "\\n")
                        kept += len(out_lines)
        else:
            for ch in tqdm(chunks, desc=f"tensorize:{split_name}", unit="chunk"):
                out_lines, lens, c_drops = _tensorize_chunk(ch)
                drops.update(c_drops)
                seq_lens.extend(lens)
                if out_lines:
                    fh.write("\\n".join(out_lines) + "\\n")
                    kept += len(out_lines)
    seq_lens.sort()
    p50 = seq_lens[len(seq_lens) // 2] if seq_lens else 0
    p95 = seq_lens[int(len(seq_lens) * 0.95)] if seq_lens else 0
    mx = seq_lens[-1] if seq_lens else 0
    dt = time.perf_counter() - t0
    print(f"[{split_name:<22}] kept={kept:6d}/{len(lines):6d} ({dt:.1f}s) | seq_len p50={p50} p95={p95} max={mx} | drops={dict(drops)}", flush=True)
    return kept


N_TRAIN = _tensorize_split("t2", train_lines, is_train=True)
EVAL_SPLITS = []
for dv_name, dv_lines in dev_by_source.items():
    if _tensorize_split(dv_name, dv_lines, is_train=False) > 0:
        EVAL_SPLITS.append(dv_name)
print("Ready eval splits:", EVAL_SPLITS)
"""
    ),
    _md("## 4. Train SpanCall v4 (`LeanTrainer` @ 16K–32K `UltraBERT-380M`)"),
    _code(
        """from scripts.train_lean import main as train_lean_main

v4_cfg["experiment"]["name"] = EXPERIMENT_NAME
v4_cfg["experiment"]["seed"] = SEED
v4_cfg["experiment"]["output_dir"] = RESULTS_DIR
v4_cfg["experiment"]["data_dir"] = TENSOR_DIR
# Section 2 (prepare_data --fraction) already subsampled by DATA_FRACTION; keep trainer fraction=1.0 to avoid double-subsampling.
v4_cfg["data"]["fraction"] = 1.0

v4_cfg["optimization"]["num_epochs"] = NUM_EPOCHS
v4_cfg["optimization"]["batch_size"] = MICRO_BATCH_SIZE
v4_cfg["optimization"]["effective_batch_size"] = EFFECTIVE_BATCH
v4_cfg["optimization"]["max_tokens_per_batch"] = MAX_TOKENS_PER_BATCH
v4_cfg["optimization"]["mixed_precision"] = TORCH_DTYPE if TORCH_DTYPE in ("bf16", "fp16") else "fp32"
v4_cfg["optimization"]["early_stopping_agg"] = "macro_mean"

v4_cfg.setdefault("training", {})
v4_cfg["training"]["gradient_accumulation_steps"] = max(int(round(EFFECTIVE_BATCH / MICRO_BATCH_SIZE)), 1)
v4_cfg["training"]["gradient_checkpointing"] = GRAD_CHECKPOINTING
v4_cfg["training"]["eval_splits"] = EVAL_SPLITS or ["dev_hermes_agent_traces"]
v4_cfg["training"]["eval_limit"] = 5000

with open(COLAB_CFG_PATH, "w", encoding="utf-8") as fh:
    yaml.safe_dump(v4_cfg, fh, sort_keys=False)

train_lean_main([
    "--config", COLAB_CFG_PATH,
    "--experiment_name", EXPERIMENT_NAME,
    "--output_dir", RESULTS_DIR,
    "--data_dir", TENSOR_DIR,
    "--stages", "T2",
    "--device", DEVICE,
    "--seed", str(SEED),
])
"""
    ),
    _md("## 5. Inspect Training Curve, Save `resolve_config.json` & Verify on 16-Task τ-bench"),
    _code(
        """import glob
from scripts.eval_tau_bench import (
    DeterministicTauRetailBackend,
    _format_markdown_table,
    run_simple_tau_retail,
)
from spancall.agent.tools.tau_retail import build_extended_tau_retail_suite
from spancall.hub import load_resolver

exp_root = os.path.join(RESULTS_DIR, f"{EXPERIMENT_NAME}_seed{SEED}")
log_path = os.path.join(exp_root, "train_log.jsonl")
if os.path.exists(log_path):
    with open(log_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("event") in ("epoch_eval", "epoch_eval_macro"):
                print(r)

best_cp = os.path.join(exp_root, "best_checkpoint")
if os.path.exists(os.path.join(best_cp, "model.pt")):
    CHECKPOINT_DIR = best_cp
else:
    cps = sorted(glob.glob(os.path.join(exp_root, "**", "model.pt"), recursive=True))
    CHECKPOINT_DIR = os.path.dirname(cps[-1]) if cps else None
assert CHECKPOINT_DIR is not None, f"No model.pt found under {exp_root}"
print("CHECKPOINT_DIR =", CHECKPOINT_DIR)

# Persist resolve_config.json (including trust_remote_code for UltraBERT-380M) + tokenizer
_rcfg = {
    "version": "v4",
    "backbone_name": BACKBONE,
    "trust_remote_code": bool(TRUST_REMOTE_CODE),
    "head_dim": int(v4_cfg["model"]["head_dim"]),
    "max_seq_len": int(MAX_SEQ_LEN),
    "max_span_width": int(MAX_SPAN_WIDTH),
    "max_cands": int(MAX_CANDS),
    "attn_implementation": ATTN_IMPLEMENTATION,
    "torch_dtype": TORCH_DTYPE,
    "resolve_mode": "two_step",
    "tool_objective": "binary" if v4_cfg["optimization"].get("use_binary_tool_head") else "ce",
    "tool_call_threshold": float(v4_cfg["optimization"].get("tool_call_threshold", 0.5)),
    "min_joint_margin": 0.02,
    "collapse_guard": True,
    "prevent_param_collapse": True,
}
with open(os.path.join(CHECKPOINT_DIR, "resolve_config.json"), "w", encoding="utf-8") as fh:
    json.dump(_rcfg, fh, indent=2)
    fh.write("\\n")
tok.save_pretrained(CHECKPOINT_DIR)

# Quick verification via load_resolver() + 16-task extended τ-bench retail suite
v4_resolver = load_resolver(
    CHECKPOINT_DIR,
    device=DEVICE,
    attn_implementation=ATTN_IMPLEMENTATION,
    torch_dtype=TORCH_DTYPE,
    trust_remote_code=TRUST_REMOTE_CODE,
)
ext_tasks = build_extended_tau_retail_suite()
v4_summaries, _ = run_simple_tau_retail(
    resolver=v4_resolver,
    backend=DeterministicTauRetailBackend(),
    modes=["llm_only", "router_schema", "prefetch_router", "shadow"],
    tasks=ext_tasks,
    skip_risk_tiers=("high",),
)
display(Markdown("### v4 Checkpoint Verification (16-Task Extended τ-bench, Offline Backend)\\n" + _format_markdown_table(v4_summaries)))
"""
    ),
    _md("## 6. (Optional) Push v4 Checkpoint to Hugging Face Hub"),
    _code(
        """if HF_TOKEN and HF_REPO_ID:
    from huggingface_hub import HfApi

    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", private=HF_PUSH_PRIVATE, exist_ok=True)
    api.upload_folder(folder_path=CHECKPOINT_DIR, repo_id=HF_REPO_ID, repo_type="model")
    print(f"[hf] Pushed v4 checkpoint -> https://huggingface.co/{HF_REPO_ID}")
else:
    print("[hf] Skipped push (set HF_TOKEN and HF_REPO_ID to upload).")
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
    build_notebook(Path("notebooks/spancall_v4_ultrabert_32k_train.ipynb"))
