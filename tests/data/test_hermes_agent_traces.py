"""Unit tests for lambda/hermes-agent-reasoning-traces loader and v4 UltraBERT config."""

from __future__ import annotations

import json
from pathlib import Path

from spancall.data.schema import Stratum
from spancall.data.sources.hermes_agent_traces import (
    HermesAgentTracesLoader,
    strip_think_blocks,
)
from spancall.train.config import TrainingConfig


def _write_sample_traces_jsonl(path: Path) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_order",
                "description": "Look up an order by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_customer",
                "description": "Look up customer details by user_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"user_id": {"type": "string"}},
                    "required": ["user_id"],
                },
            },
        },
    ]
    rows = [
        {
            "id": "uuid-001",
            "category": "ecommerce",
            "subcategory": "order_chaining",
            "tools": json.dumps(tools),
            "conversations": [
                {"from": "system", "value": "You are a helpful agent."},
                {"from": "human", "value": "Check order #W1001 and tell me the customer email."},
                {
                    "from": "gpt",
                    "value": (
                        "<think>I need to call lookup_order first to get the user_id.</think>\n"
                        '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "#W1001"}}</tool_call>'
                    ),
                },
                {
                    "from": "tool",
                    "value": '<tool_response>{"order_id": "#W1001", "user_id": "u_42", "status": "pending"}</tool_response>',
                },
                {
                    "from": "gpt",
                    "value": (
                        "<think>Now I have user_id u_42, call get_customer.</think>\n"
                        '<tool_call>{"name": "get_customer", "arguments": {"user_id": "u_42"}}</tool_call>'
                    ),
                },
                {
                    "from": "tool",
                    "value": '{"user_id": "u_42", "email": "alice@example.com"}',
                },
                {
                    "from": "gpt",
                    "value": "<think>I have all details.</think>\nOrder #W1001 is pending; customer email is alice@example.com.",
                },
            ],
        },
        {
            "id": "uuid-002-multi-call",
            "category": "ecommerce",
            "subcategory": "parallel",
            "tools": json.dumps(tools),
            "conversations": [
                {"from": "human", "value": "Look up #W1001 and u_42 at once."},
                {
                    "from": "gpt",
                    "value": (
                        '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "#W1001"}}</tool_call>\n'
                        '<tool_call>{"name": "get_customer", "arguments": {"user_id": "u_42"}}</tool_call>'
                    ),
                },
            ],
        },
    ]
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_strip_think_blocks_removes_closed_and_unclosed() -> None:
    assert strip_think_blocks("<think>secret</think>\nHello!") == "Hello!"
    assert strip_think_blocks("Prefix <think>unclosed reasoning") == "Prefix"


def test_hermes_agent_traces_unrolls_chaining_and_stop_turns(tmp_path: Path) -> None:
    jsonl = tmp_path / "traces.jsonl"
    _write_sample_traces_jsonl(jsonl)

    loader = HermesAgentTracesLoader(
        local_path=str(jsonl),
        config_name="kimi",
        single_call_only=True,
        unroll_turns=True,
        include_stop_turns=True,
    )
    samples = list(loader.load())
    # Row 1 produces 3 samples: turn 2 (lookup_order), turn 4 (get_customer), turn 6 (post_tool_stop).
    # Row 2 has 2 parallel calls and is dropped under single_call_only=True.
    assert len(samples) == 3
    assert loader.stats["dropped_multi_call"] == 1
    assert loader.stats["tool_call_samples"] == 2
    assert loader.stats["stop_turn_samples"] == 1

    s0, s1, s2 = samples
    assert s0.ground_truth_calls[0].tool_name == "lookup_order"
    assert s0.ground_truth_calls[0].arguments == {"order_id": "#W1001"}
    assert s0.recent_context == []

    # Turn 4 sees flattened tool_output rows from lookup_order (including u_42) and no <think> leakage.
    assert s1.ground_truth_calls[0].tool_name == "get_customer"
    assert s1.ground_truth_calls[0].arguments == {"user_id": "u_42"}
    assert any(r["source"] == "tool_output" and r["value"] == "u_42" for r in s1.recent_context)
    assert all("<think>" not in r["value"] for r in s1.recent_context)

    # Turn 6 is an explicit post-tool stop turn (Stratum.A, ground_truth_calls=[]).
    assert s2.ground_truth_calls == []
    assert s2.stratum == Stratum.A
    assert s2.metadata["turn_kind"] == "post_tool_stop"
    assert any(r["value"] == "alice@example.com" for r in s2.recent_context)


def test_v4_ultrabert_32k_yaml_loads_cleanly() -> None:
    cfg = TrainingConfig.from_yaml("configs/v4_ultrabert_32k.yaml")
    assert cfg.model.backbone_name == "dmis-lab/UltraBERT-380M"
    assert cfg.model.trust_remote_code is True
    assert cfg.model.max_seq_len == 16384
    assert cfg.model.torch_dtype == "bf16"
    assert cfg.data.recent.context_budget_tokens == 12288
    assert cfg.optimization.max_tokens_per_batch == 16384
