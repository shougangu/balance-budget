# ABOUTME: Tests the llama3-8B verl config pins vLLM's attention backend for rollouts, because
# ABOUTME: the Alliance vLLM build's default FLASH_ATTN serialises decode per request (25x slower).

from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "tuning" / "verl" / "configs" / "llama3_8b_grpo.yaml"


def test_rollout_uses_triton_attention_backend():
    cfg = yaml.safe_load(CONFIG.read_text())
    rollout = cfg["actor_rollout_ref"]["rollout"]
    assert rollout["engine_kwargs"]["vllm"]["attention_backend"] == "TRITON_ATTN"
