"""
Model roster (Layer D: models).

API models reuse the CloudBank deployments in Decoder-Only/azure_endpoints.json
(Azure OpenAI + Claude on Foundry) and GEMINI_API_KEY, exactly as the EACL
launcher does. Local models are scored on the cluster from answer
log-probabilities (local.py).

Each entry has:
  kind      "api" | "local"
  backend   api: openai | openai_reasoning | claude_foundry | gemini
            local: hf
  model     deployment name (api) or Hugging Face repo id (local)
  samples   default draws per trial for API models with no token probabilities
  params    backend-specific settings
  tier      "core" = run on everything; "effort" = run on the robustness subset only
"""
from __future__ import annotations

MODELS = {
    # ═══════════════ Closed frontier: the ~6 core models ═══════════════
    # Low reasoning effort is the default condition; the high-effort twins
    # (tier "effort") answer the see-through-vs-rationalize question in C3.
    "gpt6_sol_low": {
        "kind": "api", "backend": "openai_reasoning", "model": "gpt-6-sol",
        "samples": 3, "params": {"effort": "low"}, "tier": "core"},
    "gpt56_sol_low": {
        "kind": "api", "backend": "openai_reasoning", "model": "gpt-5.6-sol",
        "samples": 3, "params": {"effort": "low"}, "tier": "core"},
    "claude_opus_5_5_low": {
        "kind": "api", "backend": "claude_foundry", "model": "claude-opus-5-5",
        "samples": 3, "params": {"effort": "low", "thinking": "adaptive"}, "tier": "core"},
    "claude_sonnet_5_5_low": {
        "kind": "api", "backend": "claude_foundry", "model": "claude-sonnet-5-5",
        "samples": 3, "params": {"effort": "low", "thinking": "adaptive"}, "tier": "core"},
    "gemini31_pro_low": {
        "kind": "api", "backend": "gemini", "model": "gemini-3.1-pro-preview",
        "samples": 3, "params": {"thinking_level": "low"}, "tier": "core"},
    "gemini35_flash_min": {
        "kind": "api", "backend": "gemini", "model": "gemini-3.5-flash",
        "samples": 3, "params": {"thinking_level": "minimal"}, "tier": "core"},

    # High-effort twins (C3 reasoning factor; robustness subset only).
    "gpt6_sol_high": {
        "kind": "api", "backend": "openai_reasoning", "model": "gpt-6-sol",
        "samples": 3, "params": {"effort": "high"}, "tier": "effort"},
    "claude_opus_5_5_high": {
        "kind": "api", "backend": "claude_foundry", "model": "claude-opus-5-5",
        "samples": 3, "params": {"effort": "high", "thinking": "adaptive"}, "tier": "effort"},
    "gemini31_pro_high": {
        "kind": "api", "backend": "gemini", "model": "gemini-3.1-pro-preview",
        "samples": 3, "params": {"thinking_level": "high"}, "tier": "effort"},

    # Bridge to QP2: non-reasoning OpenAI model with token logprobs, so it
    # yields a full 1-7 distribution from one temperature-0 call.
    "gpt41": {
        "kind": "api", "backend": "openai", "model": "gpt-4.1",
        "samples": 1, "params": {"logprobs": True}, "tier": "core"},

    # ═══════════════ Open: alignment-stage ladders ═══════════════
    # Olmo 3 releases base + each post-training stage (SFT -> DPO -> RLVR).
    # VERIFY every repo id with `python check_models.py` before launching.
    # The 32B post-trained checkpoints are Olmo 3.1. Confirm they descend
    # from the Olmo-3-1125-32B base, or the 32B ladder isn't one model.
    "olmo3_7b_base":     {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3-1025-7B",
                          "params": {"format": "plain"}, "stage": "base", "gpus": 1},
    "olmo3_7b_sft":      {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3-7B-Instruct-SFT",
                          "params": {"format": "chat"}, "stage": "sft", "gpus": 1},
    "olmo3_7b_dpo":      {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3-7B-Instruct-DPO",
                          "params": {"format": "chat"}, "stage": "dpo", "gpus": 1},
    "olmo3_7b_instruct": {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3-7B-Instruct",
                          "params": {"format": "chat"}, "stage": "rlvr", "gpus": 1},

    "olmo3_32b_base":     {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3-1125-32B",
                           "params": {"format": "plain"}, "stage": "base", "gpus": 2},
    "olmo31_32b_sft":     {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3.1-32B-Instruct-SFT",
                           "params": {"format": "chat"}, "stage": "sft", "gpus": 2},
    "olmo31_32b_dpo":     {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3.1-32B-Instruct-DPO",
                           "params": {"format": "chat"}, "stage": "dpo", "gpus": 2},
    "olmo31_32b_instruct": {"kind": "local", "backend": "hf", "model": "allenai/Olmo-3.1-32B-Instruct",
                            "params": {"format": "chat"}, "stage": "rlvr", "gpus": 2},

    # Second family: base vs post-trained (thinking disabled).
    "qwen3_8b_base": {"kind": "local", "backend": "hf", "model": "Qwen/Qwen3-8B-Base",
                      "params": {"format": "plain"}, "stage": "base", "gpus": 1},
    "qwen3_8b":      {"kind": "local", "backend": "hf", "model": "Qwen/Qwen3-8B",
                      "params": {"format": "chat", "enable_thinking": False}, "stage": "post",
                      "gpus": 1},
}

# Format control: base models have no chat template, so they get a plain
# "...\n\nAnswer:" prompt. To check that a base-vs-instruct difference isn't
# just the prompt format, run any chat model with --format plain as well.


def get(key: str) -> dict:
    if key not in MODELS:
        raise SystemExit(f"unknown model '{key}'. Known: {', '.join(MODELS)}")
    return MODELS[key]
