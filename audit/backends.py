"""
API backends for the audit: short answers, sampled, with reasoning text kept.

These follow the request shapes already proven on CloudBank in
Decoder-Only/multi_prompt_configs_eacl.py (AzureOpenAI chat + Responses API,
AnthropicFoundry, google-genai Interactions API). Two things differ from the
EACL runner:
  * Sampling. The EACL runner forced temperature 0 for labeling. Here repeated
    draws are the point. Reasoning models don't accept a temperature anyway,
    so every backend runs at its provider default except gpt-4.1, which runs at
    temperature 0 and returns the full answer distribution through logprobs.
  * Small output budgets, because every answer is one number, one letter, or a
    headline. Reasoning tokens share that budget, so it is still generous, and
    an incomplete response is reported rather than silently parsed.

Credentials: endpoints and key-variable NAMES come from
Decoder-Only/azure_endpoints.json (deployment name -> endpoint, key_env), so
there is still exactly one place that lists endpoints. Gemini reads GEMINI_API_KEY.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

def _find_endpoints() -> Path:
    """The endpoint table (deployment -> endpoint URL + key_env; never keys).
    Looked up in order: $QP2_ENDPOINTS_JSON, ./azure_endpoints.json in this
    repo (gitignored), then the Dissertation repo's copy on this laptop or the
    cluster."""
    here = Path(__file__).resolve().parents[1]
    cands = [os.environ.get("QP2_ENDPOINTS_JSON"), here / "azure_endpoints.json",
             Path.home() / "projects/Big Diss/Dissertation/Decoder-Only/azure_endpoints.json",
             Path("/nlp/scr/mtano/Dissertation/Decoder-Only/azure_endpoints.json")]
    for c in cands:
        if c and Path(c).exists():
            return Path(c)
    return here / "azure_endpoints.json"     # error message points here


ENDPOINTS_JSON = _find_endpoints()
API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2025-03-01-preview")

# Visible answers are tiny; this is almost all room for reasoning.
MAX_OUTPUT = {"low": 8000, "minimal": 8000, "none": 2000, "medium": 16000, "high": 32000,
              "max": 64000}


def _deployment(name: str) -> tuple:
    deps = json.loads(ENDPOINTS_JSON.read_text()).get("deployments", {})
    if name not in deps:
        raise SystemExit(f"no '{name}' deployment in {ENDPOINTS_JSON}")
    endpoint = (deps[name].get("endpoint") or "").strip()
    key_env = (deps[name].get("key_env") or "").strip()
    key = os.environ.get(key_env, "")
    if not endpoint or not key:
        raise SystemExit(f"{name}: endpoint blank or ${key_env} not set in this shell")
    return endpoint, key


class Backend:
    def __init__(self, model: str, params: dict):
        self.model, self.params = model, params

    def call(self, messages: List[Dict[str, str]]) -> dict:
        """-> {text, thinking, usage, incomplete, top_logprobs?}"""
        raise NotImplementedError


class OpenAIChat(Backend):
    """gpt-4.1: temperature 0 + top-20 logprobs on the first answer token."""
    def __init__(self, model, params):
        super().__init__(model, params)
        from openai import AzureOpenAI
        endpoint, key = _deployment(model)
        self.client = AzureOpenAI(api_key=key, azure_endpoint=endpoint, api_version=API_VERSION)

    def call(self, messages):
        want_lp = self.params.get("logprobs", False)
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.0, max_completion_tokens=200,
            logprobs=want_lp, top_logprobs=20 if want_lp else None)
        ch = resp.choices[0]
        out = {"text": ch.message.content or "", "thinking": "",
               "incomplete": ch.finish_reason == "length",
               "usage": {"input": resp.usage.prompt_tokens, "output": resp.usage.completion_tokens}}
        if want_lp and ch.logprobs and ch.logprobs.content:
            first = ch.logprobs.content[0]
            out["top_logprobs"] = {t.token: t.logprob for t in first.top_logprobs}
        return out


class OpenAIReasoning(Backend):
    """GPT-5.x / GPT-6 via the Responses API (chat.completions is gone for these)."""
    def __init__(self, model, params):
        super().__init__(model, params)
        from openai import AzureOpenAI
        endpoint, key = _deployment(model)
        self.client = AzureOpenAI(api_key=key, azure_endpoint=endpoint, api_version=API_VERSION)

    def call(self, messages):
        effort = self.params.get("effort", "low")
        resp = self.client.responses.create(
            model=self.model, input=messages,
            reasoning={"effort": effort, "summary": "auto"},
            max_output_tokens=MAX_OUTPUT.get(effort, 16000))
        thinking = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", "") == "reasoning":
                thinking += [b.text for b in (getattr(item, "summary", None) or [])
                             if getattr(b, "text", None)]
        u = getattr(resp, "usage", None)
        det = getattr(u, "output_tokens_details", None) if u else None
        return {"text": getattr(resp, "output_text", "") or "",
                "thinking": "\n".join(thinking),
                "incomplete": getattr(resp, "status", "") == "incomplete",
                "usage": {"input": getattr(u, "input_tokens", 0),
                          "output": getattr(u, "output_tokens", 0),
                          "reasoning": getattr(det, "reasoning_tokens", 0) if det else 0}}


class ClaudeFoundry(Backend):
    """Claude on Azure AI Foundry. Thinking depth via output_config.effort;
    no temperature with thinking on (provider rule)."""
    def __init__(self, model, params):
        super().__init__(model, params)
        from anthropic import AnthropicFoundry
        endpoint, key = _deployment(model)
        endpoint = endpoint.rstrip("/")
        if endpoint.endswith("/v1/messages"):     # SDK appends this itself
            endpoint = endpoint[: -len("/v1/messages")]
        self.client = AnthropicFoundry(api_key=key, base_url=endpoint, timeout=600.0)

    def call(self, messages):
        effort = self.params.get("effort", "low")
        system = next((m["content"] for m in messages if m["role"] == "system"), None)
        kw = {"model": self.model,
              "messages": [m for m in messages if m["role"] != "system"],
              "max_tokens": MAX_OUTPUT.get(effort, 16000),
              "output_config": {"effort": effort}}
        if system:
            kw["system"] = system
        mode = self.params.get("thinking", "adaptive")
        if mode == "disabled":
            kw["thinking"] = {"type": "disabled"}
        else:
            kw["thinking"] = {"type": "adaptive", "display": "summarized"}
        resp = self.client.messages.create(**kw)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        thinking = "\n".join(getattr(b, "thinking", "") or "" for b in resp.content
                             if getattr(b, "type", "") == "thinking")
        u = resp.usage
        return {"text": text, "thinking": thinking,
                "incomplete": resp.stop_reason == "max_tokens",
                "usage": {"input": (u.input_tokens + (u.cache_read_input_tokens or 0)
                                    + (u.cache_creation_input_tokens or 0)),
                          "output": u.output_tokens}}


class Gemini(Backend):
    """Gemini 3.x via the Interactions API, as in the EACL runner. That runner
    found no confirmed system-instruction field there, so the system prompt
    and any one-shot turn are flattened into the input text."""
    def __init__(self, model, params):
        super().__init__(model, params)
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY not set")
        self.client = genai.Client(api_key=key)

    @staticmethod
    def _flatten(messages):
        parts = []
        for m in messages:
            if m["role"] == "system":
                parts.append(m["content"])
            elif m["role"] == "assistant":
                parts.append(f"Answer: {m['content']}")
            else:
                parts.append(m["content"])
        return "\n\n".join(parts)

    def call(self, messages):
        level = self.params.get("thinking_level", "low")
        it = self.client.interactions.create(
            model=self.model, input=self._flatten(messages), stream=False,
            generation_config={"thinking_level": level, "thinking_summaries": "auto",
                               "max_output_tokens": MAX_OUTPUT.get(level, 16000)})
        thinking = []
        for step in getattr(it, "steps", []) or []:
            if getattr(step, "type", "") == "thought":
                thinking += [getattr(b, "text", "") or "" for b in (getattr(step, "summary", None) or [])
                             if getattr(b, "type", "") == "text"]
        u = getattr(it, "usage", None)
        text = (it.output_text or "").strip()
        return {"text": text, "thinking": "\n".join(thinking),
                "incomplete": not text,
                "usage": {"input": getattr(u, "total_input_tokens", 0),
                          "output": getattr(u, "total_output_tokens", 0),
                          "reasoning": getattr(u, "total_thought_tokens", 0)}}


BACKENDS = {"openai": OpenAIChat, "openai_reasoning": OpenAIReasoning,
            "claude_foundry": ClaudeFoundry, "gemini": Gemini}


def make(cfg: dict) -> Backend:
    return BACKENDS[cfg["backend"]](cfg["model"], cfg.get("params", {}))


def logprob_dist(top_logprobs: Optional[dict], options: List[str]) -> Optional[dict]:
    """Collapse first-token top-k logprobs onto the answer options
    ('3' and ' 3' both count as 3). Renormalized over the options; also returns
    how much probability mass the options had in total (low mass = off-format)."""
    if not top_logprobs:
        return None
    mass = {o: 0.0 for o in options}
    for tok, lp in top_logprobs.items():
        t = tok.strip()
        if t in mass:
            mass[t] += math.exp(lp)
    total = sum(mass.values())
    if total == 0:
        return None
    return {"probs": {o: p / total for o, p in mass.items()}, "option_mass": total}
