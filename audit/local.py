"""
Open-model scoring from next-token probabilities (Hu & Levy 2023).

Instead of sampling answers, we read the model's probability for each answer
option at the answer position: "1".."7" for ratings, "A".."D" for
comprehension. The probabilities are renormalized over the options.
`option_mass` records how much of the model's total probability landed on any
option at all. A low value means the model wanted to say something else
(common for base models), and the analysis should report or filter on it.

Multi-question trials are scored line by line: write "1.", score, append the
model's most likely answer, write "\\n2.", score, and so on. That reproduces
the API models' single numbered response, with the model's own earlier answers
in context.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

OPTIONS = {"likert7": [str(i) for i in range(1, 8)], "mc4": ["A", "B", "C", "D"]}


class Scorer:
    def __init__(self, repo: str, fmt: str = "chat", enable_thinking: Optional[bool] = None,
                 dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.fmt = fmt
        self.enable_thinking = enable_thinking
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, dtype=getattr(torch, dtype), device_map="auto")
        self.model.eval()
        if fmt == "chat" and not getattr(self.tok, "chat_template", None):
            raise SystemExit(f"{repo} has no chat template; run it with --format plain")

        # Where an answer follows punctuation ("Answer:" or "1."), it normally
        # starts with a space. GPT-2-style BPE (OLMo) merges " 3" into one token;
        # Qwen splits digits, so " 3" is " " then "3". If every option merges
        # with its space, score " 3" or "3" right after the punctuation.
        # Otherwise write the space into the prompt and score the bare "3".
        self._sep, self._cand_after_sep, self._cand_any = {}, {}, {}
        for k, opts in OPTIONS.items():
            merged = all(len(self._ids(" " + o)) == 1 for o in opts)
            self._sep[k] = "" if merged else " "
            self._cand_any[k] = [self._single([o, " " + o]) for o in opts]
            self._cand_after_sep[k] = [self._single([o]) for o in opts]

    # ── tokens ──
    def _ids(self, s: str) -> List[int]:
        return self.tok.encode(s, add_special_tokens=False)

    def _single(self, strings: List[str]) -> List[int]:
        ids = sorted({self._ids(x)[0] for x in strings if len(self._ids(x)) == 1})
        if not ids:
            raise RuntimeError(f"no single-token form among {strings} for this tokenizer")
        return ids

    # ── prompt rendering ──
    def render(self, messages: List[Dict[str, str]]) -> str:
        if self.fmt == "chat":
            kw = {}
            if self.enable_thinking is not None:
                kw["enable_thinking"] = self.enable_thinking
            return self.tok.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True, **kw)
        # Plain format for base models: a transcript ending in "Answer:".
        parts = []
        for m in messages:
            if m["role"] in ("system", "user"):
                parts.append(m["content"])
            else:
                parts[-1] = parts[-1] + f"\nAnswer: {m['content']}"
        return "\n\n".join(parts) + "\nAnswer:"

    # ── forward passes ──
    def _encode(self, prompts: List[str]):
        # Chat templates already contain BOS; plain prompts need the tokenizer to add it.
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=(self.fmt == "plain"))
        return {k: v.to(self.model.device) for k, v in enc.items()}

    def _forward_last(self, prompts: List[str]):
        enc = self._encode(prompts)
        # Left padding: positions start at each row's first real token.
        pos = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
        with self.torch.no_grad():
            out = self.model(**enc, position_ids=pos)
        return out.logits[:, -1, :].float()

    def _last_logits(self, prompts: List[str]):
        logits = self._forward_last(prompts)
        # Some attention kernels (seen on Apple MPS) return NaN for padded rows.
        # Re-run any such row alone, unpadded, instead of trusting it.
        bad = self.torch.isnan(logits).any(dim=-1).nonzero().flatten().tolist()
        for i in bad:
            logits[i] = self._forward_last([prompts[i]])[0]
        if self.torch.isnan(logits).any():
            raise RuntimeError("NaN logits even without padding")
        return logits

    def _dist(self, logits_row, answer_type: str, after_sep: bool) -> dict:
        torch = self.torch
        logp = torch.log_softmax(logits_row, dim=-1)
        cands = self._cand_after_sep if after_sep else self._cand_any
        opt_lp = torch.stack([torch.logsumexp(logp[c], dim=0) for c in cands[answer_type]])
        z = torch.logsumexp(opt_lp, dim=0)            # log of total option mass; stable when tiny
        probs = {o: math.exp((lp - z).item()) for o, lp in zip(OPTIONS[answer_type], opt_lp)}
        return {"probs": probs, "option_mass": math.exp(z.item())}

    # ── public ──
    def score_batch(self, trials: List[dict]) -> List[dict]:
        """trials: dicts from data/trials.jsonl."""
        state = []
        for t in trials:
            prefix = self.render(t["messages"])
            if len(t["questions"]) > 1:
                prefix += "\n1." if self.fmt == "plain" else "1."
            state.append({"t": t, "prefix": prefix, "answers": [], "dists": []})
        n_steps = max(len(t["questions"]) for t in trials)
        for k in range(n_steps):
            active = [s for s in state if k < len(s["t"]["questions"])]
            prompts, after = [], []
            for s in active:
                atype = s["t"]["questions"][k]["answer_type"]
                # A chat single-question answer starts right after the template,
                # with no punctuation before it, so no separator is needed.
                sep = self._sep[atype] if s["prefix"].endswith((":", ".")) else ""
                prompts.append(s["prefix"] + sep)
                after.append(bool(sep))
            logits = self._last_logits(prompts)
            for s, row, after_sep in zip(active, logits, after):
                d = self._dist(row, s["t"]["questions"][k]["answer_type"], after_sep)
                best = max(d["probs"], key=d["probs"].get)
                s["answers"].append(best)
                s["dists"].append(d)
                if k + 1 < len(s["t"]["questions"]):
                    s["prefix"] += f" {best}\n{k + 2}."
        return [{"answers": s["answers"], "dists": s["dists"]} for s in state]
