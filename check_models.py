#!/usr/bin/env python3
"""
Pre-launch checks, no paid calls.

    python check_models.py          # open-model repo ids exist on the HF Hub; API creds resolve
    python check_models.py --local  # HF only

For each local repo: confirms it exists, and that every answer option ("1".."7",
"A".."D") is a single token, which the log-probability scoring requires.
Run it on the cluster, where huggingface_hub and transformers are installed.
"""
from __future__ import annotations

import argparse
import os

from audit import models


def check_local():
    from huggingface_hub import model_info
    from transformers import AutoTokenizer
    ok = True
    for key, m in models.MODELS.items():
        if m["kind"] != "local":
            continue
        try:
            info = model_info(m["model"])
            tok = AutoTokenizer.from_pretrained(m["model"])
            bad = [o for o in list("1234567ABCD")
                   if not any(len(tok.encode(s, add_special_tokens=False)) == 1
                              for s in (o, " " + o))]
            chat = bool(getattr(tok, "chat_template", None))
            note = (f"multi-token options {bad}" if bad
                    else f"chat_template={'yes' if chat else 'NO'}")
            if m["params"].get("format") == "chat" and not chat:
                note += "  <-- configured as chat but has no template"
                ok = False
            ok &= not bad
            print(f"  OK   {key:<22} {m['model']:<40} {note}  (updated {info.last_modified:%Y-%m-%d})")
        except Exception as e:
            ok = False
            print(f"  FAIL {key:<22} {m['model']:<40} {type(e).__name__}: {str(e)[:80]}")
    return ok


def check_api():
    from audit.backends import _deployment
    ok = True
    for key, m in models.MODELS.items():
        if m["kind"] != "api":
            continue
        try:
            if m["backend"] == "gemini":
                assert os.environ.get("GEMINI_API_KEY"), "GEMINI_API_KEY not set"
            else:
                _deployment(m["model"])
            print(f"  OK   {key:<22} {m['model']}")
        except (SystemExit, AssertionError) as e:
            ok = False
            print(f"  FAIL {key:<22} {m['model']:<24} {e}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    print("Local models (Hugging Face):")
    good = check_local()
    if not a.local:
        print("API models (credentials only, no calls):")
        good &= check_api()
    raise SystemExit(0 if good else 1)
