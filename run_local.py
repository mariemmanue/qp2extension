#!/usr/bin/env python3
"""
Score the audit with an open model on a GPU node (answer log-probabilities).

    python run_local.py olmo3_7b_instruct --limit 20         # smoke test
    python run_local.py olmo3_7b_instruct                    # everything
    python run_local.py olmo3_7b_instruct --format plain --tag plainfmt   # format control

Output: results/<model>[_tag].jsonl, one row per trial (sample = 0). Each row
has, per question, the argmax answer and the full option distribution.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from audit import models, runio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--format", choices=["chat", "plain"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--repo", help="override the HF repo (debugging with a small model)")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    cfg = dict(models.get(args.model))
    if cfg["kind"] != "local":
        raise SystemExit(f"{args.model} is an API model: use run_api.py")
    if args.repo:
        cfg["model"] = args.repo
        args.tag = args.tag or "debug"
    fmt = args.format or cfg["params"].get("format", "chat")
    trials = runio.select(runio.load_trials(), args.families, "core", args.limit)
    path = runio.out_path(args.model, args.tag)
    done = runio.done_keys(path)
    todo = [t for t in trials if (t["trial_id"], 0) not in done]
    print(f"{args.model} ({cfg['model']}, format={fmt}): {len(todo):,} trials "
          f"({len(done):,} done) -> {path}", flush=True)
    if not todo:
        return

    from audit.local import Scorer
    scorer = Scorer(cfg["model"], fmt=fmt, dtype=args.dtype,
                    enable_thinking=cfg["params"].get("enable_thinking"))

    # Length-sorted batches waste less compute on padding.
    scored = sorted(todo, key=lambda t: sum(len(m["content"]) for m in t["messages"]))

    with path.open("a") as fh:
        def write(t, extra):
            row = {"model": args.model, "repo": cfg["model"], "format": fmt,
                   "trial_id": t["trial_id"], "family": t["family"], "sample": 0,
                   "item_ids": t["item_ids"], "config": t["config"], "questions": t["questions"],
                   "error": None, "time": datetime.now(timezone.utc).isoformat(), **extra}
            fh.write(json.dumps(row) + "\n")

        for i, batch in enumerate(runio.chunks(scored, args.batch_size), 1):
            for t, r in zip(batch, scorer.score_batch(batch)):
                write(t, r)
            fh.flush()
            if i % 50 == 0:
                print(f"  {min(i * args.batch_size, len(scored)):,}/{len(scored):,}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
