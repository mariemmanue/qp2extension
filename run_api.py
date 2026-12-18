#!/usr/bin/env python3
"""
Run the audit on an API model. Resumable: completed (trial, sample) pairs are
skipped; errored rows are retried.

    python run_api.py gpt6_sol_low --estimate            # call counts + input tokens, no calls
    python run_api.py gpt6_sol_low --limit 20            # smoke test across families
    python run_api.py gpt6_sol_low                       # everything for its tier
    python run_api.py gpt6_sol_low --families core overt --samples 5 --workers 8

Output: results/<model>.jsonl, one row per (trial, sample).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from audit import models, runio
from audit.parse import parse


def estimate(cfg, trials, samples):
    n_calls = len(trials) * samples
    in_chars = sum(sum(len(m["content"]) for m in t["messages"]) for t in trials) * samples
    print(f"{cfg['model']}: {len(trials)} trials x {samples} samples = {n_calls:,} calls")
    print(f"  input  ~ {in_chars / 4 / 1e6:.2f}M tokens (chars/4)")
    print("  output = visible answer (~5 tokens) + reasoning; reasoning per call is model-"
          "and effort-dependent. Run --limit 30 first and read the 'usage' fields to measure it.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--samples", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="", help="suffix for the results file")
    ap.add_argument("--estimate", action="store_true")
    args = ap.parse_args()

    cfg = models.get(args.model)
    if cfg["kind"] != "api":
        raise SystemExit(f"{args.model} is a local model: use run_local.py")
    samples = args.samples or cfg.get("samples", 3)
    trials = runio.select(runio.load_trials(), args.families, cfg.get("tier", "core"), args.limit)

    if args.estimate:
        estimate(cfg, trials, samples)
        return

    from audit.backends import logprob_dist, make
    backend = make(cfg)
    path = runio.out_path(args.model, args.tag)
    done = runio.done_keys(path)
    todo = [(t, s) for t in trials for s in range(samples) if (t["trial_id"], s) not in done]
    random.Random(0).shuffle(todo)          # spread load and any drift across conditions
    print(f"{args.model}: {len(todo):,} calls to make ({len(done):,} already done) -> {path}")

    lock = threading.Lock()
    fh = path.open("a")

    def work(t, s):
        row = {"model": args.model, "deployment": cfg["model"], "params": cfg.get("params", {}),
               "trial_id": t["trial_id"], "family": t["family"], "sample": s,
               "item_ids": t["item_ids"], "config": t["config"],
               "questions": t["questions"]}
        for attempt in range(6):
            try:
                r = backend.call(t["messages"])
                row.update(r)
                row["answers"] = parse(r["text"], t["questions"])
                if "top_logprobs" in r and len(t["questions"]) == 1:
                    opts = ([str(i) for i in range(1, 8)]
                            if t["questions"][0]["answer_type"] == "likert7" else list("ABCD"))
                    row["dists"] = [logprob_dist(r["top_logprobs"], opts)]
                row["error"] = None
                break
            except Exception as e:           # rate limits, timeouts, transient 5xx
                row["error"] = f"{type(e).__name__}: {e}"[:500]
                time.sleep(min(60, 2 ** attempt + random.random()))
        row["time"] = datetime.now(timezone.utc).isoformat()
        with lock:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        return row

    n_err = n_unparsed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(work, t, s) for t, s in todo]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            n_err += bool(r["error"])
            n_unparsed += (not r["error"]) and any(a is None for a in r.get("answers", []))
            if i % 200 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,}  errors={n_err}  unparsed={n_unparsed}", flush=True)
    fh.close()
    if n_err:
        print(f"{n_err} calls failed after retries; re-run the same command to retry them.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
