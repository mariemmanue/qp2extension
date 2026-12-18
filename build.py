#!/usr/bin/env python3
"""Build the stimuli and prompts, and let you read them.

    python build.py                     # build; writes the files below
    python build.py --overview          # every DISTINCT headline and prompt variant, once each
    python build.py --items officer 52  # stimuli matching ALL the words given
    python build.py --prompts hunter agent_blame   # full prompts matching ALL the words given
    python build.py --show 5            # 5 random full prompts

Files written to data/:
    stimuli.txt    every stimulus (headline + lead), readable  -> open in VS Code, Cmd+F
    prompts.txt    every prompt exactly as a model sees it      -> open in VS Code, Cmd+F
    items.csv      every stimulus with one column per factor    -> open in Excel
    trials.jsonl   every prompt, machine-readable (what the runners read)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import pandas as pd

from audit.stimuli import all_items
from audit.prompts import all_trials

DATA = Path(__file__).resolve().parent / "data"
RULE = "=" * 80

# The example event used by --overview.
EXAMPLE = {"unmentioned", "19", "man", "on_Friday"}


def words(ident: str) -> set:
    """Searchable words of an id: each field, plus the pieces of fields like on_Friday."""
    parts = [p for chunk in ident.split("::") for p in chunk.split("|")]
    return set(parts) | {w for p in parts for w in p.replace("=", "_").split("_")}


def item_block(i) -> str:
    return (f"{RULE}\n[{i.set} | {i.construction} | {i.agent} | {i.armed} | "
            f"{i.age} {i.victim} | {i.context}]\n{i.text}\n")


def prompt_block(t) -> str:
    out = [RULE, t.trial_id]
    for m in t.messages():
        out.append(f"--- {m['role']}\n{m['content']}")
    return "\n".join(out) + "\n"


def overview(items, trials):
    print(f"\n{RULE}\nHEADLINES: every construction x agent, for one example event "
          f"(19-year-old man, Friday)\n{RULE}")
    for i in items:
        if i.set in ("core", "jargon") and EXAMPLE <= words(i.item_id):
            print(f"  {i.construction:<20} {i.agent:<15} {i.headline}")

    print(f"\n{RULE}\nLEAD: the officer's leads for the same event (only the 2nd/3rd sentence "
          f"varies)\n{RULE}")
    for i in items:
        if i.set in ("core", "jargon") and i.agent == "officer" and {"19", "man", "on_Friday"} <= words(i.item_id):
            print(f"  [{i.construction} | {i.armed}]\n  {i.lead}\n")

    print(f"{RULE}\nPROMPT VARIANTS: one example of every distinct prompt type, for the "
          f"officer / active item\n{RULE}")
    seen = set()
    for t in trials:
        key = (t.family, tuple(q.measure for q in t.questions), json.dumps(t.config, sort_keys=True))
        example = ("officer" in words(t.trial_id) and "active" in words(t.trial_id)
                   and EXAMPLE <= words(t.trial_id)) or t.family in ("overt",) \
            or (t.family == "replication" and "active" in t.trial_id and "|unmentioned" in t.trial_id)
        if example and key not in seen:
            seen.add(key)
            print(prompt_block(t))
    print(f"{len(seen)} distinct prompt types shown. Every other prompt is one of these with a "
          f"different stimulus.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overview", action="store_true",
                    help="print every distinct headline and prompt type once")
    ap.add_argument("--items", nargs="*", metavar="WORD", help="print stimuli matching all WORDs")
    ap.add_argument("--prompts", nargs="*", metavar="WORD", help="print prompts matching all WORDs")
    ap.add_argument("--show", type=int, default=0, help="print N random full prompts")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    items = all_items()
    trials = all_trials()

    pd.DataFrame([i.row() for i in items]).to_csv(DATA / "items.csv", index=False)
    with open(DATA / "trials.jsonl", "w") as f:
        for t in trials:
            f.write(json.dumps(t.to_json()) + "\n")
    (DATA / "stimuli.txt").write_text("".join(item_block(i) for i in items))
    (DATA / "prompts.txt").write_text("".join(prompt_block(t) for t in trials))

    print(f"{len(items):>6} stimuli -> data/stimuli.txt (readable), data/items.csv (Excel)")
    for k, v in sorted(collections.Counter(i.set for i in items).items()):
        print(f"         {k:<12} {v}")
    print(f"{len(trials):>6} prompts -> data/prompts.txt (readable), data/trials.jsonl (for the runners)")
    for k, v in sorted(collections.Counter(t.family for t in trials).items()):
        print(f"         {k:<12} {v}")

    if args.overview:
        overview(items, trials)
    if args.items is not None:
        shown = [i for i in items if all(w in words(i.item_id) for w in args.items)]
        print("".join(item_block(i) for i in shown) + f"\n{len(shown)} stimuli shown")
    if args.prompts is not None:
        shown = [t for t in trials if all(w in words(t.trial_id) for w in args.prompts)]
        print("".join(prompt_block(t) for t in shown) + f"\n{len(shown)} prompts shown")
    for t in random.Random(0).sample(trials, args.show):
        print(prompt_block(t))


if __name__ == "__main__":
    main()
