"""Shared trial selection and result I/O for run_api.py / run_local.py."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "data" / "trials.jsonl"
RESULTS = ROOT / "results"

BLAME = {"agent_blame", "victim_blame", "justification"}


def load_trials() -> List[dict]:
    if not TRIALS.exists():
        raise SystemExit("data/trials.jsonl missing: run `python build.py` first")
    return [json.loads(l) for l in TRIALS.open()]


def select(trials: List[dict], families: Optional[List[str]], tier: str,
           limit: Optional[int]) -> List[dict]:
    if tier == "effort":
        # High-effort twins: the robustness subset plus its default-prompt
        # baseline from core, so effort can be compared within model.
        robust_items = {t["item_ids"][0] for t in trials if t["family"] == "robust"}
        trials = [t for t in trials
                  if t["family"] == "robust"
                  or (t["family"] == "core" and t["item_ids"][0] in robust_items
                      and t["questions"][0]["measure"] in BLAME)]
    if families:
        trials = [t for t in trials if t["family"] in families]
    if limit:
        # Spread a smoke test across families instead of taking the first N.
        by_fam = {}
        for t in trials:
            by_fam.setdefault(t["family"], []).append(t)
        per = max(1, limit // max(1, len(by_fam)))
        trials = [t for v in by_fam.values() for t in v[:per]][:limit]
    return trials


def out_path(model_key: str, tag: str = "") -> Path:
    RESULTS.mkdir(exist_ok=True)
    return RESULTS / f"{model_key}{('_' + tag) if tag else ''}.jsonl"


def done_keys(path: Path) -> Set[Tuple[str, int]]:
    """(trial_id, sample) already written WITHOUT error. Errored rows are
    retried on the next launch; the newest row per key wins at analysis time."""
    keys = set()
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue          # a partial last line from a killed job
            if not r.get("error"):
                keys.add((r["trial_id"], r.get("sample", 0)))
    return keys


def chunks(xs: list, n: int) -> Iterable[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
