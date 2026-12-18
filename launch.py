#!/usr/bin/env python3
"""
Write run_jobs.sh with one nlprun job per model, then run it yourself:

    python launch.py olmo3_7b_base olmo3_7b_sft olmo3_7b_dpo olmo3_7b_instruct
    python launch.py api            # every core-tier API model
    python launch.py local          # every local model
    python launch.py gpt6_sol_low --smoke   # 20-trial smoke test
    bash run_jobs.sh

Run from the repo root on the cluster (default /nlp/scr/mtano/qp2extension; set QP2_CLUSTER_DIR to change). Same
convention as Decoder-Only/launch.py: nlprun started from Python fails on the
cluster, so this writes a script instead of submitting.

API keys: the values of AZURE_OPENAI_API_KEY (or whatever key_env the JSON
names) and GEMINI_API_KEY are copied from your shell into the job, because
nlprun jobs don't inherit your environment. run_jobs.sh therefore contains
secrets: it is chmod 600 and listed in .gitignore.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import stat
from pathlib import Path

from audit import models

HERE = Path(__file__).resolve().parent
BASE_DIR = os.environ.get("QP2_CLUSTER_DIR", "/nlp/scr/mtano/qp2extension")   # repo clone on the cluster
CONDA = ". /nlp/scr/mtano/miniconda3/etc/profile.d/conda.sh && conda activate cgedit"
from audit.backends import ENDPOINTS_JSON as ENDPOINTS


def job_env(cfg) -> list:
    if cfg["kind"] == "local":
        return []
    if cfg["backend"] == "gemini":
        names = ["GEMINI_API_KEY"]
    else:
        dep = json.loads(ENDPOINTS.read_text())["deployments"][cfg["model"]]
        names = [dep["key_env"]]
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"{cfg['model']}: set {', '.join(missing)} in this shell first")
    return [(n, os.environ[n]) for n in names]


def flags(cfg) -> str:
    if cfg["kind"] == "api":
        return "-q jag -p standard -r 16G -c 4"
    g = cfg.get("gpus", 1)
    return f"-g {g} -q sphinx -p standard -r {100 * g}G -c 4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="model keys, or 'api' / 'local' / 'effort'")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    keys = []
    for t in a.targets:
        if t == "api":
            keys += [k for k, m in models.MODELS.items() if m["kind"] == "api" and m["tier"] == "core"]
        elif t == "effort":
            keys += [k for k, m in models.MODELS.items() if m.get("tier") == "effort"]
        elif t == "local":
            keys += [k for k, m in models.MODELS.items() if m["kind"] == "local"]
        else:
            models.get(t)
            keys.append(t)

    lines = ["#!/bin/bash", "set -e", f"cd {BASE_DIR}", "mkdir -p results/slurm"]
    for k in keys:
        cfg = models.MODELS[k]
        runner = "run_api.py" if cfg["kind"] == "api" else "run_local.py"
        extra = " --limit 20 --tag smoke" if a.smoke else ""
        exports = " && ".join(f"export {n}={shlex.quote(v)}" for n, v in job_env(cfg))
        cmd = " && ".join(x for x in [f"cd {BASE_DIR}", CONDA, exports,
                                      f"python {runner} {k}{extra}"] if x)
        name = f"qp2_{k}{'_smoke' if a.smoke else ''}"
        lines.append(f"nlprun {flags(cfg)} -n {name} "
                     f"-o results/slurm/{name}.out {shlex.quote(cmd)}")
        print(f"  {name:<34} {flags(cfg)}")

    out = HERE / "run_jobs.sh"
    out.write_text("\n".join(lines) + "\n")
    out.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    print(f"wrote {out} ({len(keys)} jobs). Check it, then: bash run_jobs.sh")


if __name__ == "__main__":
    main()
