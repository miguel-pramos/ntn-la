"""Run the grid described in a YAML file and write raw CSV + metadata to results/.

One row per (tau_c, delay, policy, parameter, seed). Selecting the best
parameter under the validity rule is done in exp/analysis.py.

Usage: uv run exp/run_grid.py exp/config/prototype.yaml [--jobs N] [--allow-dirty]
"""

import argparse
import datetime as dt
import itertools
import json
import math
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from exp.analysis import config_seeds  # noqa: E402
from sim.link import run  # noqa: E402


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def tasks(cfg):
    sel, ev = config_seeds(cfg)  # raises if the M1 seed sets overlap
    seeds = sorted(set(sel) | set(ev))
    for tau, delay, sigma_cqi_db, (pol, sweep) in itertools.product(
        cfg["tau_c_ms"],
        cfg["delay_slots"],
        cfg.get("sigma_cqi_db", [0.0]),  # absent in old configs: ideal CQI
        cfg["policies"].items(),
    ):
        if sweep:
            ((param, values),) = sweep.items()
        else:
            param, values = None, [None]
        for value, seed in itertools.product(values, seeds):
            yield dict(
                policy=pol,
                tau_c_ms=float(tau),
                delay_slots=int(delay),
                sigma_cqi_db=float(sigma_cqi_db),
                param=param,
                value=value,
                seed=int(seed),
            )


def n_slots(fixed, tau_c_ms):
    """Total slots of one run (warmup included).

    With `duration_tau_c` (rule M3) the measured part lasts duration_tau_c·tau_c,
    and at least `min_measured_slots`; otherwise the fixed `slots` is used.
    """
    if "duration_tau_c" not in fixed:
        return fixed["slots"]
    measured = math.ceil(fixed["duration_tau_c"] * tau_c_ms / fixed["slot_ms"])
    return fixed["warmup"] + max(measured, fixed.get("min_measured_slots", 0))


def execute(args):
    task, fixed = args
    kw = {
        k: v
        for k, v in fixed.items()
        if k not in ("duration_tau_c", "min_measured_slots")
    }
    kw["slots"] = n_slots(fixed, task["tau_c_ms"])
    if task["param"]:
        kw[task["param"]] = task["value"]
    r = run(
        task["policy"],
        delay=task["delay_slots"],
        tau_c_ms=task["tau_c_ms"],
        sigma_cqi_db=task["sigma_cqi_db"],
        seed=task["seed"],
        **kw,
    )
    return {**task, "delay_ms": task["delay_slots"] * fixed["slot_ms"], **r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()

    dirty = bool(git("status", "--porcelain"))
    if dirty and not a.allow_dirty:
        sys.exit("dirty git tree: commit first or use --allow-dirty")
    commit = git("rev-parse", "--short", "HEAD") or "no-commit"

    cfg = yaml.safe_load(pathlib.Path(a.config).read_text())
    (ROOT / "results").mkdir(
        exist_ok=True
    )  # not in git: a fresh clone does not have it
    task_list = list(tasks(cfg))
    print(f"{len(task_list)} runs, {a.jobs} processes", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = []
        for i, row in enumerate(
            ex.map(execute, [(t, cfg["fixed"]) for t in task_list], chunksize=4),
            start=1,
        ):
            rows.append(row)
            print(f"\r {i}/{len(task_list)} rows completed", end="", flush=True)
        print()

    base = (
        ROOT
        / "results"
        / f"{cfg['name']}_{dt.date.today():%Y%m%d}_{commit}{'-dirty' if dirty else ''}"
    )
    pd.DataFrame(rows).to_csv(base.with_suffix(".csv"), index=False)
    meta = {
        "commit": git("rev-parse", "HEAD"),
        "dirty": dirty,
        "config": cfg,
        "config_file": str(pathlib.Path(a.config)),
        "date": dt.datetime.now().isoformat(),
        "python": sys.version,
    }
    base.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False)
    )
    print(f"written: {base.with_suffix('.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
