"""Recheck all trajectory records before paired, per-instance reporting."""

import argparse
import csv
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean, median, stdev

from .calibrate import DEFAULT_MAPS, write_csv
from .model import replay
from .run import checked_result, instance_hash
from .schedule import read_map
from .uatr_study import ARMS


def verify(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    with (folder / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    if len(raw) != len(plan["jobs"]):
        raise ValueError("Wait for all trials before reporting")
    maps = {p.stem: read_map(p, Random(1)) for p in DEFAULT_MAPS}
    digests = {k: instance_hash(v) for k, v in maps.items()}
    paired = {}
    for job, line in zip(plan["jobs"], raw):
        path = folder / "trials" / f"{job['trial']:04}.json"
        r = json.loads(path.read_text(encoding="utf-8"))
        if any(r[k] != v for k, v in job.items()) or line != {
            k: str(v) for k, v in r.items() if k not in ("sequence", "teams")
        }:
            raise ValueError(f"Changed trial or CSV at {path}")
        name, seed, arm = r["instance"], r["seed"], r["arm"]
        pts = maps[name]
        if (
            r["instance_hash"] != digests[name]
            or r["task_size"] != len(pts)
            or r["instance_seed"] != 1
            or r["seed"] != r["repeat"]
            or (r["actor"], r["train_fraction"]) != ARMS[arm]
        ):
            raise ValueError(f"Trial identity changed at {path}")
        if len(r["sequence"]) != len(r["teams"]) or not all(
            0 <= i < len(pts) for i in r["sequence"]
        ):
            raise ValueError(f"Invalid solution at {path}")
        seq = [
            replace(pts[i], assigned=tuple(team))
            for i, team in zip(r["sequence"], r["teams"])
        ]
        sol = replay(seq, pts)
        if (
            sol is None
            or checked_result(pts, sol).score != r["area"]
            or any(a.assigned != b.assigned for a, b in zip(seq, sol.seq))
        ):
            raise ValueError(f"Invalid replay at {path}")
        if not (
            0 <= r["training_seconds"] <= r["elapsed_seconds"]
            and isfinite(r["elapsed_seconds"])
        ):
            raise ValueError(f"Invalid timing at {path}")
        if (name, seed, arm) in paired:
            raise ValueError("Duplicate seed")
        paired[name, seed, arm] = r
    seeds = sorted({k[1] for k in paired})
    if set(paired) != {(name, i, arm) for name in maps for i in seeds for arm in ARMS}:
        raise ValueError("Incomplete paired design")
    for (name, i, _), r in paired.items():
        if r["budget_seconds"] != paired[name, i, "batch"]["budget_seconds"]:
            raise ValueError("Mismatched budgets")
    return paired, maps, seeds


def report(folder):
    paired, maps, seeds = verify(folder)
    wide = []
    summary = []
    for arm in ARMS:
        for name in maps:
            rows = [paired[name, i, arm] for i in seeds]
            data = [r["area"] for r in rows]
            diffs = [r["area"] - paired[name, r["seed"], "batch"]["area"] for r in rows]
            wide.append(
                dict(
                    arm=arm,
                    instance=name,
                    task_size=rows[0]["task_size"],
                    instance_no=rows[0]["instance_no"],
                    runs=len(rows),
                    **{f"area_{r['repeat']}": r["area"] for r in rows},
                    mean_area=mean(data),
                    std_area=stdev(data) if len(rows) > 1 else "",
                    diff_vs_batch=mean(diffs),
                    mean_generations=mean(r["generations"] for r in rows),
                    mean_training_s=mean(r["training_seconds"] for r in rows),
                )
            )
        for size in ("all", 30, 60):
            groups = [
                x
                for x in wide
                if x["arm"] == arm and (size == "all" or x["task_size"] == size)
            ]
            rows = [paired[g["instance"], i, arm] for g in groups for i in seeds]
            diff = [x["diff_vs_batch"] for x in groups]
            runs = [
                r["area"] - paired[r["instance"], r["seed"], "batch"]["area"]
                for r in rows
            ]
            row = dict(
                arm=arm,
                task_size=size,
                maps=len(groups),
                trials=len(rows),
                mean_area=mean(g["mean_area"] for g in groups),
                mean_diff=mean(diff),
                median_map_diff=median(diff),
                wins=sum(d > 0 for d in diff),
                ties=diff.count(0),
                losses=sum(d < 0 for d in diff),
                pair_wins=sum(d > 0 for d in runs),
                pair_ties=runs.count(0),
                pair_losses=sum(d < 0 for d in runs),
                mean_generations=mean(r["generations"] for r in rows),
                zero_gens=sum(not r["generations"] for r in rows),
                mean_updates=mean(r["updates"] for r in rows),
                mean_training_s=mean(r["training_seconds"] for r in rows),
                mean_elapsed_s=mean(r["elapsed_seconds"] for r in rows),
                max_overrun_s=max(
                    r["elapsed_seconds"] - r["budget_seconds"] for r in rows
                ),
            )
            summary.append(row)
    write_csv(folder / "by_map.csv", wide)
    write_csv(folder / "summary.csv", summary)
    print(f"Replayed {len(paired)} trials on {len(maps)} maps.")
    for row in summary:
        if row["task_size"] == "all":
            print(
                f"{row['arm']:10} area={row['mean_area']:.2f} diff={row['mean_diff']:+.2f} "
                f"maps W/T/L={row['wins']}/{row['ties']}/{row['losses']}"
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
