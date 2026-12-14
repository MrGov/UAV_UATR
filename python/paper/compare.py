"""Paired EDA-UATR and external solver trials with auditable trajectories."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean

from .baselines import BASELINES
from .baselines.common import POLICIES
from .baselines.settings import settings
from .calibrate import HERE, load_design, write_csv
from .run import INSTANCE_COLUMNS, result_row, instance_hash
from .schedule import read_map
from .solver import Parameters


def summarize(rows, eda="full"):
    areas = defaultdict(list)
    zero = defaultdict(int)
    instances = {}
    for row in rows:
        key = (row["map"], row["instance_hash"])
        instances[key] = {k: row[k] for k in INSTANCE_COLUMNS if k in row}
        areas[key, row["variant"]].append(row["area"])
        zero[key, row["variant"]] += int(row["generations"] == 0)
    paired, summary = [], []
    for method in BASELINES:
        differences = []
        for key in instances:
            full = mean(areas[key, eda])
            other = mean(areas[key, method])
            differences.append(full - other)
            paired.append(
                dict(
                    **instances[key],
                    map=key[0],
                    instance_hash=key[1],
                    baseline=method,
                    eda_variant=eda,
                    baseline_policy=rows[0].get("baseline_policy", "random"),
                    eda_zero_gens=zero[key, eda],
                    baseline_zero_gens=zero[key, method],
                    eda_mean=full,
                    baseline_mean=other,
                    eda_minus_baseline=full - other,
                )
            )
        summary.append(
            dict(
                baseline=method,
                maps=len(instances),
                mean_difference=mean(differences),
                eda_variant=eda,
                baseline_policy=rows[0].get("baseline_policy", "random"),
                eda_zero_gens=sum(zero[d, eda] for d in instances),
                baseline_zero_gens=sum(zero[d, method] for d in instances),
                eda_wins=sum(d > 0 for d in differences),
                ties=differences.count(0),
                eda_losses=sum(d < 0 for d in differences),
            )
        )
    return paired, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", required=True, type=Path)
    parser.add_argument("--instance-seed", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--config", default="C01", help="EDA-UATR design row")
    parser.add_argument("--design", type=Path, default=HERE / "calibration_L27.csv")
    parser.add_argument(
        "--baseline-population", type=int, help="Override all paper population sizes"
    )
    parser.add_argument("--baseline-policy", choices=POLICIES, default="random")
    parser.add_argument("--eda-variant", choices=("full", "enhanced"), default="full")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--seconds", type=float)
    budget.add_argument("--iterations", type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate optimization seeds")
    if args.iterations is not None and args.iterations < 1:
        parser.error("Iterations must be positive")
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        parser.error("Seconds must be finite and positive")
    configs = load_design(args.design)
    if args.config not in configs or (
        args.baseline_population is not None and args.baseline_population < 2
    ):
        parser.error("Unknown design row or baseline population < 2")
    rng, seen, plan = Random(2026), set(), []
    for path in args.maps:
        points = read_map(path, Random(args.instance_seed))
        digest = instance_hash(points)
        if digest in seen:
            parser.error(f"Duplicate instance: {path}")
        seen.add(digest)
        seconds = None if args.iterations else args.seconds or 2.0 * len(points)
        for repeat, seed in enumerate(args.seeds, 1):
            methods = [args.eda_variant, *BASELINES]
            rng.shuffle(methods)
            for method in methods:
                plan.append((path, points, repeat, seed, method, seconds))
    print(
        f"{len(plan)} trials, total time budget {sum(job[-1] or 0 for job in plan)} s"
        if not args.iterations
        else f"{len(plan)} trials x {args.iterations} iterations"
    )
    if args.dry_run:
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new output directory to preserve previous runs")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output / "paths.jsonl").open("x", encoding="utf-8") as stream:
        for i, (path, points, repeat, seed, method, seconds) in enumerate(plan, 1):
            params = (
                configs[args.config]
                if method == args.eda_variant
                else Parameters(
                    population=args.baseline_population
                    or settings(method, points)["population"]
                )
            )
            row = result_row(
                path,
                points,
                args.instance_seed,
                seed,
                method,
                params,
                args.iterations,
                seconds,
                args.baseline_policy,
                repeat,
            )
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            rows.append(
                {
                    key: row[key]
                    for key in (
                        *INSTANCE_COLUMNS,
                        "repeat",
                        "map",
                        "instance_hash",
                        "instance_seed",
                        "seed",
                        "variant",
                        "population",
                        "iterations",
                        "budget_seconds",
                        "generations",
                        "elapsed_seconds",
                        "area",
                    )
                }
            )
            rows[-1]["config"] = args.config if method == args.eda_variant else ""
            rows[-1]["baseline_policy"] = args.baseline_policy
            write_csv(args.output / "runs.csv", rows)
            print(
                f"[{i}/{len(plan)}] {path.name} seed={seed} {method} area={row['area']}",
                flush=True,
            )
    paired, summary = summarize(rows, args.eda_variant)
    write_csv(args.output / "by_map.csv", paired)
    write_csv(args.output / "summary.csv", summary)
    if any(row["generations"] == 0 for row in rows):
        print(
            "WARNING: Some runs finished zero generations. Check runs.csv before interpreting scores."
        )


if __name__ == "__main__":
    main()
