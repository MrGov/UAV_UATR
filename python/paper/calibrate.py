"""Calibrate enhanced Top50 or the original full EDA-UATR on paired seeds."""

import argparse
import csv
import os
from collections import defaultdict
from dataclasses import asdict, fields
from pathlib import Path
from random import Random
from statistics import mean

from .enhanced import DEFAULT_ACTOR, DEFAULT_TRAIN_FRACTION
from .schedule import deadline_for, read_map, ENDURANCE, VOLUME, TANK_CAPACITY_L, APPLICATION_L_PER_HA, WORK_RATE
from .run import instance_hash, run_once
from .solver import Parameters


HERE = Path(__file__).resolve().parent
MAPS = HERE.parents[1] / "code/ar_uav-uatr_ma_v1.0/map_ini"
DEFAULT_MAPS = [MAPS / f"map_{size}_{i}.txt" for size in (30, 60) for i in range(1, 5)]
FACTORS = [f.name for f in fields(Parameters)]
OUTPUTS = ("area", "generations", "elapsed_seconds", "best_area", "rpd_pct")


def load_design(path):
    configs = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(["config_id", *FACTORS]):
            raise ValueError(f"{path}: expected config_id and {', '.join(FACTORS)}")
        for row in reader:
            name = (row["config_id"] or "").strip()
            if not name or name in configs or None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: invalid or duplicate row")
            try:
                configs[name] = Parameters(**{f.name: f.type(row[f.name]) for f in fields(Parameters)})
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    if not configs or len(set(configs.values())) != len(configs):
        raise ValueError("The design must contain distinct configurations")
    return configs


def write_csv(path, rows):
    # Keep the last complete snapshot if the process is interrupted.
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def resume(path, plan):
    if not path.exists():
        return [dict(job, **dict.fromkeys(OUTPUTS, "")) for job in plan]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if reader.fieldnames != [*plan[0], *OUTPUTS] or len(rows) != len(plan):
        raise ValueError(f"{path}: incompatible CSV or trial count. Use a new --output directory.")
    for row, job in zip(rows, plan):
        if any(row[key] != str(value) for key, value in job.items()):
            raise ValueError(f"{path}: experiment changed. Use a new --output directory.")
        complete = [row[key] != "" for key in ("area", "generations", "elapsed_seconds")]
        if None in row or None in row.values() or any(complete) != all(complete):
            raise ValueError(f"{path}: incomplete CSV row")
        if row["area"] and (int(row["area"]) < 0 or int(row["generations"]) < 0):
            raise ValueError(f"{path}: invalid area or generation count")
    return rows


def summarize(output, rows, configs):
    best = defaultdict(int)
    for row in rows:
        key = row["instance_hash"]
        best[key] = max(best[key], int(row["area"]))
    groups = defaultdict(list)
    for row in rows:
        ref = best[row["instance_hash"]]
        row["best_area"] = ref
        # A zero reference means every run tied at zero on this instance.
        row["rpd_pct"] = 100 * (ref - int(row["area"])) / ref if ref else 0.0
        groups[row["config_id"]].append(row)
    write_csv(output / "runs.csv", rows)
    summary = []
    for name, params in configs.items():
        runs = groups[name]
        summary.append(dict(
            config_id=name, **asdict(params), runs=len(runs),
            arpd_pct=mean(r["rpd_pct"] for r in runs),
            mean_area=mean(int(r["area"]) for r in runs),
            mean_generations=mean(int(r["generations"]) for r in runs),
            zero_generation_runs=sum(int(r["generations"]) == 0 for r in runs),
        ))
    summary.sort(key=lambda r: r["arpd_pct"])
    write_csv(output / "summary.csv", summary)
    effects = []
    for factor in FACTORS:
        levels = defaultdict(list)
        for row in summary:
            levels[row[factor]].append(row["arpd_pct"])
        for level, values in sorted(levels.items()):
            effects.append(dict(factor=factor, level=level, configs=len(values), arpd_pct=mean(values)))
    write_csv(output / "effects.csv", effects)
    print(f"Lowest observed ARPD: {summary[0]['arpd_pct']:.4f}% ({summary[0]['config_id']})")


def calibrate(args):
    # Keep the historic full CSV schema so old full runs can still be resumed.
    metadata = dict(
        variant="enhanced", training="batch", actor=DEFAULT_ACTOR,
        train_fraction=DEFAULT_TRAIN_FRACTION, endurance_s=ENDURANCE, spray_s=VOLUME,
        tank_l=TANK_CAPACITY_L, application_l_per_ha=APPLICATION_L_PER_HA,
        work_rate_m2_s=WORK_RATE,
    ) if args.variant == "enhanced" else {}
    configs = load_design(args.design)
    if args.configs:
        if len(set(args.configs)) != len(args.configs) or not set(args.configs) <= configs.keys():
            raise ValueError("Unknown or duplicate configuration ID")
        configs = {k: configs[k] for k in args.configs}
    instances = {}
    plan = []
    order = Random(2026)
    for path in args.maps:
        points = read_map(path, Random(args.instance_seed))
        digest = instance_hash(points)
        if digest in instances:
            raise ValueError(f"Duplicate calibration instance: {path}")
        instances[digest] = points
        seconds = None
        if args.iterations is None:
            seconds = args.seconds or 2.0 * len(points)
        for seed in args.seeds:
            # Randomize configuration order within each paired map/seed block.
            names = list(configs)
            order.shuffle(names)
            for name in names:
                plan.append(dict(
                    **metadata,
                    config_id=name, **asdict(configs[name]), map=path.name, map_size=len(points),
                    work_deadline_s=deadline_for(points),
                    instance_seed=args.instance_seed, instance_hash=digest, seed=seed,
                    iterations=args.iterations or "", budget_seconds=seconds or "",
                ))
    print(args.variant, metadata, flush=True)
    print(f"{len(configs)} configurations x {len(instances)} maps x {len(args.seeds)} seeds"
          f" = {len(plan)} runs. Output: {args.output}", flush=True)
    if args.iterations is None:
        hours = sum(job["budget_seconds"] for job in plan) / 3600
        print(f"Total time budget: {hours:.2f} hours", flush=True)
    if args.dry_run:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a+b") as lock:
        # OS locks are released even if the calibration process is killed.
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "runs.csv"
        rows = resume(path, plan)
        for i, (row, job) in enumerate(zip(rows, plan), 1):
            if row["area"] != "":
                continue
            name = job["config_id"]
            points = instances[job["instance_hash"]]
            print(f"[{i}/{len(plan)}] {name} {job['map']} seed={job['seed']}", flush=True)
            sol, gens, elapsed = run_once(
                points, job["seed"], configs[name], iterations=args.iterations,
                seconds=job["budget_seconds"] or None,
                variant=args.variant,
            )
            row.update(area=sol.score, generations=gens, elapsed_seconds=elapsed)
            write_csv(path, rows)
            print(f"  area={sol.score} generations={gens} elapsed={elapsed:.2f}s", flush=True)
        summarize(args.output, rows, configs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=HERE / "calibration_L27.csv")
    parser.add_argument("--configs", nargs="+", help="Run selected config IDs only")
    parser.add_argument("--maps", nargs="+", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--instance-seed", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--variant", choices=("enhanced", "full"), default="enhanced")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Validate the plan without solving")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=int)
    budget.add_argument("--seconds", type=float, help="Default: 2 seconds per subfield")
    args = parser.parse_args()
    if args.output is None:
        folder = "calibration-top50" if args.variant == "enhanced" else "calibration"
        args.output = HERE.parent / "runs" / folder
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct optimization seeds")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        parser.error("--seconds must be positive and finite")
    try:
        calibrate(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
