"""Paired, one-factor-at-a-time study on the eight calibration instances only."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
from time import perf_counter

from .benchmark import fingerprint, init_worker, single_thread_env, store_file
from .calibrate import DEFAULT_MAPS, HERE, load_design, write_csv
from .enhanced import EnhancedSolver
from .run import checked_result, instance_hash, instance_info
from .schedule import read_map

ARMS = {
    "batch": ("signed", 1.0),
    "positive": ("positive", 1.0),
    "imitation": ("imitation", 1.0),
    "top50": ("signed", 0.5),
    "top25": ("signed", 0.25),
}


def plan(args):
    rng = Random(20261213)
    jobs = []
    for path in DEFAULT_MAPS:
        points = read_map(path, Random(1))
        info = instance_info(path, points)
        digest = instance_hash(points)
        for seed in range(1, args.repeats + 1):
            for arm in rng.sample(list(ARMS), len(ARMS)):
                actor, fraction = ARMS[arm]
                jobs.append(
                    dict(
                        trial=len(jobs) + 1,
                        **info,
                        instance_hash=digest,
                        instance_seed=1,
                        repeat=seed,
                        seed=seed,
                        arm=arm,
                        actor=actor,
                        train_fraction=fraction,
                        budget_seconds=len(points) / 3
                        if args.short
                        else 2 * len(points),
                    )
                )
    sources = fingerprint("enhanced")
    sources["uatr_study.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(
        jobs=jobs,
        workers=args.workers,
        sources=sources,
        config=asdict(load_design(HERE / "calibration_L27.csv")["C01"]),
    )


def trial(job, config):
    path = next(p for p in DEFAULT_MAPS if p.stem == job["instance"])
    points = read_map(path, Random(job["instance_seed"]))
    if instance_hash(points) != job["instance_hash"]:
        raise ValueError("Instance changed during study")
    start = perf_counter()
    s = EnhancedSolver(
        points,
        job["seed"],
        variant="enhanced",
        actor=job["actor"],
        train_fraction=job["train_fraction"],
        **config,
    )
    best, g = s.run(float("inf"), start + job["budget_seconds"])
    elapsed = perf_counter() - start
    checked_result(points, best)
    return dict(
        **job,
        area=best.score,
        generations=g,
        elapsed_seconds=elapsed,
        training_seconds=s.training_seconds,
        updates=s.training_updates,
        worker_pid=os.getpid(),
        sequence=[p.id for p in best.seq],
        teams=[list(p.assigned) for p in best.seq],
    )


def execute(args):
    spec = plan(args)
    jobs = spec["jobs"]
    print(
        f"{len(jobs)} trials, {args.workers} workers, {sum(j['budget_seconds'] for j in jobs) / 3600:.3f} total hours",
        flush=True,
    )
    if args.dry_run:
        return
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "plan.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != spec:
                raise ValueError("Study changed. Choose another --output.")
        else:
            if any(p.name not in (".lock", "plan.json.tmp") for p in out.iterdir()):
                raise ValueError("Use an empty --output")
            store_file(manifest, json.dumps(spec, indent=2))
        directory = out / "trials"
        directory.mkdir(exist_ok=True)
        rows = {}
        waiting = []

        def collect(job, row):
            if any(row[k] != v for k, v in job.items()):
                raise ValueError("Incompatible trial")
            rows[job["trial"]] = {
                k: v for k, v in row.items() if k not in ("teams", "sequence")
            }

        for j in jobs:
            target = directory / f"{j['trial']:04}.json"
            if target.exists():
                collect(j, json.loads(target.read_text(encoding="utf-8")))
            else:
                waiting.append(j)

        def snapshot():
            write_csv(out / "runs.csv", [rows[i] for i in sorted(rows)])

        if waiting:
            with (
                single_thread_env(),
                ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=get_context("spawn"),
                    initializer=init_worker,
                ) as pool,
            ):
                queue = iter(waiting)
                active = {}

                def submit():
                    j = next(queue, None)
                    if j is not None:
                        active[pool.submit(trial, j, spec["config"])] = j

                for _ in range(min(args.workers, len(waiting))):
                    submit()
                while active:
                    future = next(as_completed(active))
                    job = active.pop(future)
                    row = future.result()
                    submit()
                    collect(job, row)
                    store_file(directory / f"{job['trial']:04}.json", json.dumps(row))
                    snapshot()
                    print(
                        f"[{len(rows)}/{len(jobs)}] {job['instance']} {job['seed']} {job['arm']} {row['area']} gen={row['generations']}",
                        flush=True,
                    )
        snapshot()
        print(f"Completed {len(rows)} trials in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--short", action="store_true", help="N/3 seconds for screening, default 2N"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.repeats) < 1:
        parser.error("workers and repeats must be positive")
    if not args.output:
        args.output = (
            HERE.parent
            / "runs"
            / ("uatr-study-short" if args.short else "uatr-study-2N")
        )
    execute(args)


if __name__ == "__main__":
    main()
