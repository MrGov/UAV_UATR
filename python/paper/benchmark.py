"""Run the five external baselines, or pair a later EDA run with their saved results."""

import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
from random import Random
import re
from statistics import mean, stdev
from time import perf_counter, process_time

from .audit import audit
from .baselines import BASELINES
from .baselines.common import POLICIES
from .baselines.settings import settings
from .calibrate import HERE, MAPS, load_design, write_csv
from .compare import summarize
from .run import INSTANCE_COLUMNS, instance_hash, instance_info, result_row
from .schedule import read_map
from .solver import Parameters


KEYS = ("map", "instance_hash", "instance_seed", "seed", "iterations", "budget_seconds")


def discover_maps(folder):
    """Take all TXT files, with numeric components ordered as 1, 2, ..., 10."""

    def key(path):
        return [
            int(s) if s.isdecimal() else s
            for s in re.split(r"(\d+)", path.name.casefold())
        ]

    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"),
        key=key,
    )


def fingerprint(eda):
    sources = [
        HERE / f"{name}.py"
        for name in ("model", "schedule", "run", "benchmark", "audit")
    ]
    if eda:
        sources.extend(HERE / f"{name}.py" for name in ("solver", "learn", "enhanced"))
        if eda == "field":
            sources.append(HERE / "field_search.py")
    else:
        sources.extend(sorted((HERE / "baselines").glob("*.py")))
    return {
        p.relative_to(HERE).as_posix(): sha256(p.read_bytes()).hexdigest()
        for p in sources
    }


def make_plan(args):
    instances, jobs = {}, []
    rng = Random(2026)
    methods = [args.eda] if args.eda else list(BASELINES)
    config = None
    if args.eda:
        design = load_design(args.design)
        if args.config not in design:
            raise ValueError(f"Unknown EDA configuration: {args.config}")
        config = design[args.config]
    if not args.maps:
        raise ValueError(f"No TXT instances found in {MAPS}")
    for path in args.maps:
        points = read_map(path, Random(args.instance_seed))
        digest = instance_hash(points)
        if path.name in instances:
            raise ValueError(f"Duplicate map filename: {path.name}")
        instances[path.name] = (path, points)
        seconds = args.seconds or 2.0 * len(points)
        info = instance_info(path, points)
        for repeat, seed in enumerate(args.seeds, 1):
            order = methods.copy()
            rng.shuffle(order)
            for method in order:
                params = asdict(config) if config else settings(method, points)
                jobs.append(
                    dict(
                        **info,
                        repeat=repeat,
                        map=path.name,
                        instance_hash=digest,
                        instance_seed=args.instance_seed,
                        seed=seed,
                        variant=method,
                        iterations=None,
                        budget_seconds=seconds,
                        parameters=params,
                    )
                )
    manifest = dict(
        sources=fingerprint(args.eda),
        baseline_policy=None if args.eda else args.baseline_policy,
        eda_config=args.config if args.eda else None,
        jobs=jobs,
    )
    if args.workers > 1:
        manifest["workers"] = args.workers
    return instances, manifest


def store_file(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def verify(row, job, policy, instances):
    if any(row[k] != job[k] for k in (*KEYS, *INSTANCE_COLUMNS, "repeat", "variant")):
        raise ValueError("Saved trial does not match this plan")
    if job["variant"] in BASELINES:
        if (
            row.get("baseline_policy") != policy
            or row.get("baseline_settings") != job["parameters"]
        ):
            raise ValueError("Baseline settings mismatch")
    elif any(row[k] != v for k, v in job["parameters"].items()):
        raise ValueError("EDA parameters mismatch")
    if row["population"] != job["parameters"]["population"]:
        raise ValueError("Population mismatch")
    path, _ = instances[job["map"]]
    audit(row, path.parent)


def metrics(row):
    return {
        k: row[k]
        for k in (
            "variant",
            *INSTANCE_COLUMNS,
            "repeat",
            "seed",
            "area",
            "elapsed_seconds",
            "generations",
            "budget_seconds",
            "population",
            "map",
            "instance_seed",
            "instance_hash",
            "iterations",
        )
    }


def load_reference(folder, instances, jobs):
    reference = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    required = {
        (tuple(job[k] for k in KEYS), name) for job in jobs for name in BASELINES
    }
    rows = []
    for i, job in enumerate(reference["jobs"], 1):
        key = (tuple(job[k] for k in KEYS), job["variant"])
        if key not in required:
            raise ValueError("Reference contains extra or mismatched trials")
        required.remove(key)
        row = json.loads(
            (folder / "trials" / f"{i:04}.json").read_text(encoding="utf-8")
        )
        verify(row, job, reference["baseline_policy"], instances)
        rows.append(dict(metrics(row), baseline_policy=reference["baseline_policy"]))
    if required:
        raise ValueError("Reference lacks one or more paired baseline trials")
    return rows


def by_map(rows, seeds):
    groups = defaultdict(list)
    for row in rows:
        groups[row["map"], row["instance_hash"], row["variant"]].append(row)
    output = []
    for (name, digest, method), data in groups.items():
        repeats = {r["repeat"]: r for r in data}
        if len(repeats) != len(data) or any(
            not 1 <= i <= len(seeds) or r["seed"] != seeds[i - 1]
            for i, r in repeats.items()
        ):
            raise ValueError(f"Invalid repeat or seed for {name} / {method}")
        scores = [r["area"] for r in data]
        slots = range(1, len(seeds) + 1)
        output.append(
            dict(
                variant=method,
                **{k: data[0][k] for k in INSTANCE_COLUMNS},
                runs=len(data),
                complete=len(data) == len(seeds),
                **{f"area_{i}": repeats.get(i, {}).get("area", "") for i in slots},
                mean_area=mean(scores),
                best_area=max(scores),
                worst_area=min(scores),
                std_area=stdev(scores) if len(scores) > 1 else "",
                mean_seconds=mean(r["elapsed_seconds"] for r in data),
                zero_gens=sum(r["generations"] == 0 for r in data),
                **{f"seed_{i}": repeats.get(i, {}).get("seed", "") for i in slots},
                budget_seconds=data[0]["budget_seconds"],
                map=name,
                instance_seed=data[0]["instance_seed"],
                instance_hash=digest,
            )
        )
    return output


def solve_trial(job, instance, policy):
    path, points = instance
    params = (
        Parameters(population=job["parameters"]["population"])
        if job["variant"] in BASELINES
        else Parameters(**job["parameters"])
    )
    return result_row(
        path,
        points,
        job["instance_seed"],
        job["seed"],
        job["variant"],
        params,
        job["iterations"],
        job["budget_seconds"],
        policy,
        job["repeat"],
    )


def parallel_trial(job, instance, policy):
    # The solver's own 2N timer is inside result_row, after pool startup and IPC.
    start, cpu = perf_counter(), process_time()
    row = solve_trial(job, instance, policy)
    row["worker_cpu_ratio"] = (process_time() - cpu) / (perf_counter() - start)
    row["worker_pid"] = os.getpid()
    return row


def init_worker():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@contextmanager
def single_thread_env():
    # Spawned interpreters must see these before importing torch and BLAS.
    names = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update(dict.fromkeys(names, "1"))
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_pending(pending, instances, args, record):
    if not pending:
        return
    if args.workers == 1:
        for i, job in pending:
            print(
                f"Trial {i}: {job['map']} {job['variant']} seed={job['seed']}",
                flush=True,
            )
            record(
                i, job, solve_trial(job, instances[job["map"]], args.baseline_policy)
            )
        return

    # Bound outstanding work to the pool size even if a worker fails or the run is stopped.
    queue = iter(pending)
    active = {}
    with (
        single_thread_env(),
        ProcessPoolExecutor(
            max_workers=min(args.workers, len(pending)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
        ) as pool,
    ):

        def submit_next():
            item = next(queue, None)
            if item is not None:
                i, job = item
                future = pool.submit(
                    parallel_trial, job, instances[job["map"]], args.baseline_policy
                )
                active[future] = (i, job)

        for _ in range(min(args.workers, len(pending))):
            submit_next()
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                i, job = active.pop(future)
                row = future.result()
                submit_next()
                record(i, job, row)


def run_batch(args, prepared=None):
    instances, plan = make_plan(args) if prepared is None else prepared
    jobs = plan["jobs"]
    seconds = sum(job["budget_seconds"] for job in jobs)
    print(
        f"{len(jobs)} trials | {len(instances)} maps | {len(args.seeds)} seeds | "
        f"{seconds / 3600:.3f} hours"
    )
    if args.workers > 1:
        available = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        )
        lower = max(seconds / args.workers, max(job["budget_seconds"] for job in jobs))
        print(
            f"{args.workers} workers | 1 thread each | visible CPUs: {available} | "
            f"ideal full batch >= {lower / 60:.2f} min"
        )
        if available and args.workers > available:
            print(
                "WARNING: more workers than visible CPUs. Reduce --workers before benchmarking."
            )
    inventory = [
        dict(
            map=name,
            instance_hash=instance_hash(points),
            points=len(points),
            **instance_info(path, points),
            budget_seconds=args.seconds or 2.0 * len(points),
        )
        for name, (path, points) in instances.items()
    ]
    for n in sorted({r["points"] for r in inventory}):
        batch = [r for r in inventory if r["points"] == n]
        print(
            f"N={n}: {len(batch)} maps, {batch[0]['budget_seconds']:g}s/run, "
            f"0 only={sum(r['type_0_only'] for r in batch)}, "
            f"1 only={sum(r['type_1_only'] for r in batch)}, "
            f"either={sum(r['either_type'] for r in batch)}"
        )
    for name in dict.fromkeys(j["variant"] for j in jobs):
        print(name, next(j["parameters"] for j in jobs if j["variant"] == name))
    reference = (
        load_reference(args.reference, instances, jobs) if args.reference else None
    )
    output = args.output
    plan_path = output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError(
                "Plan, settings or code changed. Choose a new output directory."
            )
    elif output.exists() and any(
        p.name not in (".lock", "plan.json.tmp") for p in output.iterdir()
    ):
        raise ValueError("Output directory contains unrelated data")
    if args.dry_run:
        return
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not plan_path.exists():
            store_file(plan_path, json.dumps(plan, indent=2))
        elif json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Output directory belongs to another batch")
        write_csv(output / "instances.csv", inventory)
        trials = output / "trials"
        trials.mkdir(exist_ok=True)
        completed, pending = {}, []

        def collect(i, row):
            data = dict(
                metrics(row),
                trial=i,
                baseline_policy=plan["baseline_policy"],
                eda_config=plan["eda_config"],
            )
            if args.workers > 1:
                data.update(
                    workers=args.workers,
                    worker_pid=row["worker_pid"],
                    worker_cpu_ratio=row["worker_cpu_ratio"],
                )
            completed[i] = data

        def snapshot():
            rows = [completed[i] for i in sorted(completed)]
            write_csv(output / "runs.csv", rows)
            write_csv(output / "by_map.csv", by_map(rows, args.seeds))
            return rows

        def record(i, job, row):
            verify(row, job, plan["baseline_policy"], instances)
            store_file(trials / f"{i:04}.json", json.dumps(row) + "\n")
            collect(i, row)
            snapshot()
            print(
                f"[{len(completed)}/{len(jobs)}] trial={i} {job['map']} {job['variant']} "
                f"seed={job['seed']} area={row['area']} generations={row['generations']} "
                f"elapsed={row['elapsed_seconds']:.2f}s",
                flush=True,
            )

        # A parallel run can leave any subset of trial IDs on disk, including gaps.
        for i, job in enumerate(jobs, 1):
            target = trials / f"{i:04}.json"
            if target.exists():
                row = json.loads(target.read_text(encoding="utf-8"))
                verify(row, job, plan["baseline_policy"], instances)
                collect(i, row)
            else:
                pending.append((i, job))
        print(
            f"Verified {len(completed)} existing trials, {len(pending)} pending",
            flush=True,
        )
        if completed and pending:
            snapshot()
        run_pending(pending, instances, args, record)
        if len(completed) != len(jobs):
            raise ValueError("Incomplete batch")
        rows = snapshot()
        with (output / "paths.tmp").open("wb") as stream:
            for i in range(1, len(rows) + 1):
                stream.write((trials / f"{i:04}.json").read_bytes())
        (output / "paths.tmp").replace(output / "paths.jsonl")
        if reference:
            paired, summary = summarize(reference + rows, args.eda)
            write_csv(output / "paired.csv", paired)
            write_csv(output / "summary.csv", summary)
        print(
            f"Verified {len(rows)} trials in {output}. Zero generations: "
            f"{sum(r['generations'] == 0 for r in rows)}"
        )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eda", choices=["full", "enhanced", "field"], help="Only run the selected EDA version"
    )
    parser.add_argument(
        "--reference", type=Path, help="Completed external batch to pair with --eda"
    )
    parser.add_argument("--config", help="Default: C28 for enhanced/field, C01 for full or custom designs")
    parser.add_argument("--design", type=Path)
    parser.add_argument(
        "--maps", type=Path, nargs="+", help="Default: all TXT files in map_ini"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--instance-seed", type=int, default=1)
    parser.add_argument("--baseline-policy", choices=POLICIES, default="random")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent single-threaded solver trials (default: 1, serial)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--seconds", type=float, help="Override 2N seconds for a timed smoke test"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.config is None:
        args.config = "C28" if args.eda in ("enhanced", "field") and args.design is None else "C01"
    if args.design is None:
        args.design = HERE / ("final_C28.csv" if args.config == "C28" else "calibration_L27.csv")
    if args.maps is None:
        args.maps = discover_maps(MAPS)
    if args.reference and not args.eda:
        parser.error("--reference requires --eda")
    if not args.output:
        args.output = (
            HERE.parent
            / "runs"
            / (f"eda-{args.eda}-C28" if args.eda in ("enhanced", "field") and args.config == "C28"
               else f"eda-{args.eda}" if args.eda else "paper-baselines")
        )
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        parser.error("Use positive finite seconds")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Duplicate seeds")
    try:
        run_batch(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
