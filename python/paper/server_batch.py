"""Ubuntu batch driver. Run from project root with python -m python.paper.server_batch."""

import argparse
import csv
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from random import Random
from types import SimpleNamespace

from . import benchmark as b, calibrate as c

ROOT = c.HERE.parent / "runs"
SEEDS = list(range(1, 6))
DESIGN = c.HERE / "calibration_L27.csv"


def options(size, workers, dry=False):
    return SimpleNamespace(
        maps=[c.MAPS / f"map_{size}_{i}.txt" for i in range(1, 21)],
        workers=workers,
        baseline_policy="random",
        seeds=SEEDS,
        instance_seed=1,
        eda=None,
        reference=None,
        seconds=None,
        dry_run=dry,
        output=ROOT / f"baselines-{size}-T{10000 if size == 30 else 20000}",
    )


def verified(folder, size):
    """Match by map, method and seed, independent of batch order."""
    args = options(size, 1)
    instances, expected = b.make_plan(args)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if plan["baseline_policy"] != "random":
        raise ValueError("Unexpected baseline policy")

    def key(job):
        return job["map"], job["variant"], job["seed"]

    pending = {key(j): j for j in expected["jobs"]}
    records = []
    for i, job in enumerate(plan["jobs"], 1):
        if job["task_size"] != size:
            continue
        want = pending.pop(key(job))
        row = json.loads(
            (folder / "trials" / f"{i:04}.json").read_text(encoding="utf-8")
        )
        if size == 30:
            job.setdefault("work_deadline_s", 10000)
            row.setdefault("work_deadline_s", 10000)
        if job != want:
            raise ValueError(f"Plan mismatch in {folder}, trial {i}")
        b.verify(row, want, "random", instances)
        records.append((job, row, i))
    if pending or len(records) != 500:
        raise ValueError(f"Incomplete {size}-task batch")
    print(f"Verified {len(records)} trials from {folder}", flush=True)
    return records, dict(sources=plan["sources"], workers=plan.get("workers", 1))


def merge(old, new, output):
    sources, jobs, rows, inventory, paths = {}, [], [], {}, []
    for size, folder in [(30, old), (60, new)]:
        records, source = verified(folder, size)
        sources[str(size)] = source
        for job, row, original_id in records:
            jobs.append(job)
            paths.append(json.dumps(row) + "\n")
            rows.append(
                dict(
                    b.metrics(row),
                    trial=len(jobs),
                    baseline_policy="random",
                    eda_config=None,
                    source_trial=original_id,
                    workers=source["workers"],
                    worker_pid=row.get("worker_pid"),
                    worker_cpu_ratio=row.get("worker_cpu_ratio"),
                )
            )
            inventory[job["map"]] = dict(
                map=job["map"],
                instance_hash=job["instance_hash"],
                points=size,
                **{k: job[k] for k in b.INSTANCE_COLUMNS},
                budget_seconds=job["budget_seconds"],
            )
    manifest = dict(
        source_batches=sources, baseline_policy="random", eda_config=None, jobs=jobs
    )
    if output.exists():
        # Never overwrite a different batch, including a previous merge.
        if json.loads((output / "plan.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing merged plan differs")
        for i, text in enumerate(paths, 1):
            if (output / "trials" / f"{i:04}.json").read_text(encoding="utf-8") != text:
                raise ValueError("Existing merged trial differs")
        print("Merged reference already exists", output)
        return
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "reference"
        (dest / "trials").mkdir(parents=True)
        for i, text in enumerate(paths, 1):
            b.store_file(dest / "trials" / f"{i:04}.json", text)
        b.store_file(dest / "plan.json", json.dumps(manifest, indent=2))
        b.store_file(dest / "paths.jsonl", "".join(paths))
        c.write_csv(dest / "runs.csv", rows)
        c.write_csv(dest / "instances.csv", list(inventory.values()))
        c.write_csv(dest / "by_map.csv", b.by_map(rows, SEEDS))
        dest.rename(output)
    print("Merged 1000 trials into", output, flush=True)


def block(args):
    c.calibrate(args)
    with (args.output / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def calibration(workers, smoke=False, dry=False):
    output = ROOT / ("smoke-L27" if smoke else "calibration-L27-scaled")
    configs = c.load_design(DESIGN)
    if len(configs) != 27:
        raise ValueError("Expected L27 design")
    if smoke:
        configs = {k: configs[k] for k in ("C01", "C02")}
    blocks = []
    rng = Random(2026)
    for path in reversed(c.DEFAULT_MAPS):
        if smoke and path.stem not in ("map_30_1", "map_60_1"):
            continue
        for seed in [1] if smoke else SEEDS:
            names = list(configs)
            rng.shuffle(names)
            blocks.append(
                SimpleNamespace(
                    design=DESIGN,
                    configs=names,
                    maps=[path],
                    instance_seed=1,
                    seeds=[seed],
                    variant="enhanced",
                    iterations=1 if smoke else None,
                    seconds=None,
                    dry_run=False,
                    output=output / "parts" / f"{path.stem}-s{seed}",
                )
            )
    print(
        f"Calibration: {len(blocks)} blocks x {len(configs)} configs, {workers} workers",
        flush=True,
    )
    if dry:
        return
    results = {}
    with (
        b.single_thread_env(),
        ProcessPoolExecutor(
            max_workers=min(workers, len(blocks)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=b.init_worker,
        ) as pool,
    ):
        futures = {pool.submit(block, args): i for i, args in enumerate(blocks)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            print(f"Completed blocks: {len(results)}/{len(blocks)}", flush=True)
    rows = [r for i in range(len(blocks)) for r in results[i]]
    # Recompute the reference across all five seeds and all configurations per map.
    c.summarize(output, rows, configs)
    print(f"Calibration complete: {len(rows)} trials in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["check", "smoke", "baseline", "merge", "calibrate", "all"]
    )
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--old", type=Path, default=ROOT / "archive-30")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    mode = args.mode
    opts = options(60, args.workers, mode == "check")
    if mode in ("check", "all"):
        verified(args.old, 30)
    if mode in ("check", "baseline", "all"):
        b.run_batch(opts)
    if mode in ("merge", "all"):
        merge(args.old, opts.output, ROOT / "baselines-scaled")
    if mode in ("check", "smoke", "calibrate", "all"):
        calibration(args.workers, smoke=mode == "smoke", dry=mode == "check")


if __name__ == "__main__":
    main()
