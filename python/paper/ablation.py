"""Run Field-C28 ablations against the frozen A0 reference batch."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace

from . import benchmark as b
from .calibrate import HERE, MAPS, write_csv

ARMS = ("A4", "A5", "A6")
RUNS = HERE.parent / "runs"
REFERENCE = RUNS / "transfer/EDA-UATR-field-results/eda-field-C28"


def load_a0(instances, jobs, folder):
    """Validate all maps, paired seeds, solver settings and reference paths."""
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if plan["eda_config"] != "C28" or plan["jobs"] != jobs:
        raise ValueError("A0 plan differs from the expected Field-C28 jobs")
    rows = []
    with (folder / "paths.jsonl").open(encoding="utf-8") as stream:
        for job, line in zip(jobs, stream, strict=True):
            result = json.loads(line)
            b.verify(result, job, None, instances)
            rows.append(dict(b.metrics(result), variant="A0"))
    print(f"Verified {len(rows)} historical A0 trials", flush=True)
    return rows


def report(output, rows, seeds, maps, smoke=False):
    """Fixed historical reference. An improvement on A0 can have negative RPD."""
    versions = ("A0", *ARMS)
    expected = {(a, m, s) for a in versions for m in maps for s in seeds}
    index = {(r["variant"], r["map"], r["seed"]): r for r in rows}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Missing, duplicate or unpaired ablation trials")
    runs, groups = [], defaultdict(list)
    for m in maps:
        reference = max(index["A0", m, s]["area"] for s in seeds)
        if reference <= 0:
            raise ValueError(f"{m}: nonpositive A0 reference")
        for a in versions:
            for seed in seeds:
                row = index[a, m, seed]
                anchor = index["A0", m, seed]
                if any(row[k] != anchor[k] for k in b.KEYS):
                    raise ValueError(f"{a} {m}: mismatched instance or budget")
                data = dict(
                    b.metrics(row),
                    eda_config="C28",
                    reference_area=reference,
                    rpd_pct=100 * (reference - row["area"]) / reference,
                )
                runs.append(data)
                groups[m, a].append(data)
    by_map = b.by_map(runs, seeds)
    for row in by_map:
        group = groups[row["map"], row["variant"]]
        row.update(
            reference_area=group[0]["reference_area"],
            arpd_pct=mean(r["rpd_pct"] for r in group),
        )
        for r in group:
            row[f"rpd_{r['repeat']}_pct"] = r["rpd_pct"]
    summary = []
    for n in (30, 60, "all"):
        for a in versions:
            block = [
                r
                for r in by_map
                if r["variant"] == a and (n == "all" or r["task_size"] == n)
            ]
            if not block:
                continue
            summary.append(
                dict(
                    variant=a,
                    task_size=n,
                    instances=len(block),
                    runs=sum(r["runs"] for r in block),
                    mean_area=mean(r["mean_area"] for r in block),
                    arpd_pct=mean(r["arpd_pct"] for r in block),
                    zero_gens=sum(r["zero_gens"] for r in block),
                )
            )
    write_csv(output / "runs.csv", runs)
    write_csv(output / "by_map.csv", by_map)
    write_csv(output / "summary.csv", summary)
    print(f"{'Smoke only' if smoke else 'Formal'}: {len(runs)} rows in {output}")


def execute(mode, workers, root=RUNS, reference=REFERENCE):
    smoke = mode == "smoke"
    maps = [
        MAPS / f"map_{n}_{i}.txt"
        for n in (30, 60)
        for i in range(1, 2 if smoke else 21)
    ]
    output = root / ("smoke-ablation-C28" if smoke else "ablation-C28")
    args = SimpleNamespace(
        maps=maps,
        seeds=[1] if smoke else [1, 2, 3, 4, 5],
        instance_seed=1,
        workers=min(workers, 2) if smoke else workers,
        seconds=12 if smoke else None,
        eda="field",
        config="C28",
        design=HERE / "final_C28.csv",
        baseline_policy="random",
        reference=None,
        dry_run=mode == "check",
        output=output / "raw",
    )
    instances, plan = b.make_plan(args)
    original = plan["jobs"]
    prior = [] if smoke else load_a0(instances, original, reference)
    if not smoke:
        plan["reference_sha256"] = sha256(
            (reference / "paths.jsonl").read_bytes()
        ).hexdigest()
    plan["sources"]["ablation.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    methods = ("field", *ARMS) if smoke else ARMS
    rng = Random(20261214)
    plan["jobs"] = [
        dict(job, variant=a)
        for job in original
        for a in rng.sample(methods, len(methods))
    ]
    results = b.run_batch(args, prepared=(instances, plan))
    if not args.dry_run:
        fresh = [
            dict(r, variant="A0" if r["variant"] == "field" else r["variant"])
            for r in results
        ]
        report(output, prior + fresh, args.seeds, instances, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "run"))
    parser.add_argument("--workers", type=int, default=14)
    cli = parser.parse_args()
    if cli.workers < 1:
        parser.error("--workers must be positive")
    execute(cli.mode, cli.workers)
