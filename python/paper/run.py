"""Run one seeded instance and emit a replayable result as JSON."""

import argparse
from collections import Counter
from dataclasses import asdict, fields
from hashlib import sha256
import json
from math import hypot, isclose
from pathlib import Path
from random import Random
import re
from time import perf_counter

import torch
from .baselines import BASELINES
from .baselines.common import POLICIES
from .baselines.settings import settings
from .enhanced import EnhancedSolver
from .field_search import FieldSolver
from .schedule import (
    deadline_for,
    ENDURANCE,
    VOLUME,
    TYPES,
    WORK_RATE,
    START,
    SUPPLY_STATIONS,
    FLIGHT_SPEED,
    read_map,
)
from .model import replay
from .solver import Parameters, Solver


INSTANCE_COLUMNS = (
    "instance",
    "task_size",
    "work_deadline_s",
    "instance_no",
    "type_0_only",
    "type_1_only",
    "either_type",
)


def instance_info(path, points):
    match = re.fullmatch(r"map_(\d+)_(\d+)", path.stem, re.IGNORECASE)
    if match and int(match[1]) != len(points):
        raise ValueError(f"{path.name}: expected {match[1]} tasks, got {len(points)}")
    counts = Counter(p.types for p in points)
    return dict(
        instance=path.stem,
        task_size=len(points),
        work_deadline_s=deadline_for(points),
        instance_no=int(match[2]) if match else None,
        type_0_only=counts[(0,)],
        type_1_only=counts[(1,)],
        either_type=counts[(0, 1)],
    )


def checked_result(points, best):
    checked = replay(best.seq, points)
    if checked is None or checked.score != best.score:
        raise ValueError("Invalid whole-field solution")
    for a, b in zip(best.seq, checked.seq):
        if a.assigned != b.assigned or abs(a.end - b.end) > 1e-6:
            raise ValueError("Replay differs from stored solution")
    delivered = [0.0] * len(points)
    for k, u in enumerate(best.fleet):
        x, y = START
        end = 0.0
        energy, volume = ENDURANCE, VOLUME
        for v in u.path:
            p = points[v.id]
            travel = hypot(x - p.x, y - p.y) / FLIGHT_SPEED
            leg = p.distance / FLIGHT_SPEED
            energy -= travel
            remaining = v.end - v.start
            charges = 0
            if (
                TYPES[k] not in p.types
                or abs(v.start - end - travel) > 1e-6
                or remaining < 0
                or v.end > deadline_for(points)
                or energy < leg - 1e-7
            ):
                raise ValueError("Invalid visit")
            while remaining > 0:
                spray = min(remaining, max(0.0, energy - leg), volume)
                delivered[v.id] += spray * WORK_RATE
                energy -= spray
                volume -= spray
                remaining -= spray
                if remaining <= 2 * leg:
                    break
                remaining -= 2 * leg
                energy, volume = ENDURANCE - leg, VOLUME
                charges += 1
            if (
                charges != v.charges
                or abs(energy - v.endurance) > 1e-6
                or abs(volume - v.volume) > 1e-6
            ):
                raise ValueError("Resource trace differs from event replay")
            x, y, end = p.x, p.y, v.end
    for p in best.seq:
        if not isclose(delivered[p.id], p.area, abs_tol=1e-6):
            raise ValueError("Incomplete or overcounted work")
    return checked


def instance_hash(points, stations=SUPPLY_STATIONS):
    instance = [asdict(p) for p in points]
    config = dict(
        types=TYPES,
        start=START,
        endurance=ENDURANCE,
        volume=VOLUME,
        deadline=deadline_for(points),
        flight=FLIGHT_SPEED,
        rate=WORK_RATE,
    )
    if stations is not None:
        config["supply_stations"] = stations
    return sha256(json.dumps([config, instance], sort_keys=True).encode()).hexdigest()


def run_once(
    points,
    seed,
    params,
    *,
    iterations=None,
    seconds=None,
    variant="full",
    baseline_policy="random",
):
    """Time a fresh solver, then independently verify its incumbent."""
    if iterations is None and seconds is None:
        raise ValueError("A stopping budget is required")
    torch.set_num_threads(1)
    start = perf_counter()
    if variant in BASELINES:
        solver = BASELINES[variant](
            points, seed, params.population, policy=baseline_policy
        )
    elif variant in ("field", "A4", "A5", "A6"):
        solver = FieldSolver(points, seed, variant=variant, **asdict(params))
    elif variant == "enhanced":
        solver = EnhancedSolver(points, seed, variant=variant, **asdict(params))
    elif variant in ("full", "rule", "uniform"):
        solver = Solver(points, seed, variant=variant, **asdict(params))
    else:
        raise ValueError(f"Unknown solver: {variant}")
    deadline = start + seconds if seconds is not None else float("inf")
    best, gens = solver.run(
        iterations if iterations is not None else float("inf"), deadline
    )
    elapsed = perf_counter() - start
    return checked_result(points, best), gens, elapsed


def result_row(
    path,
    points,
    instance_seed,
    seed,
    variant,
    params,
    iterations,
    seconds,
    baseline_policy="random",
    repeat=1,
):
    info = instance_info(path, points)
    digest = instance_hash(points)
    checked, gens, elapsed = run_once(
        points,
        seed,
        params,
        iterations=iterations,
        seconds=seconds,
        variant=variant,
        baseline_policy=baseline_policy,
    )
    return dict(
        **info,
        map=path.name,
        repeat=repeat,
        instance_seed=instance_seed,
        instance_hash=digest,
        supply_stations=SUPPLY_STATIONS,
        seed=seed,
        variant=variant,
        **(
            dict(
                population=params.population,
                baseline_policy=baseline_policy,
                baseline_settings=settings(variant, points, params.population),
            )
            if variant in BASELINES
            else asdict(params)
        ),
        iterations=iterations,
        budget_seconds=seconds,
        generations=gens,
        elapsed_seconds=elapsed,
        area=checked.score,
        sequence=[p.id for p in checked.seq],
        paths=[[asdict(v) for v in u.path] for u in checked.fleet],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--instance-seed", type=int, default=1)
    parser.add_argument(
        "--variant",
        choices=("full", "enhanced", "field", "rule", "uniform", *BASELINES),
        default="full",
    )
    parser.add_argument("--baseline-policy", choices=POLICIES, default="random")
    for field in fields(Parameters):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=field.type,
            default=None if field.name == "population" else field.default,
        )
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=int)
    budget.add_argument("--seconds", type=float)
    a = parser.parse_args()
    points = read_map(a.map, Random(a.instance_seed))
    if a.population is None:
        a.population = (
            settings(a.variant, points)["population"]
            if a.variant in BASELINES
            else Parameters().population
        )
    try:
        params = Parameters(**{f.name: getattr(a, f.name) for f in fields(Parameters)})
    except ValueError as exc:
        parser.error(str(exc))
    if a.iterations is None and a.seconds is None:
        a.iterations = 50
    if a.iterations is not None and a.iterations < 1:
        parser.error("--iterations must be positive")
    if a.seconds is not None and not 0 < a.seconds < float("inf"):
        parser.error("--seconds must be positive and finite")
    print(
        json.dumps(
            result_row(
                a.map,
                points,
                a.instance_seed,
                a.seed,
                a.variant,
                params,
                a.iterations,
                a.seconds,
                a.baseline_policy,
            )
        )
    )


if __name__ == "__main__":
    main()
