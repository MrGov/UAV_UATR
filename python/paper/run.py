"""Run one seeded instance and emit a replayable result as JSON."""

import argparse
from dataclasses import asdict, fields
from hashlib import sha256
import json
from math import hypot, isclose
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from .schedule import (
    DEADLINE,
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
                or v.end > DEADLINE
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
        deadline=DEADLINE,
        flight=FLIGHT_SPEED,
        rate=WORK_RATE,
    )
    if stations is not None:
        config["supply_stations"] = stations
    return sha256(json.dumps([config, instance], sort_keys=True).encode()).hexdigest()


def run_once(points, seed, params, *, iterations=None, seconds=None, variant="full"):
    """Time a fresh solver, then independently verify its incumbent."""
    if iterations is None and seconds is None:
        raise ValueError("A stopping budget is required")
    torch.set_num_threads(1)
    start = perf_counter()
    solver = Solver(points, seed, variant=variant, **asdict(params))
    deadline = start + seconds if seconds is not None else float("inf")
    best, gens = solver.run(iterations if iterations is not None else float("inf"), deadline)
    elapsed = perf_counter() - start
    return checked_result(points, best), gens, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--instance-seed", type=int, default=1)
    parser.add_argument("--variant", choices=("full", "rule", "uniform"), default="full")
    for field in fields(Parameters):
        parser.add_argument("--" + field.name.replace("_", "-"), type=field.type, default=field.default)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=int)
    budget.add_argument("--seconds", type=float)
    a = parser.parse_args()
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
    points = read_map(a.map, Random(a.instance_seed))
    digest = instance_hash(points)
    checked, gens, elapsed = run_once(
        points, a.seed, params, iterations=a.iterations, seconds=a.seconds, variant=a.variant
    )
    print(
        json.dumps(
            dict(
                map=a.map.name,
                instance_seed=a.instance_seed,
                instance_hash=digest,
                supply_stations=SUPPLY_STATIONS,
                seed=a.seed,
                variant=a.variant,
                **asdict(params),
                iterations=a.iterations,
                budget_seconds=a.seconds,
                generations=gens,
                elapsed_seconds=elapsed,
                area=checked.score,
                sequence=[p.id for p in checked.seq],
                paths=[[asdict(v) for v in u.path] for u in checked.fleet],
            )
        )
    )


if __name__ == "__main__":
    main()
