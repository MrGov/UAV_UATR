"""Standalone one-thread diagnostics. No calibration or publication output."""

import argparse
import csv
from collections import Counter
from dataclasses import asdict
import os
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch

import torch
from .. import solver
from ..calibrate import HERE, MAPS, load_design
from ..enhanced import EnhancedSolver
from ..model import Schedule
from ..run import checked_result
from ..schedule import TYPES, read_map

CONFIG = load_design(HERE / "calibration_L27.csv")["C01"]
OUT = Path(
    os.environ.get("UATR_PILOT_OUT", HERE.parent / "runs" / "uatr-mechanism-pilot")
)


def profile(path, seed=1, generations=2):
    points = read_map(path, Random(1))
    stats = Counter()
    s = EnhancedSolver(points, seed, variant="enhanced", training="point", **asdict(CONFIG))
    original_train = solver.train_elites
    original_improve = s.improve
    original_forward = s.model.forward
    inside_ls = False

    def forward(inputs):
        if s.model.training:
            stats["train_steps"] += 1
            return original_forward(inputs)
        t = perf_counter()
        result = original_forward(inputs)
        stats["inference_s"] += perf_counter() - t
        stats["inferences"] += 1
        if inside_ls:
            stats["ls_inferences"] += 1
        return result

    def training(*args):
        t = perf_counter()
        original_train(*args)
        stats["train_s"] += perf_counter() - t

    def improve(sol):
        nonlocal inside_ls
        inside_ls = True
        initial = sol.score
        t = perf_counter()
        result = original_improve(sol)
        stats["ls_s"] += perf_counter() - t
        inside_ls = False
        stats["ls_calls"] += 1
        stats["ls_gains"] += int(result.score > initial)
        return result

    with (
        patch.object(s.model, "forward", forward),
        patch.object(s, "improve", improve),
        patch.object(solver, "train_elites", training),
    ):
        t = perf_counter()
        best, g = s.run(generations)
        elapsed = perf_counter() - t
    checked_result(points, best)
    return dict(
        instance=path.stem, seed=seed, gens=g, area=best.score, total_s=elapsed, **stats
    )


def labels(path, seed=1, generations=2):
    """Observe existing training without modifying targets, actions or updates."""
    points = read_map(path, Random(1))
    s = EnhancedSolver(points, seed, variant="enhanced", training="point", **asdict(CONFIG))
    stats = Counter(
        dict(
            steps=0,
            negative_td=0,
            type_labels=0,
            unreachable=0,
            forced_all=0,
            negative_mass=0.0,
            positive_mass=0.0,
        )
    )
    original = solver.train_elites

    def training(model, opt, points, elites, gamma):
        values = []
        handle = model.register_forward_hook(
            lambda m, x, y: values.append(y[1].detach())
        )
        try:
            original(model, opt, points, elites, gamma)
        finally:
            handle.remove()
        assert len(values) == sum(len(e.seq) for e in elites)
        it = iter(values)
        for elite in elites:
            prefix = Schedule()
            for p in elite.seq:
                allowed = [k for k, t in enumerate(TYPES) if t in p.types]
                reachable = prefix.reachable(p, points, allowed)
                stats["type_labels"] += len(allowed)
                stats["unreachable"] += len(allowed) - len(reachable)
                stats["forced_all"] += int(len(reachable) == len(p.assigned))
                if not prefix.assign(p, p.assigned, points):
                    raise ValueError("Invalid replay")
            next_v = 0.0
            for p in reversed(elite.seq):
                v = next(it)
                delta = float(p.area / 1000 + gamma * next_v - v)
                next_v = v
                stats["steps"] += 1
                stats["negative_td"] += int(delta < 0)
                stats["negative_mass"] += max(-delta, 0.0)
                stats["positive_mass"] += max(delta, 0.0)

    with patch.object(solver, "train_elites", training):
        best, g = s.run(generations)
    checked_result(points, best)
    return dict(instance=path.stem, seed=seed, gens=g, area=best.score, **stats)


def run_profiles(diagnostic):
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / f"{diagnostic.__name__}.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:
        writer = None
        for name in ("map_30_1", "map_60_1", "map_30_2", "map_60_2"):
            row = diagnostic(MAPS / (name + ".txt"))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", action="store_true")
    run_profiles(labels if parser.parse_args().labels else profile)
