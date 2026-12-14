"""Exploratory only. Fixed C01 and calibration maps, isolated from formal solvers."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import ceil
import csv
from multiprocessing import get_context
from random import Random
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import torch
from .. import solver
from ..benchmark import init_worker, single_thread_env
from ..enhanced import EnhancedSolver
from ..learn import state, train_elites, forward_batch, train_batch
from ..model import Schedule
from .pilot_uatr import CONFIG, OUT, MAPS
from ..run import checked_result
from ..schedule import TYPES, WORK_RATE, deadline_for, read_map

ARMS = ("enhanced", "batch", "extra_ls", "arrival")


class ExtraLS(EnhancedSolver):
    extra_rounds = 0

    def improve(self, sol):
        for i in range(ceil(len(self.points) / len(TYPES))):
            before = sol.score
            sol = super().improve(sol)
            self.extra_rounds += int(i > 0)
            if sol.score <= before:
                break
        return sol


class Arrival(EnhancedSolver):
    def crews(self, p, sol, mode):
        # Preserve exploration and the exact same repair sequence.
        if mode != "learn":
            yield from super().crews(p, sol, mode)
            return
        candidates = [k for k, t in enumerate(TYPES) if t in p.types]
        ids = [k for _, k in sorted(sol.reachable(p, self.points, candidates))]
        low = ceil(p.area / (WORK_RATE * deadline_for(self.points)))
        cap = min(p.limit, len(ids))
        if low > cap:
            return
        count = min(cap, max(low, p.count))
        if count < len(ids) and self.rng.random() < self.params.exploration_prob:
            chosen = sorted(self.rng.sample(ids, count))
            if chosen != sorted(ids[:count]):
                yield chosen
        yield sorted(ids[:count])
        if count < cap:
            yield sorted(ids[:cap])


def trial(name, seed, arm, seconds):
    points = read_map(MAPS / f"{name}.txt", Random(1))
    cls = {"arrival": Arrival, "extra_ls": ExtraLS}.get(arm, EnhancedSolver)
    counters = dict(train_s=0.0, updates=0)

    def train(*args):
        t = perf_counter()
        (train_batch if arm == "batch" else train_elites)(*args)
        counters["train_s"] += perf_counter() - t

    def step(*args):
        counters["updates"] += 1

    with patch.object(solver, "train_elites", train):
        start = perf_counter()
        s = cls(
            points,
            seed,
            variant="rule" if arm == "arrival" else "enhanced",
            training="point",
            **asdict(CONFIG),
        )
        if s.model is not None:
            s.opt.register_step_post_hook(step)
        best, gens = s.run(float("inf"), start + seconds)
        elapsed = perf_counter() - start
        checked_result(points, best)
    return dict(
        instance=name,
        seed=seed,
        arm=arm,
        budget_s=seconds,
        area=best.score,
        generations=gens,
        elapsed_s=round(elapsed, 4),
        train_s=round(counters["train_s"], 4),
        updates=counters["updates"],
        extra_rounds=getattr(s, "extra_rounds", 0),
    )


def check_batch():
    torch.set_num_threads(1)
    points = read_map(MAPS / "map_60_1.txt", Random(1))
    s = EnhancedSolver(points, 1, variant="enhanced", **asdict(CONFIG))
    xs = [state(points, p, Schedule()) for p in points[:20]]
    assert len(set(len(x[1]) for x in xs)) > 1
    with torch.no_grad():
        expected = [s.model(x) for x in xs]
        logits, v = forward_batch(s.model, xs)
        for i, (logit, value) in enumerate(expected):
            torch.testing.assert_close(logits[i], logit, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(v[i], value, atol=1e-5, rtol=1e-5)
    print(
        "Batch vs single evaluation matched for 20 variable-length states.", flush=True
    )


def summarize():
    with (OUT / "pilot.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = {(r["instance"], int(r["seed"]), r["arm"]): r for r in rows}
    maps = [f"map_{n}_{i}" for n in (30, 60) for i in (1, 2)]
    if len(records) != len(rows) or len(rows) != len(maps) * 3 * len(ARMS):
        raise ValueError("Incomplete or duplicate pilot trials")
    summary = []
    for name in [*maps, "all"]:
        for arm in ARMS:
            pairs = [
                (records[m, i, "enhanced"], records[m, i, arm])
                for m in maps
                if name in (m, "all")
                for i in (1, 2, 3)
            ]
            if any(x["budget_s"] != y["budget_s"] for x, y in pairs):
                raise ValueError("Budget mismatch")
            diff = [int(y["area"]) - int(x["area"]) for x, y in pairs]
            late = [float(y["elapsed_s"]) - float(y["budget_s"]) for _, y in pairs]

            def avg(k):
                return round(mean(float(y[k]) for _, y in pairs), 3)

            summary.append(
                dict(
                    instance=name,
                    arm=arm,
                    mean_area=avg("area"),
                    mean_diff=round(mean(diff), 3),
                    median_diff=median(diff),
                    win=sum(d > 0 for d in diff),
                    tie=diff.count(0),
                    loss=sum(d < 0 for d in diff),
                    mean_gens=avg("generations"),
                    mean_training_seconds=avg("train_s"),
                    mean_updates=avg("updates"),
                    mean_overrun=round(mean(late), 3),
                    max_overrun=round(max(late), 3),
                    zero_gens=sum(int(y["generations"]) == 0 for _, y in pairs),
                    extra_rounds=sum(int(y["extra_rounds"]) for _, y in pairs),
                )
            )
    with (OUT / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


def main():
    check_batch()
    OUT.mkdir(exist_ok=True, parents=True)
    cases = [
        (f"map_{n}_{i}", seed, n / 3)
        for seed in (1, 2, 3)
        for i in (1, 2)
        for n in (30, 60)
    ]
    rng = Random(463)
    with (
        (OUT / "pilot.csv").open("x", encoding="utf-8-sig", newline="") as f,
        single_thread_env(),
        ProcessPoolExecutor(
            max_workers=4, mp_context=get_context("spawn"), initializer=init_worker
        ) as pool,
    ):
        writer = None
        for name, seed, budget in cases:
            futures = [
                pool.submit(trial, name, seed, arm, budget)
                for arm in rng.sample(ARMS, len(ARMS))
            ]
            rows = [p.result() for p in futures]
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(
                name,
                seed,
                {r["arm"]: (r["area"], r["generations"]) for r in rows},
                flush=True,
            )


if __name__ == "__main__":
    main()
    summarize()
