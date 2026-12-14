"""Experimental EDA-UATR with feasible crews and incremental field rollback."""

from math import ceil
from time import perf_counter

import torch

from .learn import state, train_batch
from .model import Schedule
from .schedule import deadline_for, TYPES, WORK_RATE
from .solver import Solver


DEFAULT_TRAIN_FRACTION = 0.5
DEFAULT_ACTOR = "signed"


class EnhancedSolver(Solver):
    def __init__(
        self, *args, training="batch", actor=DEFAULT_ACTOR, train_fraction=None, **kwargs
    ):
        if train_fraction is None:
            train_fraction = DEFAULT_TRAIN_FRACTION if training == "batch" else 1.0
        if training not in ("point", "batch") or actor not in (
            "signed",
            "positive",
            "imitation",
        ):
            raise ValueError("Unknown training strategy")
        if not 0 < train_fraction <= 1 or (
            training == "point" and (actor != "signed" or train_fraction != 1)
        ):
            raise ValueError("Invalid training fraction or point-training override")
        super().__init__(*args, **kwargs)
        self.training = training
        self.actor = actor
        self.train_fraction = train_fraction
        self.training_seconds = 0.0
        self.training_updates = 0

    def train_population(self, elites):
        if self.training == "point":
            return super().train_population(elites)
        start = perf_counter()
        # Filter only the trajectories presented to the network. The EDA
        # distribution, replacement and search still use the entire population.
        if self.train_fraction < 1:
            keep = ceil(len(elites) * self.train_fraction)
            elites = sorted(elites, key=lambda s: -s.score)[:keep]
        self.training_updates += train_batch(
            self.model,
            self.opt,
            self.points,
            elites,
            self.params.discount_gamma,
            actor=self.actor,
            deadline=getattr(self, "training_deadline", float("inf")),
        )
        self.training_seconds += perf_counter() - start

    def crews(self, p, sol, mode):
        compatible = [k for k, t in enumerate(TYPES) if t in p.types]
        arrivals = sol.reachable(p, self.points, compatible)
        ids = [k for _, k in sorted(arrivals)]
        cap = min(p.limit, len(ids))
        if not cap:
            return
        # A point cannot be covered by fewer UAVs even with zero travel/refill time.
        minimum = ceil(p.area / (WORK_RATE * deadline_for(self.points)))
        if minimum > cap:
            return
        count = min(cap, max(minimum, p.count))
        if mode == "rule" or count == len(ids):
            chosen = ids[:count]
        elif mode == "random" or self.rng.random() < self.params.exploration_prob:
            chosen = self.rng.sample(ids, count)
        else:
            with torch.no_grad():
                logits, _ = self.model(state(self.points, p, sol))
            chosen = sorted(ids, key=lambda k: float(logits[k]), reverse=True)[:count]
        yield sorted(chosen)
        # Only use arrival-based repair after the proposed crew has failed.
        if set(chosen) != set(ids[:count]):
            yield sorted(ids[:count])
        if count < cap:
            yield sorted(ids[:cap])

    def place(self, p, sol, mode):
        return any(
            sol.assign(p, team, self.points) for team in self.crews(p, sol, mode)
        )

    def construct(self, order, mode):
        # Linked subpoints may be interleaved. Only the prefix before their first
        # appearance is independent of a failed field. Reschedule the rest.
        sol = Schedule()
        order = list(order)
        while len(sol.seq) < len(order):
            p = order[len(sol.seq)]
            if self.place(p, sol, mode):
                continue
            removed = {p.id, *p.related}
            first = next(i for i, q in enumerate(order) if q.id in removed)
            sol.truncate(first)
            order = [q for q in order if q.id not in removed]
        return sol

    def insertion_team(self, p, prefix):
        # insert_field builds a private prefix, then replays the complete candidate.
        if self.place(p, prefix, "learn"):
            return prefix.seq[-1].assigned
        return ()
