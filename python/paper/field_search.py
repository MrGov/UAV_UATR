"""Experimental EDA-UATR with whole-field sampling and suffix repair."""

from math import ceil, hypot
from time import perf_counter

import torch

from .enhanced import EnhancedSolver
from .learn import state
from .model import Schedule
from .schedule import (
    ENDURANCE,
    FLIGHT_SPEED,
    START,
    TYPES,
    WORK_RATE,
    deadline_for,
    service,
)


class FieldSolver(EnhancedSolver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rank_weight = 0 if self.variant == "A5" else 50
        self.horizon = deadline_for(self.points)
        self.training_deadline = float("inf")
        self.owner = {i: g for g, group in self.groups.items() for i in group}
        self.compat = [
            [k for k, kind in enumerate(TYPES) if kind in p.types] for p in self.points
        ]
        self.travel = [
            [
                hypot(x - p.x, y - p.y) / FLIGHT_SPEED
                for x, y in [(q.x, q.y) for q in self.points] + [START]
            ]
            for p in self.points
        ]
        self.area = {
            g: sum(self.points[i].area for i in ids) for g, ids in self.groups.items()
        }
        self.cost = {}
        for g, ids in self.groups.items():
            # Expected recurring refill flight per unit of useful spraying.
            overhead = 0
            for i in ids:
                p = self.points[i]
                trip = 2 * p.distance / FLIGHT_SPEED
                overhead += p.area * trip / max(ENDURANCE - trip, 1e-9)
            self.cost[g] = overhead / max(self.area[g], 1e-9)

    def priority(self):
        # Noise admits alternatives near the cutoff without uniformly shuffling the map.
        noise = self.rng.uniform(0.003, 0.022)
        return sorted(
            self.groups, key=lambda g: self.cost[g] + self.rng.gauss(0, noise)
        )

    def dispatch(self, sol, i, width, balance, learn):
        p = self.points[i]
        leg = p.distance / FLIGHT_SPEED
        options = []
        for k in self.compat[i]:
            u = sol.fleet[k]
            last = u.path[-1] if u.path else None
            travel = self.travel[i][last.id if last else -1]
            arrival = travel + (last.end if last else 0)
            if arrival >= self.horizon or u.endurance - travel < leg:
                continue
            cap = service(self.horizon - arrival, u.endurance - travel, u.volume, leg)[
                0
            ]
            if cap > 0:
                options.append((travel + balance * arrival / self.horizon, k, cap))
        limit = min(p.limit, len(options))
        need = p.area / WORK_RATE
        if not limit or sum(x[2] for x in options) < need - 1e-8:
            return False
        if (
            learn
            and len(options) > width
            and self.rng.random() >= self.params.exploration_prob
            # A6 must consume the same exploration draw as A5.
            and self.model is not None
        ):
            with torch.no_grad():
                scores = self.model(state(self.points, p, sol))[0].tolist()
            order = sorted(options, key=lambda x: -scores[x[1]])
            ranks = {k: pos for pos, (_, k, _) in enumerate(order)}
            # A5 still pays for inference and ranking. Ties follow stable UAV order.
            options.sort(key=lambda x: x[0] + self.rank_weight * ranks[x[1]] / len(ranks))
        else:
            options.sort()
        # Extend the team only until its actual remaining capacity covers this point.
        team, capacity = [], 0
        for _, k, cap in options[:limit]:
            team.append(k)
            capacity += cap
            if len(team) >= min(width, limit) and capacity >= need:
                return sol.assign(p, sorted(team), self.points)
        team = [k for _, k, _ in sorted(options, key=lambda x: -x[2])[:limit]]
        return sol.assign(p, sorted(team), self.points)

    def fill(self, sol, fields, learn=False):
        balance = self.rng.choice((30, 80, 150, 300))
        extra = self.rng.choice((0, 1, 2))
        for g in fields:
            if perf_counter() >= self.training_deadline:
                break
            cut = len(sol.seq)
            ids = self.groups[g].copy()
            self.rng.shuffle(ids)
            for i in ids:
                p = self.points[i]
                width = ceil(p.area / (WORK_RATE * self.horizon)) + self.rng.randint(
                    0, extra
                )
                if learn:
                    weights = self.q[min(len(sol.seq), self.length - 1), i].tolist()
                    width = self.rng.choices(range(1, len(TYPES) + 1), weights)[0]
                if not self.dispatch(sol, i, width, balance, learn):
                    sol.truncate(cut)
                    break
        return sol

    def initialize(self, i):
        return self.fill(Schedule(), self.priority())

    def sample(self):
        remaining = self.priority()
        order = []
        pos = 0
        while remaining:
            window = remaining[:6]
            row = self.q[min(pos, self.length - 1)].sum(dim=1).tolist()
            weights = [
                sum(row[i] for i in self.groups[g]) / len(self.groups[g])
                for g in window
            ]
            g = self.rng.choices(window, weights)[0]
            remaining.remove(g)
            order.append(g)
            pos += len(self.groups[g])
        return self.fill(Schedule(), order, learn=True)

    def improve(self, sol):
        if not sol.seq:
            return sol
        g = self.owner[self.rng.choice(sol.seq[-6:]).id]
        cut = next(j for j, p in enumerate(sol.seq) if self.owner[p.id] == g)
        prefix = {self.owner[p.id] for p in sol.seq[:cut]}
        # Share only immutable visits. Never mutate a stored incumbent or another elite.
        trial = Schedule()
        trial.seq = sol.seq.copy()
        for u, v in zip(trial.fleet, sol.fleet):
            u.path, u.volume, u.endurance = v.path.copy(), v.volume, v.endurance
        trial.truncate(cut)
        free = [f for f in self.priority() if f not in prefix]
        for _ in range(4):
            if perf_counter() >= self.training_deadline:
                break
            trial.truncate(cut)
            self.rng.shuffle(free)
            self.fill(trial, free)
            if trial.score > sol.score:
                return trial
        return sol
