from dataclasses import dataclass, replace
from math import floor, hypot, isfinite
from random import Random
from time import perf_counter

import torch
from .schedule import TYPES, START
from .learn import UATR, state, train_elites
from .model import Schedule, replay


@dataclass(frozen=True)
class Parameters:
    population: int = 20
    eda_alpha: float = 0.1
    replacement_rate: float = 0.5
    exploration_prob: float = 0.1
    discount_gamma: float = 0.8
    adam_lr: float = 0.001

    def __post_init__(self):
        if not isinstance(self.population, int) or self.population < 2:
            raise ValueError("population must be an integer >= 2")
        for name in ("eda_alpha", "replacement_rate", "exploration_prob", "discount_gamma"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not isfinite(self.adam_lr) or self.adam_lr <= 0:
            raise ValueError("adam_lr must be positive and finite")


class Solver:
    def __init__(self, points, seed, population, variant, **settings):
        self.params = Parameters(population, **settings)
        self.points = points
        self.rng = Random(seed)
        self.population = population
        self.variant = variant
        self.q = torch.full((len(points), len(points), len(TYPES)), 1 / (len(points) * len(TYPES)))
        self.length = 1
        self.groups = {min((p.id, *p.related)): sorted((p.id, *p.related)) for p in points}
        self.model = None
        if variant not in ("rule", "A6"):
            torch.manual_seed(seed)
            self.model = UATR().eval()
            self.opt = torch.optim.Adam(self.model.parameters(), lr=self.params.adam_lr)

    def team(self, p, sol, mode):
        ids = [k for k, t in enumerate(TYPES) if t in p.types]
        count = min(len(ids), p.limit, max(1, p.count))
        if mode == "random":
            return self.rng.sample(ids, count)
        if mode == "rule" or self.variant == "rule":

            def arrival(k):
                path = sol.fleet[k].path
                if path:
                    q = self.points[path[-1].id]
                    return path[-1].end + hypot(q.x - p.x, q.y - p.y) / 10
                return hypot(START[0] - p.x, START[1] - p.y) / 10

            return sorted(ids, key=arrival)[:count]
        if self.rng.random() < self.params.exploration_prob:
            return self.rng.sample(ids, count)
        with torch.no_grad():
            logits, _ = self.model(state(self.points, p, sol))
        return sorted(ids, key=lambda k: float(logits[k]), reverse=True)[:count]

    def construct(self, order, mode):
        # A failed subregion withdraws its whole field. Replay the remaining order.
        while True:
            sol = Schedule()
            for p in order:
                if not sol.assign(p, self.team(p, sol, mode), self.points):
                    removed = {p.id, *p.related}
                    order = [q for q in order if q.id not in removed]
                    break
            else:
                return sol

    def initialize(self, i):
        order = list(self.points)
        self.rng.shuffle(order)
        mode = "random"
        if i % 2:
            order.sort(key=lambda p: hypot(p.x - START[0], p.y - START[1]))
            mode = "rule"
        order = [
            replace(p, count=self.rng.randint(1, min(p.limit, sum(t in p.types for t in TYPES))))
            for p in order
        ]
        return self.construct(order, mode)

    def sample(self):
        order = []
        available = list(range(len(self.points)))
        for pos in range(self.length):
            rows = self.q[pos].tolist()
            j = self.rng.choices(available, [sum(rows[i]) for i in available])[0]
            available.remove(j)
            count = self.rng.choices(range(1, len(TYPES) + 1), rows[j])[0]
            order.append(replace(self.points[j], count=count))
        chosen = {p.id for p in order}
        for p in order.copy():
            for j in p.related:
                if j not in chosen:
                    order.append(replace(self.points[j], count=p.count))
                    chosen.add(j)
        return self.construct(order, "learn")

    def update(self, elites):
        self.length = max(1, self.length, max(len(s.seq) for s in elites))
        if self.variant not in ("uniform", "A4"):
            counts = torch.zeros_like(self.q)
            for s in elites:
                for p in s.seq:
                    counts[p.no : self.length, p.id, len(p.assigned) - 1] += 1
            alpha = self.params.eda_alpha
            for j in range(self.length):
                weight = alpha * counts[j] / ((j + 1) * len(elites))
                self.q[j] = ((1 - alpha) * self.q[j] + weight).clamp_min(1e-12)
        if self.model is not None:
            self.train_population(elites)

    def train_population(self, elites):
        train_elites(self.model, self.opt, self.points, elites, self.params.discount_gamma)

    def insertion_team(self, p, prefix):
        return tuple(self.team(p, prefix, "learn"))

    def insert_field(self, sol, group, tail=False):
        order = list(sol.seq)
        self.rng.shuffle(group)
        for j in group:
            slot = len(order) if tail else self.rng.randrange(len(order) + 1)
            prefix = Schedule()
            for q in order[:slot]:
                if not prefix.assign(q, q.assigned, self.points):
                    return None
            p = self.points[j]
            weights = self.q[min(slot, self.length - 1), j].tolist()
            p = replace(p, count=self.rng.choices(range(1, len(TYPES) + 1), weights)[0])
            order.insert(slot, replace(p, assigned=self.insertion_team(p, prefix)))
        return replay(order, self.points)

    def improve(self, sol):
        paths = [u.path for u in sol.fleet if len(u.path) > 1]
        if paths:
            a, b = self.rng.sample(self.rng.choice(paths), 2)
            order = list(sol.seq)
            order[a.no], order[b.no] = order[b.no], order[a.no]
            trial = replay(order, self.points)
            if trial and sum(p.end for p in trial.seq) < sum(p.end for p in sol.seq):
                sol = trial
        ids = {p.id for p in sol.seq}
        available = [g for g in self.groups if g not in ids]
        occupied = [g for g in self.groups if g in ids]
        if occupied and available:

            def efficiency(g):
                visits = [v for u in sol.fleet for v in u.path if v.id in self.groups[g]]
                return self.points[g].total / max(1e-9, sum(v.end - v.start for v in visits))

            removed = min(self.rng.choices(occupied, k=2), key=efficiency)
            larger = [g for g in available if self.points[g].total > self.points[removed].total]
            if larger:
                partial = replay(
                    [p for p in sol.seq if p.id not in self.groups[removed]], self.points
                )
                if partial:
                    trial = self.insert_field(partial, self.groups[self.rng.choice(larger)].copy())
                    if trial and trial.score > sol.score:
                        sol = trial
        for tail in (False, True):
            ids = {p.id for p in sol.seq}
            choices = [g for g in self.groups if g not in ids]
            if choices:
                trial = self.insert_field(sol, self.groups[self.rng.choice(choices)].copy(), tail)
                if trial and trial.score > sol.score:
                    sol = trial
        return sol

    def run(self, iterations, deadline=float("inf")):
        self.training_deadline = deadline
        best = Schedule()

        def record(s):
            nonlocal best
            if s.score > best.score and perf_counter() <= deadline:
                best = s

        elites = []
        for i in range(self.population):
            if perf_counter() >= deadline:
                return best, 0
            s = self.initialize(i)
            record(s)
            elites.append(s)
        generation = 0
        replacements = floor(self.population * self.params.replacement_rate + 0.5)
        keep = self.population - replacements
        while generation < iterations and perf_counter() < deadline:
            self.update(elites)
            pool = []
            for i in range(self.population):
                for build in (self.sample, lambda: self.initialize(i)):
                    if perf_counter() >= deadline:
                        return best, generation
                    candidate = build()
                    record(candidate)
                    pool.append(candidate)
            elites = sorted(elites, key=lambda s: -s.score)[:keep] + [
                max(self.rng.choices(pool, k=2), key=lambda s: s.score)
                for _ in range(replacements)
            ]
            for i, s in enumerate(elites):
                if perf_counter() >= deadline:
                    return best, generation
                elites[i] = self.improve(s)
                record(elites[i])
            generation += 1
        return best, generation
