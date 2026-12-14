"""Shared representation and resource checks for the five adapted solvers."""

from dataclasses import dataclass
from math import dist, ceil
from random import Random
from time import perf_counter

from ..model import Schedule
from ..schedule import deadline_for, START, TYPES, WORK_RATE
from .settings import settings

POLICIES = ("random", "arrival")


@dataclass
class Candidate:
    # Retain rejected fields in the chromosome, so they can move up in later trials.
    order: tuple
    widths: dict
    solution: Schedule
    accepted: tuple
    key: tuple


def ox(rng, a, b, fraction=None):
    """Order crossover, returning the child and the set inherited from a."""
    n = len(a)
    length = rng.randint(1, max(1, n - 1)) if fraction is None else max(1, round(n * fraction))
    start = rng.randrange(n - length + 1)
    end = start + length
    fixed = set(a[start:end])
    rest = [g for g in (*b[end:], *b[:end]) if g not in fixed]
    return rest[n - end :] + list(a[start:end]) + rest[: n - end], fixed


def rank(c):
    return c.key


def elite(pool, size):
    """Prefer distinct chromosomes, retaining duplicates only to fill vacancies."""
    unique, copies = [], []
    seen = set()
    for c in sorted(pool, key=rank, reverse=True):
        key = (c.order, tuple(c.widths[g] for g in c.order))
        (copies if key in seen else unique).append(c)
        seen.add(key)
    return (unique + copies)[:size]


class OutOfTime(Exception):
    pass


class Search:
    name = None

    def __init__(self, points, seed, population, policy="random"):
        if policy not in POLICIES:
            raise ValueError(f"Unknown baseline dispatch policy: {policy}")
        self.policy = policy
        self.seed = seed
        self.priorities = {}
        self.start = perf_counter()
        self.points = points
        self.work_deadline = deadline_for(points)
        self.rng = Random(seed)
        self.size = population
        self.params = settings(self.name, points, population) if self.name else {}
        self.groups = {
            p.id: tuple(sorted((p.id, *p.related)))
            for p in points
            if p.id == min((p.id, *p.related))
        }
        self.fields = tuple(self.groups)
        self.owner = {i: g for g, ids in self.groups.items() for i in ids}
        self.xy = {-1: START}
        self.work, self.limit = {}, {}
        self.compatible = [[k for k, t in enumerate(TYPES) if t in p.types] for p in points]
        for g, ids in self.groups.items():
            self.xy[g] = tuple(
                sum(getattr(points[i], axis) for i in ids) / len(ids) for axis in ("x", "y")
            )
            self.work[g] = sum(points[i].area for i in ids) / WORK_RATE
            self.limit[g] = max(1, max(min(points[i].limit, len(self.compatible[i])) for i in ids))
        self.best = None
        self.generations = 0
        self.deadline = float("inf")

    def distance(self, i, j):
        return dist(self.xy[i], self.xy[j])

    def nearest(self, group, start=-1):
        remaining = list(group)
        route = []
        while remaining:
            start = min(remaining, key=lambda j: self.distance(start, j))
            route.append(start)
            remaining.remove(start)
        return route

    def widths(self):
        if self.policy == "random":
            return {g: self.rng.randint(1, self.limit[g]) for g in self.fields}
        # Reproduce the original arrival-based adapter for sensitivity checks.
        return {
            g: self.rng.randint(
                min(self.limit[g], max(1, ceil(self.work[g] / self.work_deadline))), self.limit[g]
            )
            for g in self.fields
        }

    def mutate(self, widths, group):
        g = self.rng.choice(group)
        return {**widths, g: self.rng.randint(1, self.limit[g])}

    def check(self):
        if perf_counter() >= self.deadline:
            raise OutOfTime

    def random_teams(self, i, position, eligible, width):
        # Shared random numbers keep a fixed prefix stable during SEAA anchoring.
        key = (i, position)
        if key not in self.priorities:
            shuffle = Random(f"{self.seed}/{i}/{position}")
            self.priorities[key] = shuffle.sample(self.compatible[i], len(self.compatible[i]))
        draw = [k for k in self.priorities[key] if k in eligible]
        size = min(width, self.points[i].limit, len(draw))
        if size:
            yield sorted(draw[:size])
            if size < len(draw):
                # Swap the last sampled member for another, without increasing the crew.
                yield sorted(draw[: size - 1] + [draw[size]])

    def place(self, sol, g, width):
        """Commit a whole field or undo every visit, including resource changes."""
        cut = len(sol.seq)
        for i in self.groups[g]:
            p = self.points[i]
            arrivals = sol.reachable(p, self.points, self.compatible[i])
            if self.policy == "random":
                teams = self.random_teams(i, len(sol.seq), {k for _, k in arrivals}, width)
            else:
                crew = [k for _, k in sorted(arrivals)[: p.limit]]
                teams = [sorted(crew[:width])]
                if len(crew) > width:
                    teams.append(sorted(crew))
            if any(sol.assign(p, team, self.points) for team in teams):
                continue
            sol.truncate(cut)
            return False
        return True

    def record(self, order, widths, sol, accepted):
        c = Candidate(
            tuple(order), widths, sol, tuple(accepted), (sol.score, -sum(p.end for p in sol.seq))
        )
        self.check()
        if self.best is None or c.key > self.best.key:
            self.best = c
        return c

    def evaluate(self, order, widths):
        sol, accepted = Schedule(), []
        for g in order:
            self.check()
            if self.place(sol, g, widths[g]):
                accepted.append(g)
        return self.record(order, widths, sol, accepted)

    def run(self, iterations, deadline=float("inf")):
        self.deadline = deadline
        try:
            self.check()
            self.search(iterations)
        except OutOfTime:
            pass
        return (self.best.solution if self.best else Schedule()), self.generations
