"""Exhaustive oracle for tiny instances under the same deterministic service model."""

from itertools import combinations
from copy import deepcopy
from math import comb
from .schedule import TYPES
from .model import Schedule


def tiny_optimum(points):
    teams = []
    # Enumerating permutations and teams grows factorially. Reject oversized diagnostics.
    bounds = [1]
    for p in points:
        allowed = [i for i, t in enumerate(TYPES) if t in p.types]
        count = sum(comb(len(allowed), k) for k in range(1, min(p.limit, len(allowed)) + 1))
        bounds.append(0)
        for j in range(len(bounds) - 1, 0, -1):
            bounds[j] += j * count * bounds[j - 1]
        if sum(bounds) > 250000:
            raise ValueError("Instance exceeds the tiny enumeration budget")
        teams.append(
            [
                team
                for k in range(1, min(p.limit, len(allowed)) + 1)
                for team in combinations(allowed, k)
            ]
        )
    best = Schedule()

    def visit(sol, selected):
        nonlocal best
        if sol.score > best.score and all(set(p.related) <= selected for p in sol.seq):
            best = sol
        for p in points:
            if p.id in selected:
                continue
            for team in teams[p.id]:
                trial = deepcopy(sol)
                if trial.assign(p, team, points):
                    visit(trial, selected | {p.id})

    visit(Schedule(), set())
    return best
