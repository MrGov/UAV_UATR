"""Continuous-time mixed integer model for the paper decoder's service policy."""

import argparse
import json
from dataclasses import replace
from math import ceil, hypot, isclose
from pathlib import Path
from random import Random

import gurobipy as gp
from gurobipy import GRB

from .schedule import (
    START,
    TYPES,
    WORK_RATE,
    FLIGHT_SPEED,
    deadline_for,
    ENDURANCE,
    VOLUME,
    Point,
    read_map,
    supply_distance,
)
from .model import replay

# Numerical convention for a strictly positive contribution or final spray segment.
EPS = 1e-5


def demo():
    return [
        Point(0, 500, 300, 36000, 2, (0,), related=(1,), distance=supply_distance(500, 300)),
        Point(1, 520, 300, 7200, 1, (1,), related=(0,), distance=supply_distance(520, 300)),
    ]


def build(points):
    deadline = deadline_for(points)
    m = gp.Model("cooperative_field_scheduling")
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    m.Params.MIPGap = 0
    m.Params.Threads = 1
    binary = GRB.BINARY
    groups = {}
    membership = {}
    for i, p in enumerate(points):
        group = tuple(sorted({i, *p.related}))
        if p.id != i or any(
            not 0 <= j < len(points) or {j, *points[j].related} != set(group) for j in group
        ):
            raise ValueError("Invalid field partition or point IDs")
        if not (p.area > 0 and p.limit >= 1 and 0 <= 2 * p.distance / FLIGHT_SPEED < ENDURANCE):
            raise ValueError("Unsupported workload, crew limit or supply distance")
        if group not in groups:
            groups[group] = m.addVar(vtype=binary, name=f"field_{group[0]}")
        membership[i] = groups[group]
    end = m.addVars(len(points), ub=deadline, name="completion")
    rank = m.addVars(len(points), ub=len(points), name="order")
    active, arrival, before, after, tank, remaining, witness, work = ({} for _ in range(8))
    for i, p in enumerate(points):
        d = p.distance / FLIGHT_SPEED
        c = min(VOLUME, ENDURANCE - 2 * d)
        max_refills = 1 + ceil(deadline / (c + 2 * d))
        for k, t in enumerate(TYPES):
            if t not in p.types:
                continue

            def var(name, **kwargs):
                return m.addVar(name=f"{name}_{i}_{k}", **kwargs)

            ik = (i, k)
            x = active[ik] = var("serve", vtype=binary)
            a = arrival[ik] = var("arrival", ub=deadline)
            b = before[ik] = var("arrival_energy", lb=d, ub=ENDURANCE)
            v = tank[ik] = var("arrival_volume", ub=VOLUME)
            b1 = after[ik] = var("exit_energy", ub=ENDURANCE)
            v1 = remaining[ik] = var("exit_volume", ub=VOLUME)
            w = work[ik] = var("work", ub=deadline)
            n = var("trips", vtype=GRB.INTEGER, ub=max_refills)
            refill = var("refilled", vtype=binary)
            saturated = var("saturated", vtype=binary)
            finish = witness[ik] = var("finisher", vtype=binary)
            spare = var("energy_for_spray", ub=ENDURANCE)
            first = var("first_capacity", ub=ENDURANCE)
            last = var("last_spray", ub=ENDURANCE)
            idle = var("ground_wait", ub=2 * d)
            m.addConstr(spare == b - d)
            m.addGenConstrMin(first, [spare, v])
            m.addConstr(n >= refill)
            m.addConstr(n <= max_refills * refill)
            m.addConstr(refill <= x)
            m.addConstr(w >= EPS * x)
            m.addConstr(w <= deadline * x)
            m.addConstr(last >= EPS * refill)
            m.addConstr((refill == 0) >> (last <= first))
            m.addConstr((refill == 0) >> (w == last))
            m.addConstr((refill == 0) >> (b1 == b - w))
            m.addConstr((refill == 0) >> (v1 == v - w))
            m.addConstr((refill == 1) >> (last <= c))
            m.addConstr((refill == 1) >> (w == first + (n - 1) * c + last))
            m.addConstr((refill == 1) >> (b1 == ENDURANCE - d - last))
            m.addConstr((refill == 1) >> (v1 == VOLUME - last))
            # Ground waiting is possible only at exhaustion of the final segment.
            m.addConstr(idle <= 2 * d * saturated)
            m.addConstr(last >= first - ENDURANCE * (1 - saturated + refill))
            m.addConstr(last >= c - ENDURANCE * (2 - saturated - refill))
            m.addConstr(finish <= x)
            m.addConstr(idle <= 2 * d * (1 - finish))
            m.addConstr((x == 1) >> (end[i] == a + w + 2 * d * n + idle))
        keys = [key for key in active if key[0] == i]
        m.addConstr(gp.quicksum(active[q] for q in keys) <= p.limit * membership[i])
        m.addConstr(gp.quicksum(witness[q] for q in keys) >= membership[i])
        m.addConstr(gp.quicksum(work[q] for q in keys) * WORK_RATE == p.area * membership[i])
        m.addConstr(end[i] <= deadline * membership[i])

    # Unit flows are open paths. Inactive vehicles have no depot arc.
    used = []
    for k, t in enumerate(TYPES):
        sites = [i for i in range(len(points)) if (i, k) in active]
        depart = m.addVars(sites, vtype=binary, name=f"depot_{k}")
        arcs = m.addVars(
            [(i, j) for i in sites for j in sites if i != j], vtype=binary, name=f"route_{k}"
        )
        use = m.addVar(vtype=binary, name=f"use_{k}")
        used.append(use)
        m.addConstr(depart.sum() == use)
        if k and t == TYPES[k - 1]:
            m.addConstr(use <= used[k - 1])
        for j in sites:
            travel = hypot(points[j].x - START[0], points[j].y - START[1]) / FLIGHT_SPEED
            m.addConstr(depart[j] + arcs.sum("*", j) == active[j, k])
            m.addConstr(arcs.sum(j, "*") <= active[j, k])
            m.addConstr((depart[j] == 1) >> (arrival[j, k] == travel))
            m.addConstr((depart[j] == 1) >> (before[j, k] == ENDURANCE - travel))
            m.addConstr((depart[j] == 1) >> (tank[j, k] == VOLUME))
            for i in sites:
                if i == j:
                    continue
                leg = hypot(points[j].x - points[i].x, points[j].y - points[i].y) / FLIGHT_SPEED
                arc = arcs[i, j]
                m.addConstr((arc == 1) >> (rank[j] >= rank[i] + 1))
                m.addConstr((arc == 1) >> (arrival[j, k] == end[i] + leg))
                m.addConstr((arc == 1) >> (before[j, k] == after[i, k] - leg))
                m.addConstr((arc == 1) >> (tank[j, k] == remaining[i, k]))
    m.setObjective(gp.quicksum(p.area * membership[p.id] for p in points), GRB.MAXIMIZE)
    return m, active, rank, end


def solve(points, seconds=60, export=None):
    m, active, rank, end = build(points)
    try:
        if export:
            m.write(str(export))
        m.Params.TimeLimit = seconds
        m.optimize()
        result = dict(status=m.Status, best_bound=m.ObjBound, runtime=m.Runtime)
        if m.SolCount:
            seq = []
            for p in sorted(points, key=lambda p: rank[p.id].X):
                team = tuple(
                    k for k in range(len(TYPES)) if (p.id, k) in active and active[p.id, k].X > 0.5
                )
                if team:
                    seq.append(replace(p, assigned=team))
            checked = replay(seq, points)
            if (
                checked is None
                or not isclose(checked.score, m.ObjVal, abs_tol=1e-5)
                or any(
                    set(a.assigned) != set(b.assigned) or abs(a.end - end[a.id].X) > 1e-4
                    for a, b in zip(checked.seq, seq)
                )
            ):
                raise ArithmeticError(
                    "Solver incumbent does not replay under the scheduling policy"
                )
            result.update(
                area=checked.score,
                gap=m.MIPGap,
                visits=[(p.id, p.assigned, p.end) for p in checked.seq],
            )
        return result
    finally:
        m.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", nargs="?", type=Path, help="omit to solve the two-subregion demo")
    parser.add_argument("--instance-seed", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--export", type=Path, help="write a Gurobi LP or MPS file")
    args = parser.parse_args()
    points = read_map(args.map, Random(args.instance_seed)) if args.map else demo()
    print(json.dumps(solve(points, args.seconds, args.export)))
