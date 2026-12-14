"""Instance construction and schedule evaluation from main.cpp and solution.cpp."""

from dataclasses import dataclass, field, replace
from ctypes import c_float
from math import hypot
from pathlib import Path

START = (500, 300)
SUPPLY_STATIONS = ((500, 500), (1500, 500), (500, 1500), (1500, 1500))
SUPPLY_DISTANCE_SCALE = hypot(500, 500)  # Center to corner of a 1,000-unit grid cell.
ENDURANCE = 1200
FLIGHT_SPEED = 10
WORK_RATE = 3  # m²/s under the benchmark area convention
TANK_CAPACITY_L = 10.8
APPLICATION_L_PER_HA = 20
# Preserve the integer time unit in the archived instance hashes.
VOLUME = TANK_CAPACITY_L * 10000 / (APPLICATION_L_PER_HA * WORK_RATE)
if VOLUME.is_integer():
    VOLUME = int(VOLUME)
TYPES = (0,) * 7 + (1,) * 8
# main.cpp reads column five as an eligibility code. Code 2 permits either type.
ALLOWED_TYPES = {0: (0,), 1: (1,), 2: (0, 1)}


def deadline_for(points):
    """Work horizon in seconds, based on the original number of tasks."""
    return 20000 if len(points) == 60 else 10000


def f32(value):
    return c_float(value).value


def supply_distance(x, y, stations=SUPPLY_STATIONS):
    return f32(min(hypot(x - sx, y - sy) for sx, sy in stations))


@dataclass
class Point:
    id: int
    x: float
    y: float
    area: float
    limit: int
    types: tuple
    distance: float = 0
    related: tuple = ()
    total: float = 0
    count: int = 0
    assigned: tuple = ()
    no: int = 0
    end: float = 0
    path_indices: tuple = ()


@dataclass
class Visit:
    id: int
    no: int
    start: float
    end: float
    endurance: float
    volume: float
    charges: int


@dataclass
class UAV:
    path: list = field(default_factory=list)
    endurance: float = ENDURANCE
    volume: float = VOLUME

    def before(self, pos):
        # erase_uav_from uses zero for a missing match and excludes path_no-1.
        cut = next((i for i, v in enumerate(self.path) if v.no >= pos), 0)
        visits = self.path[: max(0, cut - 1)]
        return UAV(visits, visits[-1].endurance, visits[-1].volume) if visits else UAV()


def read_map(path, rng, *, stations=SUPPLY_STATIONS):
    points = []
    for line in Path(path).read_text().splitlines():
        x, y, area, limit, kind, *_ = line.split()
        if int(kind) not in ALLOWED_TYPES:
            raise ValueError(f"{path}:{len(points)+1}: invalid UAV type code {kind!r} in column 5")
        # std::stol reads the integer prefix of the supplied decimal coordinates.
        points.append(
            Point(
                len(points),
                int(float(x)),
                int(float(y)),
                int(float(area)),
                int(limit),
                ALLOWED_TYPES[int(kind)],
            )
        )
    if not points:
        raise ValueError(f"Empty map: {path}")
    visited, grouped = set(), set()
    for p in points:
        # Keep the original grouping stream. Only archived runs use random distances.
        draw = rng.random()
        p.distance = f32(draw * 200) if stations is None else supply_distance(p.x, p.y, stations)
        if p.id in visited:
            continue
        group = {p.id}
        for q in points:
            if q.id != p.id and q.id not in grouped and hypot(q.x - p.x, q.y - p.y) < 200:
                if rng.random() < 0.8:
                    group.add(q.id)
        if len(group) > 1:
            grouped.update(group)
        visited.update(group)
        for i in group:
            points[i].related = tuple(sorted(group - {i}))
    for p in points:
        p.total = p.area + sum(points[j].area for j in p.related)
    return points


def service(horizon, endurance, volume, leg):
    """Spray time delivered, residual resources and completed refill trips."""
    first = min(volume, endurance - leg)
    if horizon <= first:
        return horizon, endurance - horizon, volume - horizon, 0
    capacity = min(VOLUME, ENDURANCE - 2 * leg)
    cycle = 2 * leg + capacity
    cycles, remainder = divmod(horizon - first, cycle)
    extra = max(0.0, remainder - 2 * leg)
    count = int(cycles) + int(extra > 0)
    work = first + cycles * capacity + extra
    if not count:
        return first, endurance - first, volume - first, 0
    last = extra if extra else capacity
    return work, ENDURANCE - leg - last, VOLUME - last, count


def assign_visit(seq, fleet, p, team, points):
    """Commit a visit only if the reachable crew finishes by the deadline."""
    deadline = deadline_for(points)
    arrivals = []
    leg = p.distance / FLIGHT_SPEED
    if not 0 <= 2 * leg < ENDURANCE or p.area <= 0:
        return False
    for k in team:
        if not 0 <= k < len(fleet):
            return False
        u = fleet[k]
        v = u.path[-1] if u.path else None
        origin = points[v.id] if v else None
        x, y = (origin.x, origin.y) if v else START
        travel = hypot(x - p.x, y - p.y) / FLIGHT_SPEED
        if u.endurance - travel >= leg:
            arrivals.append((k, (v.end if v else 0) + travel, u.endurance - travel, u.volume))
    need = p.area / WORK_RATE

    def supply(t):
        return sum(service(t - start, e, v, leg)[0] for _, start, e, v in arrivals if start < t)

    if not arrivals or supply(deadline) < need:
        return False
    lo, hi = min(row[1] for row in arrivals), float(deadline)
    for _ in range(64):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if supply(mid) >= need:
            hi = mid
        else:
            lo = mid
    active, indices = [], []
    for k, start, e, v in arrivals:
        work, e, v, n = service(max(0.0, hi - start), e, v, leg)
        if work <= 0:
            continue
        u = fleet[k]
        active.append(k)
        indices.append(len(u.path))
        u.path.append(Visit(p.id, len(seq), start, hi, e, v, n))
        u.endurance, u.volume = e, v
    seq.append(
        replace(
            p, assigned=tuple(active), path_indices=tuple(indices), no=len(seq), end=hi
        )
    )
    return True
