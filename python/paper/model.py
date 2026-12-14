"""Common deterministic decoder for the paper experiments."""

from math import hypot

from .schedule import FLIGHT_SPEED, START, TYPES, UAV, assign_visit, service as service


class Schedule:
    def __init__(self):
        self.seq = []
        self.fleet = [UAV() for _ in TYPES]

    @property
    def score(self):
        return sum(p.area for p in self.seq)

    def assign(self, p, team, points):
        if not team or len(team) > p.limit or len(set(team)) != len(team):
            return False
        if any(not 0 <= k < len(TYPES) or TYPES[k] not in p.types for k in team):
            return False
        return assign_visit(self.seq, self.fleet, p, team, points)

    def reachable(self, p, points, compatible):
        """Filter by flight and reserve energy before selecting a crew."""
        arrivals = []
        for k in compatible:
            u = self.fleet[k]
            v = u.path[-1] if u.path else None
            q = points[v.id] if v else None
            x, y = (q.x, q.y) if q else START
            travel = hypot(x - p.x, y - p.y) / FLIGHT_SPEED
            if u.endurance - travel >= p.distance / FLIGHT_SPEED:
                arrivals.append(((v.end if v else 0) + travel, k))
        return arrivals

    def truncate(self, length):
        """Roll back a suffix, restoring the exact resources of the retained prefix."""
        if not 0 <= length <= len(self.seq):
            raise ValueError("Invalid schedule prefix")
        while len(self.seq) > length:
            for k in self.seq.pop().assigned:
                u = self.fleet[k]
                u.path.pop()
                if u.path:
                    u.endurance, u.volume = u.path[-1].endurance, u.path[-1].volume
                else:
                    self.fleet[k] = UAV()


def replay(seq, points):
    ids = {p.id for p in seq}
    if len(ids) != len(seq) or any(set(points[p.id].related) - ids for p in seq):
        return None
    sol = Schedule()
    for p in seq:
        if not sol.assign(points[p.id], p.assigned, points):
            return None
    return sol
