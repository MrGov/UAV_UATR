"""Common deterministic decoder for the paper experiments."""

from .schedule import TYPES, UAV, assign_visit, service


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


def replay(seq, points):
    ids = {p.id for p in seq}
    if len(ids) != len(seq) or any(set(points[p.id].related) - ids for p in seq):
        return None
    sol = Schedule()
    for p in seq:
        if not sol.assign(points[p.id], p.assigned, points):
            return None
    return sol
