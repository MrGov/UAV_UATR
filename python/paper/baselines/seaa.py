"""Sector scanning, energy-aware anchoring, tail balancing and cycle merging."""

from math import atan2, ceil, isfinite, sqrt, tau
from time import perf_counter

from .common import Search, rank
from ..schedule import START, TYPES


def cycles(solution, owner):
    """Return (field block, ends at a recharge) pairs, separately for each UAV."""
    routes = []
    for u in solution.fleet:
        route, block = [], []
        charged = False
        for visit in u.path:
            g = owner[visit.id]
            if not block or block[-1] != g:
                if charged:
                    route.append((block, True))
                    block, charged = [], False
                block.append(g)
            charged |= visit.charges > 0
        if block:
            route.append((block, charged))
        routes.append(route)
    return routes


def reorder(order, subset, replacement):
    items = iter(replacement)
    return [next(items) if g in subset else g for g in order]


def select(pool, size, progress):
    # Adapt Eq. (2) to the area objective: break ties by normalized completion
    # quality and the distance between binary assignment vectors.
    chosen, signatures = [], []
    for c in sorted(pool, key=rank, reverse=True):
        signature = frozenset((p.id, k) for p in c.solution.seq for k in p.assigned)
        signatures.append((c, signature))
    distances = [float("inf")] * len(signatures)
    while len(chosen) < size:
        area = signatures[0][0].key[0]
        tied = [i for i, (c, _) in enumerate(signatures) if c.key[0] == area]
        scale = max(distances[i] for i in tied)
        lo, hi = signatures[tied[-1]][0].key[1], signatures[0][0].key[1]

        def preference(i):
            quality = (signatures[i][0].key[1] - lo) / max(hi - lo, 1e-12)
            diversity = sqrt(distances[i] / scale) if scale and isfinite(scale) else 0
            return quality + (1 - progress) * diversity

        idx = max(tied, key=preference)
        c, s = signatures.pop(idx)
        chosen.append(c)
        distances.pop(idx)
        for i, (_, other) in enumerate(signatures):
            distances[i] = min(distances[i], len(s ^ other))
    return chosen


class SEAA(Search):
    name = "seaa"

    def two_opt(self, route, start=-1):
        path = [start, *route]
        for i in range(1, len(path) - 1):
            for j in range(i + 1, len(path)):
                a, b, c = path[i - 1], path[i], path[j]
                gain = self.distance(a, b) - self.distance(a, c)
                if j + 1 < len(path):
                    d = path[j + 1]
                    gain += self.distance(c, d) - self.distance(b, d)
                if gain > 1e-8:
                    path[i : j + 1] = reversed(path[i : j + 1])
        return path[1:]

    def far_first(self, group):
        first = max(group, key=lambda g: self.distance(-1, g))
        return [first] + self.nearest([g for g in group if g != first], first)

    def initial(self, i):
        widths = self.widths()
        if i == 0:
            order = self.far_first(self.fields)
        elif i % 3 == 1:
            order = self.rng.sample(self.fields, len(self.fields))
        else:
            factor = self.rng.gauss(self.params["load_mean"], self.params["load_sigma"])
            while factor <= 0:
                factor = self.rng.gauss(self.params["load_mean"], self.params["load_sigma"])
            load = sum(self.work[g] / widths[g] for g in self.fields)
            sectors = max(1, ceil(load / (self.work_deadline * factor)))
            span = tau / sectors
            angle = i * span / self.size + self.rng.random() * self.params["angle_epsilon"]
            buckets = {}
            for g in self.fields:
                x, y = self.xy[g]
                bearing = (atan2(y - START[1], x - START[0]) - angle) % tau
                buckets.setdefault(int(bearing / span), []).append(g)
            blocks = [self.far_first(buckets[k]) for k in sorted(buckets)]
            blocks.sort(key=lambda b: -sum(self.work[g] / widths[g] for g in b))
            order = [g for b in blocks for g in self.two_opt(b)]
        return self.evaluate(order, widths)

    def anchor(self, c, k):
        # Re-read the selected UAV's path after each edit. A shared field has one slot.
        locked = -1
        while True:
            route = cycles(c.solution, self.owner)[k]
            idx = next(
                (
                    i
                    for i, (b, charge) in enumerate(route)
                    if charge and c.order.index(b[-1]) > locked
                ),
                None,
            )
            if idx is None:
                return c
            anchor = route[idx][0][-1]
            locked = c.order.index(anchor)
            suffix = [g for b, _ in route[idx + 1 :] for g in b]
            if len(suffix) < 2:
                return c
            proposal = self.two_opt(self.nearest(suffix, anchor), anchor)
            if proposal != suffix:
                order = reorder(c.order, set(suffix), proposal)
                c = self.evaluate(order, c.widths)

    def balance(self, c):
        # A field is movable only if no participating UAV locked it.
        frozen = set()
        for route in cycles(c.solution, self.owner):
            for block, charged in route:
                if charged:
                    frozen.update(block)
        free = [g for g in c.order if g not in frozen]
        free.sort(key=lambda g: -self.work[g] / c.widths[g])
        return self.evaluate(reorder(c.order, set(free), free), c.widths)

    def merge(self, c):
        blocks = [b for route in cycles(c.solution, self.owner) for b, _ in route]
        if len(blocks) < 2:
            blocks = [[g] for g in c.order]
        group = list(
            dict.fromkeys(g for b in self.rng.sample(blocks, min(2, len(blocks))) for g in b)
        )
        new = self.two_opt(self.far_first(group))
        order = reorder(c.order, set(group), new)
        return self.evaluate(order, self.mutate(c.widths, group))

    def search(self, iterations):
        pool = [self.initial(i) for i in range(self.size)]
        while self.generations < iterations:
            archive = list(pool)
            for c in pool:
                routes = cycles(c.solution, self.owner)
                active = [k for k in range(len(TYPES)) if routes[k]]
                if not active:
                    archive.append(self.merge(c))
                    continue
                eligible = [
                    k
                    for k in active
                    if routes[k][0][1] and sum(len(b) for b, _ in routes[k][1:]) >= 2
                ]
                k = self.rng.choice(eligible or active)
                group = [g for b, _ in routes[k] for g in b]
                order = reorder(c.order, set(group), self.two_opt(group))
                macro = self.evaluate(order, c.widths)
                micro = self.anchor(macro, k)
                balanced = self.balance(micro)
                archive.extend([macro, micro, balanced, self.merge(balanced)])
            progress = (
                (perf_counter() - self.start) / (self.deadline - self.start)
                if isfinite(self.deadline)
                else (self.generations + 1) / iterations
            )
            pool = select(archive, self.size, min(1, progress))
            self.generations += 1
