"""LEMO-Dist: Gaussian affinity instead of a trained node-pair classifier."""

from itertools import permutations
from math import dist

import torch

from ..schedule import SUPPLY_STATIONS
from .common import Search, elite, ox, rank


def partition(fields, xy):
    """Normalized spectral clustering followed by exact small assignment."""
    coords = torch.tensor([xy[g] for g in fields], dtype=torch.float64)
    k = min(len(fields), len(SUPPLY_STATIONS))
    if len(fields) == k:
        groups = [[g] for g in fields]
    else:
        d = torch.cdist(coords, coords, compute_mode="donot_use_mm_for_euclid_dist")
        sigma = d[d > 0].median() if (d > 0).any() else 1.0
        affinity = torch.exp(-0.5 * (d / sigma).square()).fill_diagonal_(0)
        inv = affinity.sum(1).clamp_min(1e-12).rsqrt()
        _, vectors = torch.linalg.eigh(inv[:, None] * affinity * inv[None, :])
        features = torch.nn.functional.normalize(vectors[:, -k:], dim=1)
        seeds = [0]
        while len(seeds) < k:
            gap = torch.cdist(features, features[seeds]).amin(1)
            gap[seeds] = -1
            seeds.append(int(gap.argmax()))
        centers = features[seeds]
        for _ in range(30):
            distances = torch.cdist(features, centers)
            labels = distances.argmin(1)
            for j in range(k):
                if not (labels == j).any():
                    gap = distances.amin(1)
                    gap[torch.bincount(labels, minlength=k)[labels] < 2] = -1
                    labels[gap.argmax()] = j
            updated = torch.stack([features[labels == j].mean(0) for j in range(k)])
            if torch.equal(centers, updated):
                break
            centers = updated
        groups = [[g for g, label in zip(fields, labels.tolist()) if label == j] for j in range(k)]

    def cost(stations):
        return sum(
            sum(dist(xy[g], s) for g in group) / len(group) for group, s in zip(groups, stations)
        )

    stations = min(permutations(SUPPLY_STATIONS, k), key=cost)
    return [
        sorted(group, key=lambda g: dist(xy[g], s)) for s, group in sorted(zip(stations, groups))
    ]


def move(rng, order, op):
    """Relocate 1/3, swap 1:1, 2:1, 2:2, 3:2 or cycle three genes."""
    n = len(order)
    if op < 2:
        size = (1, 3)[op]
        if n <= size:
            return order
        i = rng.randrange(n - size + 1)
        rest = order[:i] + order[i + size :]
        j = rng.choice([j for j in range(len(rest) + 1) if j != i])
        return rest[:j] + order[i : i + size] + rest[j:]
    if op == 6:
        if n < 3:
            return order
        a, b, c = rng.sample(range(n), 3)
        new = order.copy()
        new[a], new[b], new[c] = order[c], order[a], order[b]
        return new
    x, y = [(1, 1), (2, 1), (2, 2), (3, 2)][op - 2]
    if n < x + y:
        return order
    i = rng.randrange(n - x - y + 1)
    j = rng.randint(i + x, n - y)
    return order[:i] + order[j : j + y] + order[i + x : j] + order[i : i + x] + order[j + y :]


class LEMODist(Search):
    name = "lemo-dist"

    def merge(self, c, group):
        # Concatenate primary-UAV routes, then append currently unscheduled genes.
        paths = {}
        for p in c.solution.seq:
            if p.id in group:
                paths.setdefault(p.assigned[0], []).append(p.id)
        tour = [g for path in paths.values() for g in path]
        return tour + [g for g in c.order if g in group and g not in tour]

    def combine(self, context, local, widths):
        # Re-split the merged permutation on the shared, resource-constrained fleet.
        genes = iter(local)
        order = [next(genes) if g in local else g for g in context.order]
        return self.evaluate(order, {**context.widths, **{g: widths[g] for g in local}})

    def round_of_search(self, groups, iterations):
        n = len(groups)
        count = self.params["per_cluster"]
        pools = [[] for _ in groups]
        fraction = [self.rng.choice([0.25, 0.5, 0.75]) for _ in groups]
        ops = self.params["neighborhoods"]
        neighborhoods = [self.rng.sample(range(ops), ops) for _ in groups]
        for i in range(count):
            # Interleave regions to avoid assigning the entire fleet to one station first.
            blocks = [self.rng.sample(b, len(b)) if i else b for b in groups]
            order = [b[j] for j in range(max(map(len, blocks))) for b in blocks if j < len(b)]
            c = self.evaluate(order, self.widths())
            for pool in pools:
                pool.append(c)
        stagnant = 0
        while self.generations < iterations and stagnant < self.params["stagnation"]:
            previous = self.best.key[0]
            cross_gain, local_gain = [], []
            for j, group in enumerate(groups):
                context = self.best
                # Re-score parents in the same context before tournaments.
                pool = [
                    self.combine(context, [g for g in c.order if g in group], c.widths)
                    for c in pools[j]
                ]
                pool.append(context)
                a, b = [
                    max(self.rng.choices(pool, k=self.params["tournament"]), key=rank)
                    for _ in range(2)
                ]
                if self.rng.random() < self.params["crossover"]:
                    local, fixed = ox(
                        self.rng, self.merge(a, group), self.merge(b, group), fraction[j]
                    )
                else:
                    local, fixed = [g for g in a.order if g in group], set(group)
                widths = {g: (a if g in fixed else b).widths[g] for g in group}
                child = self.combine(context, local, widths)
                cross_gain.append(max(0, child.key[0] - max(a.key[0], b.key[0])))
                current = child
                step = 0
                while step < ops:
                    op = neighborhoods[j][step]
                    trial_order = move(self.rng, local, op)
                    trial = self.combine(context, trial_order, self.mutate(current.widths, group))
                    if trial.key > current.key:
                        current, local, step = trial, trial_order, 0
                    else:
                        step += 1
                local_gain.append(current.key[0] - child.key[0])
                pools[j] = elite(pool + [child, current], count)

            for gains, params in ((cross_gain, fraction), (local_gain, neighborhoods)):
                source = max(range(n), key=gains.__getitem__)
                target = min(range(n), key=gains.__getitem__)
                if gains[source] > gains[target]:
                    params[target] = params[source]
            self.generations += 1
            stagnant = stagnant + 1 if self.best.key[0] == previous else 0

    def search(self, iterations):
        groups = partition(self.fields, self.xy)
        while self.generations < iterations:
            self.round_of_search(groups, iterations)
