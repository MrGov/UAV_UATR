"""Load-distance initialization, experience-guided clustering search and GA."""

from collections import defaultdict
from math import ceil, dist

from ..schedule import START
from .common import Search, elite, ox, rank


def probabilities(counts, population, smoothing=None):
    if not sum(counts):
        return [1 / len(counts)] * len(counts)
    f = [n / sum(counts) for n in counts]
    lehmer = sum(x * x for x in f) / sum(f)
    c = 1 / population if smoothing is None else smoothing
    weights = [(1 - c) * x + c * lehmer for x in f]
    return [x / sum(weights) for x in weights]


def centroid(coords):
    return tuple(sum(axis) / len(coords) for axis in zip(*coords))


def split_two(block, xy):
    a = xy[block[0]]
    b = max((xy[g] for g in block), key=lambda p: dist(a, p))
    for _ in range(20):
        left = [g for g in block if dist(xy[g], a) <= dist(xy[g], b)]
        right = [g for g in block if g not in left]
        if not right or not left:
            return 0, a
        centers = [centroid([xy[g] for g in part]) for part in (left, right)]
        if centers == [a, b]:
            break
        a, b = centers
    return dist(a, b), max((a, b), key=lambda p: dist(START, p))


class AEDGA(Search):
    name = "aedga"

    def optimize_trip(self, block):
        """Small ant-system adaptation for the new trips from Algorithm 3."""
        if len(block) < 2:
            return block
        trail = defaultdict(lambda: 1.0)
        best, cost = block, float("inf")
        for _ in range(ceil(len(block) * self.params["sigma"])):
            self.check()
            deposits = defaultdict(float)
            for _ in range(self.size):
                remaining, route, length = list(block), [-1], 0
                while remaining:
                    i = route[-1]
                    weights = [trail[i, j] / max(1, self.distance(i, j)) ** 2 for j in remaining]
                    j = self.rng.choices(remaining, weights)[0]
                    length += self.distance(i, j)
                    route.append(j)
                    remaining.remove(j)
                if length < cost:
                    best, cost = route[1:], length
                for edge in zip(route, route[1:]):
                    deposits[edge] += 1 / max(1, length)
            for edge in trail:
                trail[edge] = 0.5 * trail[edge] + deposits[edge]
        return best

    def construct(self, w, widths):
        def pick(candidates, first, second):
            ranks = {g: i for i, g in enumerate(sorted(candidates, key=first))}
            other = {g: i for i, g in enumerate(sorted(candidates, key=second))}
            return min(candidates, key=lambda g: w * ranks[g] + (1 - w) * other[g])

        remaining = list(self.fields)
        blocks = []
        while remaining:
            g = pick(remaining, lambda j: -self.distance(-1, j), self.work.get)
            load = 0
            block = []
            while True:
                block.append(g)
                remaining.remove(g)
                load += self.work[g] / widths[g]
                feasible = [j for j in remaining if load + self.work[j] / widths[j] <= self.work_deadline]
                if not feasible:
                    break
                h = pick(
                    feasible, lambda j: self.distance(g, j), lambda j: -self.work[j] / widths[j]
                )
                if self.distance(g, h) > self.distance(g, -1):
                    break
                g = h
            blocks.append(block)
        return self.dispatch(blocks, widths)

    def split(self, order, widths):
        blocks, load = [[]], 0
        for g in order:
            duration = self.work[g] / widths[g]
            if blocks[-1] and load + duration > self.work_deadline:
                blocks.append([])
                load = 0
            blocks[-1].append(g)
            load += duration
        return blocks

    def dispatch(self, blocks, widths):
        # Use the common dispatch policy in place of the trip MILP.
        order = [g for block in blocks for g in block]
        base = self.evaluate(order, widths)
        failed = set(order) - set(base.accepted)
        if not failed:
            return base
        affected = [b for b in blocks if len(b) > 1 and failed.intersection(b)]
        if not affected:
            return base
        heavy = max(affected, key=lambda b: sum(self.work[g] for g in b))
        pos = next(i for i, g in enumerate(heavy) if g in failed)
        tail = heavy[max(1, pos) :]
        # Give the split tail a new dispatch opportunity before other blocks.
        new = tail + [g for g in order if g not in tail]
        if self.policy == "arrival":
            widths = {**widths, **{g: self.limit[g] for g in tail}}
        trial = self.evaluate(new, widths)
        return max(base, trial, key=rank)

    def local(self, c):
        blocks = self.split(c.order, c.widths)
        candidates = [(split_two(b, self.xy), i) for i, b in enumerate(blocks) if len(b) > 1]
        if not candidates or len(blocks) == 1:
            return self.evaluate(self.nearest(c.order), self.mutate(c.widths, c.order))
        (_, far), i = max(candidates)
        j = min(
            (j for j in range(len(blocks)) if j != i),
            key=lambda j: dist(far, centroid([self.xy[g] for g in blocks[j]])),
        )
        a, b = blocks[i], blocks[j]
        x, y = self.rng.randrange(1, len(a)), self.rng.randrange(len(b))
        blocks[i] = self.optimize_trip(a[:x] + b[y:])
        blocks[j] = self.optimize_trip(b[:y] + a[x:])
        return self.dispatch(blocks, c.widths)

    def search(self, iterations):
        pool = elite(
            [self.construct(i / (self.size - 1), self.widths()) for i in range(self.size)],
            self.size,
        )
        step = self.params["fraction_step"]
        self.counts = [0] * round(self.params["top_fraction"] / step)
        while self.generations < iterations:
            if self.generations == 0:
                idx, parent = None, pool[0]
            else:
                weights = probabilities(self.counts, self.size, self.params["smoothing"])
                idx = self.rng.choices(range(len(self.counts)), weights)[0]
                parent = self.rng.choice(pool[: ceil((idx + 1) * self.size * step)])
            improved = parent
            trips = self.split(parent.order, parent.widths)
            for _ in range(ceil(len(trips) * self.params["sigma"])):
                improved = max(improved, self.local(improved), key=rank)
            if idx is not None and improved.key[0] > pool[0].key[0]:
                self.counts[idx] += 1
            children = [improved]
            for _ in range(self.size):
                a, b = [
                    max(self.rng.choices(pool, k=self.params["tournament"]), key=rank)
                    for _ in range(2)
                ]
                order, fixed = ox(self.rng, a.order, b.order)
                widths = {g: (a if g in fixed else b).widths[g] for g in order}
                if self.rng.random() < self.params["mutation"]:
                    if len(order) > 1:
                        i, j = self.rng.sample(range(len(order)), 2)
                        order[i], order[j] = order[j], order[i]
                    widths = self.mutate(widths, order)
                children.append(self.dispatch(self.split(order, widths), widths))
            pool = elite(pool + children, self.size)
            self.generations += 1
