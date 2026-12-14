"""Single-depot AACO-NC with local node clusters and entropy control."""

from collections import Counter, defaultdict
from math import atan2, exp, log2, tau

from ..model import Schedule
from .common import Search, rank


def edges(c):
    return list(zip((-1, *c.accepted), c.accepted))


def evaporation(colony, minimum=0.001, maximum=0.1):
    counts = Counter(tuple(sorted(edge)) for c in colony for edge in edges(c))
    total = sum(counts.values())
    if not total or len(colony) < 2:
        return minimum
    entropy = -sum(n / total * log2(n / total) for n in counts.values())
    low = log2(total / len(colony))
    level = (entropy - low) / log2(len(colony))
    return minimum + (maximum - minimum) * min(1, max(0, level))


class AACO(Search):
    name = "aaco-nc"

    def clusters(self, i):
        x, y = self.xy[i]
        todo = sorted((j for j in self.fields if j != i), key=lambda j: self.distance(i, j))
        clusters = []
        while todo:
            sectors = {}
            for j in todo:
                a, b = self.xy[j]
                sector = int(self.params["sectors"] * (atan2(b - y, a - x) % tau) / tau)
                sectors.setdefault(sector, j)
            group = list(sectors.values())
            group.extend(
                [j for j in todo if j not in group][: self.params["cluster_size"] - len(group)]
            )
            clusters.append(group)
            todo = [j for j in todo if j not in group]
        return clusters

    def ant(self):
        remaining = set(self.fields)
        sol, order, accepted = Schedule(), [], []
        widths = self.widths()
        i = -1
        while remaining:
            self.check()
            choices, weights = [], []
            for index, cluster in enumerate(self.neighborhood[i]):
                if index >= self.params["primary"] and choices:
                    break
                group = [j for j in cluster if j in remaining]
                if group:
                    choices.append(group)
                    pheromone = sum(self.trail[i, j] for j in group) / len(group)
                    heuristic = sum(self.eta[i, j] for j in group) / len(group)
                    weights.append(
                        pheromone ** self.params["alpha"] * heuristic ** self.params["beta"]
                    )
            group = self.rng.choices(choices, weights)[0]
            j = self.rng.choices(
                group,
                [
                    self.trail[i, j] ** self.params["alpha"] * self.eta[i, j] ** self.params["beta"]
                    for j in group
                ],
            )[0]
            remaining.remove(j)
            order.append(j)
            if self.place(sol, j, widths[j]):
                accepted.append(j)
                i = j
        return self.record(order, widths, sol, accepted)

    def improve(self, c):
        for move in range(4):
            order = list(c.order)
            if len(order) > 1:
                i, j = sorted(self.rng.sample(range(len(order)), 2))
                if move % 2:
                    order.insert(i, order.pop(j))
                else:
                    order[i : j + 1] = reversed(order[i : j + 1])
            trial = self.evaluate(order, self.mutate(c.widths, order))
            c = max(c, trial, key=rank)
        return c

    def search(self, iterations):
        self.trail = defaultdict(lambda: self.params["initial_trail"])
        self.neighborhood = {i: self.clusters(i) for i in self.xy}
        self.eta = {
            (i, j): 1 / max(1, self.distance(i, j)) for i in self.xy for j in self.fields if i != j
        }
        temp = self.params["temperature"]
        while self.generations < iterations:
            colony = [self.ant() for _ in range(self.size)]
            i = max(range(len(colony)), key=lambda j: colony[j].key)
            if (self.generations + 1) % self.params["frequency"] == 0:
                colony[i] = self.improve(colony[i])
            current = colony[i]
            score = self.best.key[0]
            loss = (score - current.key[0]) / max(1, score)
            source = current if self.rng.random() < exp(-loss / temp) else self.best
            for edge in edges(source):
                self.trail[edge] += self.params["deposit"] * source.key[0] / max(1, score)
            rho = evaporation(colony, self.params["rho_min"], self.params["rho_max"])
            for edge in self.trail:
                self.trail[edge] = max(1e-6, self.trail[edge] * (1 - rho))
            temp *= self.params["cooling"]
            self.generations += 1
