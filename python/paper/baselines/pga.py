"""Serial island PGA, migration, then shaking and variable-neighborhood descent."""

from time import perf_counter

from .common import Search, elite


class PGA(Search):
    name = "pga-vns"

    def routes(self, c):
        # One representative route per field, even if several UAVs contribute.
        paths = {}
        for p in c.solution.seq:
            if p.id == self.owner[p.id]:
                _, k = min(
                    (c.solution.fleet[k].path[i].start, k)
                    for k, i in zip(p.assigned, p.path_indices)
                )
                paths.setdefault(k, []).append(p.id)
        return list(paths.values()) or [list(c.order)]

    def recombine(self, a, b):
        route = self.rng.choice(self.routes(b))
        if len(route) > 1 and self.rng.random() < 0.5:
            i, j = sorted(self.rng.sample(range(len(route) + 1), 2))
            route = route[i:j]
        keep = [g for g in a.order if g not in route]
        i = self.rng.randrange(len(keep) + 1)
        order = keep[:i] + route + keep[i:]
        widths = {**a.widths, **{g: b.widths[g] for g in route}}
        return order, widths

    def cross(self, a, b):
        if self.rng.random() < self.params["crossover"]:
            order, widths = self.recombine(a, b)
        else:
            order, widths = list(a.order), a.widths
        if self.rng.random() < self.params["mutation"]:
            paths = self.routes(a)
            if len(paths) > 1 and self.rng.random() < 0.5:
                x, y = [order.index(self.rng.choice(p)) for p in self.rng.sample(paths, 2)]
                order[x], order[y] = order[y], order[x]
            else:
                path = self.rng.choice(paths)
                slots = sorted(order.index(g) for g in path)
                for slot, g in zip(slots, self.rng.sample(path, len(path))):
                    order[slot] = g
            widths = self.mutate(widths, order)
        return self.evaluate(order, widths)

    def neighbor(self, c, op):
        order = list(c.order)
        routes = self.routes(c)
        widths = c.widths
        if op == 0 and len(routes) > 1:
            a, b = self.rng.sample(routes, 2)
            rest = [g for g in order if g not in a + b]
            order = b + a + rest
        elif op == 1:
            block = self.rng.choice(routes)
            order = [g for g in order if g not in block]
            i = self.rng.randrange(len(order) + 1)
            order[i:i] = block
        elif op == 2 and len(order) > 1:
            i, j = self.rng.sample(range(len(order)), 2)
            order[i], order[j] = order[j], order[i]
        elif op == 3 and len(c.accepted) < len(order):
            g = self.rng.choice([g for g in order if g not in c.accepted])
            order.remove(g)
            order.insert(self.rng.randrange(len(order) + 1), g)
        elif op == 5 and c.accepted:
            effort = dict.fromkeys(c.accepted, 0)
            for u in c.solution.fleet:
                for v in u.path:
                    effort[self.owner[v.id]] += v.end - v.start
            g = max(c.accepted, key=lambda g: effort[g] / max(1, self.work[g]))
            # Defer the removed field until all alternatives have been tried.
            order.remove(g)
            order.append(g)
        else:
            g = order.pop(self.rng.randrange(len(order)))
            order.insert(self.rng.randrange(len(order) + 1), g)
            widths = self.mutate(widths, [g])
        return self.evaluate(order, widths)

    def cycle(self, rounds):
        count = self.params["islands"]
        fraction = self.params["ga_rounds"] / (self.params["ga_rounds"] + self.params["vns_rounds"])
        ga = max(1, round(fraction * rounds))
        start = perf_counter()
        cutoff = start + fraction * (self.deadline - start)
        islands = [[] for _ in range(count)]
        for i in range(self.size):
            order = self.rng.sample(self.fields, len(self.fields))
            islands[i % count].append(self.evaluate(order, self.widths()))
        for _ in range(ga):
            if perf_counter() >= cutoff:
                break
            for j, pool in enumerate(islands):
                pool.sort(key=lambda c: c.key, reverse=True)
                children = []
                for _ in pool:
                    parents = self.rng.choices(pool, weights=range(len(pool), 0, -1), k=2)
                    children.append(self.cross(*parents))
                islands[j] = elite(pool + children, len(pool))
            migrants = [pool[0] for pool in islands]
            for j, pool in enumerate(islands):
                if count > 1:
                    pool[-1] = migrants[j - 1]
            self.generations += 1

        # One short smoke iteration covers both stages. Table V uses 50 + 150.
        size = self.params["neighborhoods"]
        for _ in range(max(1, rounds - ga)):
            for shake in self.rng.sample(range(size), size):
                current = self.neighbor(self.best, shake)
                op = 0
                while op < size:
                    trial = self.neighbor(current, op)
                    if trial.key > current.key:
                        current, op = trial, 0
                    else:
                        op += 1
            if rounds > 1:
                self.generations += 1

    def search(self, iterations):
        length = self.params["ga_rounds"] + self.params["vns_rounds"]
        while self.generations < iterations:
            self.cycle(min(length, iterations - self.generations))
