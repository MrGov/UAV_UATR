import unittest
from dataclasses import replace
from ..exact import tiny_optimum
from ..mip import demo, solve, build, GRB
from ..schedule import Point


class ModelTests(unittest.TestCase):
    def compare(self, points, expected):
        result = solve(points, 20)
        self.assertEqual(result["status"], GRB.OPTIMAL)
        self.assertAlmostEqual(result["best_bound"], expected)
        self.assertEqual(result["area"], tiny_optimum(points).score)
        return result

    def test_cooperation_and_heterogeneity(self):
        points = demo()
        result = self.compare(points, 43200)
        teams = {j: ks for j, ks, _ in result["visits"]}
        self.assertEqual(len(teams[0]), 2)
        self.assertTrue(all(k < 7 for k in teams[0]))
        self.assertTrue(all(k >= 7 for k in teams[1]))

    def test_linked_selection(self):
        a, b = demo()
        points = [a, replace(b, area=60000), replace(a, id=2, area=1500, limit=1, related=())]
        self.compare(points, 1500)
        self.compare([replace(p, related=()) for p in points], 37500)

    def test_route_carries_resources(self):
        points = [
            Point(0, 500, 300, 7200, 1, (0,), distance=100),
            Point(1, 600, 300, 300, 1, (0,), distance=10),
        ]
        m, x, rank, end = build(points)
        try:
            for (i, k), var in x.items():
                m.addConstr(var == int(k == 0))
            m.addConstr(rank[1] >= rank[0] + 1)
            m.Params.OutputFlag = 0
            m.optimize()
            self.assertEqual(m.Status, GRB.OPTIMAL)
            self.assertAlmostEqual(end[0].X, 2440)
            self.assertAlmostEqual(end[1].X, 2550)
        finally:
            m.dispose()
