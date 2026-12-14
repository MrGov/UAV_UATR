import unittest
from random import Random
from unittest.mock import patch

from ..audit import audit
from ..baselines import BASELINES
from ..baselines.aaco import AACO, evaporation
from ..baselines.aedga import probabilities, split_two
from ..baselines.common import Search, ox
from ..baselines.lemo import partition, move
from ..baselines.seaa import SEAA, cycles
from ..calibrate import MAPS
from ..compare import summarize
from ..enhanced import EnhancedSolver
from ..exact import tiny_optimum
from ..model import Schedule
from ..run import Parameters, checked_result, result_row
from ..schedule import Point, read_map


class Baselines(unittest.TestCase):
    def test_random_dispatch_never_increases_the_crew(self):
        pts = [Point(0, 500, 300, 50000, 3, (0,))]
        solver = Search(pts, 11, 4)
        self.assertEqual({solver.widths()[0] for _ in range(60)}, {1, 2, 3})
        one = list(solver.random_teams(0, 0, {2, 3, 4}, 1))
        self.assertEqual(len(one), 2)
        self.assertNotEqual(one[0], one[1])
        self.assertTrue(all(len(t) == 1 and t[0] in (2, 3, 4) for t in one))
        self.assertFalse(solver.place(Schedule(), 0, 1))
        self.assertTrue(Search(pts, 11, 4, policy="arrival").place(Schedule(), 0, 1))
        # AEDGA's separate tail repair must keep the original width too.
        pts.insert(0, Point(0, 500, 300, 300, 1, (1,)))
        pts[1].id = 1
        candidate = BASELINES["aedga"](pts, 11, 4).dispatch([[0, 1]], {0: 1, 1: 1})
        self.assertEqual(candidate.accepted, (0,))

    def test_random_crew_stable_on_unchanged_prefix(self):
        points = [Point(i, 500, 300, 120, 2, (0,)) for i in range(4)]
        solver = Search(points, 4, 4)
        widths = dict.fromkeys(range(4), 2)
        first = solver.evaluate([0, 1, 2, 3], widths)
        second = solver.evaluate([0, 1, 3, 2], widths)
        self.assertEqual(first.solution.seq[:2], second.solution.seq[:2])
        crews = {
            tuple(next(Search(points, seed, 4).random_teams(0, 0, set(range(7)), 2)))
            for seed in range(12)
        }
        self.assertGreater(len(crews), 1)

    def test_enhanced_repair_and_interleaved_rollback(self):
        pts = [
            Point(0, 500, 300, 300, 1, (1,), count=1),
            Point(1, 500, 300, 3000, 1, (0,), related=(3,), count=1),
            Point(2, 500, 300, 29500, 3, (0,), distance=500, count=1),
            Point(3, 500, 300, 50000, 1, (0,), related=(1,), count=1),
        ]
        solver = EnhancedSolver(pts, 3, 2, "enhanced")
        with patch.object(solver, "place", wraps=solver.place) as place:
            solution = solver.construct(pts, "rule")
        self.assertEqual([call.args[0].id for call in place.call_args_list], [0, 1, 2, 3, 2])
        self.assertEqual([p.id for p in solution.seq], [0, 2])
        self.assertEqual(len(solution.seq[-1].assigned), 3)
        checked_result(pts, solution)

    def test_enhanced_uses_point_bound_and_masks_unreachable_uavs(self):
        pts = [Point(0, 500, 300, 50000, 4, (1,), distance=100, count=1)]
        solver = EnhancedSolver(pts, 3, 2, "enhanced")
        sol = Schedule()
        sol.fleet[7].endurance = 5
        self.assertEqual(next(solver.crews(pts[0], sol, "rule")), [8, 9])

    def test_tiny_and_rollback(self):
        pts = [
            Point(0, 500, 300, 7200, 1, (0,), distance=100, related=(1,)),
            Point(1, 500, 300, 60000, 1, (0,), related=(0,)),
            Point(2, 500, 300, 3000, 1, (1,)),
        ]
        search = Search(pts, 1, 4)
        sol = Schedule()
        self.assertFalse(search.place(sol, 0, 1))
        self.assertEqual(sol.seq, [])
        self.assertEqual(sol.fleet, Schedule().fleet)
        optimum = tiny_optimum(pts).score
        for method in BASELINES.values():
            with self.subTest(method=method):
                best, n = method(pts, 1, 4).run(2)
                self.assertEqual(n, 2)
                self.assertEqual(checked_result(pts, best).score, optimum)
                self.assertEqual(method(pts, 1, 4).run(2, deadline=0)[0].score, 0)

    def test_infeasible_singleton(self):
        pts = [Point(0, 500, 300, 60000, 1, (0,))]
        for method in BASELINES.values():
            self.assertEqual(method(pts, 1, 2).run(1)[0].score, 0)

    def test_repeatable_and_auditable(self):
        path = MAPS / "map_30_1.txt"
        pts = read_map(path, Random(1))
        for method in (*BASELINES, "enhanced"):
            with self.subTest(method=method):
                args = (path, pts, 1, 4, method, Parameters(population=4), 2, None)
                a, b = result_row(*args), result_row(*args)
                self.assertGreater(a["area"], 0)
                self.assertEqual(a["paths"], b["paths"])
                self.assertEqual(a["sequence"], b["sequence"])
                audit(a, MAPS)

    def test_anchor_collapses_charges_and_reorders_only_after_boundary(self):
        pts = [
            Point(i, x, 300, area, 7, (0,), distance=100)
            for i, (x, area) in enumerate([(500, 50400), (900, 2100), (510, 2100)])
        ]
        solver = SEAA(pts, 1, 4)
        c = solver.evaluate([0, 1, 2], dict.fromkeys(range(3), 7))
        self.assertEqual(c.solution.fleet[0].path[0].charges, 2)
        self.assertEqual(cycles(c.solution, solver.owner)[0], [([0], True), ([1, 2], False)])
        updated = solver.anchor(c, 0)
        self.assertEqual(updated.order, (0, 2, 1))
        self.assertEqual(updated.solution.seq[0], c.solution.seq[0])
        checked_result(pts, updated.solution)

    def test_operators_preserve_fields(self):
        rng = Random(2)
        for n in range(1, 15):
            fields = list(range(n))
            groups = partition(fields, dict.fromkeys(fields, (500, 500)))
            self.assertEqual(len(groups), min(4, n))
            self.assertTrue(all(groups))
            self.assertCountEqual(sum(groups, []), fields)
            for op in range(7):
                b = move(rng, fields, op)
                self.assertCountEqual(b, fields)
                self.assertCountEqual(ox(rng, fields, b)[0], fields)

    def test_cluster_feedback(self):
        pts = [Point(i, 500 + i, 300, 300, 1, (0,)) for i in range(9)]
        solver = AACO(pts, 1, 4)
        for i in solver.xy:
            self.assertCountEqual(sum(solver.clusters(i), []), [j for j in solver.fields if j != i])
        a = solver.evaluate(solver.fields, solver.widths())
        b = solver.evaluate(solver.fields[::2] + solver.fields[1::2], solver.widths())
        self.assertGreater(evaporation([a, b]), evaporation([a, a]))
        self.assertEqual(probabilities([0, 0], 4), [0.5, 0.5])
        p = probabilities([3, 1, 0], 4)
        self.assertAlmostEqual(sum(p), 1)
        self.assertTrue(p[0] > p[1] > p[2] > 0)
        self.assertGreater(split_two(solver.fields, solver.xy)[0], 0)

    def test_paired_map_statistics(self):
        rows = [
            dict(map=name, instance_hash=name, variant=variant, area=area, generations=1)
            for name in ("a", "b")
            for variant in ("full", *BASELINES)
            for area in ((4, 8) if variant == "full" else (5, 7 if name == "a" else 5))
        ]
        paired, scores = summarize(rows)
        self.assertEqual(len(paired), 10)
        for row in scores:
            self.assertEqual((row["eda_wins"], row["ties"], row["eda_losses"]), (1, 1, 0))
            self.assertEqual(row["mean_difference"], 0.5)
