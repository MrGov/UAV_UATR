import unittest
from dataclasses import asdict
from random import Random

import torch

from ..calibrate import HERE, MAPS, load_design
from ..field_search import FieldSolver
from ..model import Schedule
from ..run import checked_result
from ..schedule import Point, read_map


class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def solver(self, points):
        params = load_design(HERE / "final_C28.csv")["C28"]
        return FieldSolver(points, 1, variant="field", **asdict(params))

    def test_failed_field_leaves_no_partial_work(self):
        pts = [
            Point(0, 500, 300, 1200, 1, (0,), related=(1,)),
            Point(1, 500, 300, 100000, 1, (1,), related=(0,)),
            Point(2, 500, 300, 300, 1, (0,)),
        ]
        solver = self.solver(pts)
        sol = solver.fill(Schedule(), [0, 2])
        self.assertEqual([p.id for p in sol.seq], [2])
        checked_result(pts, sol)

    def test_capacity_adds_only_required_members(self):
        pts = [Point(0, 500, 300, 45000, 5, (0,))]
        sol = Schedule()
        self.assertTrue(self.solver(pts).dispatch(sol, 0, 1, 30, False))
        self.assertEqual(len(sol.seq[0].assigned), 2)
        checked_result(pts, sol)

    def test_field_cost_sampling_and_suffix_replay(self):
        for n in (30, 60):
            pts = read_map(MAPS / f"map_{n}_1.txt", Random(1))
            solver = self.solver(pts)
            first = solver.initialize(0)
            frozen = [(p.id, p.assigned, p.end) for p in first.seq]
            solver.update([first])
            self.assertGreater(solver.training_updates, 0)
            sample = solver.sample()
            self.assertGreater(sample.score, 0)
            checked_result(pts, sample)
            for _ in range(4):
                improved = solver.improve(first)
                self.assertGreaterEqual(improved.score, first.score)
                checked_result(pts, improved)
            self.assertEqual(frozen, [(p.id, p.assigned, p.end) for p in first.seq])
            checked_result(pts, first)
