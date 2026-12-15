"""Small deterministic checks for the Field-C28 ablations and RPD tables."""

import csv
from dataclasses import asdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ..ablation import ARMS, report
from ..calibrate import HERE, MAPS, load_design
from ..field_search import FieldSolver
from ..run import checked_result, instance_info
from ..schedule import read_map


class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.params = asdict(load_design(HERE / "final_C28.csv")["C28"])

    def test_uniform_distribution_still_trains(self):
        points = read_map(MAPS / "map_30_1.txt", Random(1))
        solver = FieldSolver(points, 1, variant="A4", **self.params)
        original = solver.q.clone()
        sol, gens = solver.run(1)
        checked_result(points, sol)
        self.assertEqual(gens, 1)
        self.assertTrue(torch.equal(original, solver.q))
        self.assertEqual(solver.rank_weight, 50)
        self.assertEqual(solver.training_updates, 6)

    def test_zero_rank_and_no_network_same_trajectory(self):
        for size in (30, 60):
            points = read_map(MAPS / f"map_{size}_1.txt", Random(1))
            a5 = FieldSolver(points, 1, variant="A5", **self.params)
            a6 = FieldSolver(points, 1, variant="A6", **self.params)
            self.assertIsNone(a6.model)
            self.assertFalse(hasattr(a6, "opt"))
            self.assertEqual(a5.rank_weight, 0)
            initial = a5.q.clone()
            with patch.object(a5.model, "forward", wraps=a5.model.forward) as forward:
                sol5, _ = a5.run(2)
                self.assertGreater(forward.call_count, 0)
            sol6, _ = a6.run(2)
            checked_result(points, sol5)
            checked_result(points, sol6)
            self.assertEqual(a5.training_updates, 12)
            self.assertEqual(a6.training_updates, 0)
            self.assertFalse(torch.equal(a5.q, initial))
            self.assertTrue(torch.equal(a5.q, a6.q))
            self.assertEqual(a5.rng.getstate(), a6.rng.getstate())
            self.assertEqual(sol5.seq, sol6.seq)
            self.assertEqual(sol5.fleet, sol6.fleet)

    def test_fixed_reference_and_complete_pairs(self):
        path = MAPS / "map_30_1.txt"
        info = instance_info(path, read_map(path, Random(1)))
        rows = [
            dict(
                **info,
                variant=a,
                map=path.name,
                seed=s,
                repeat=s,
                instance_seed=1,
                instance_hash="same",
                budget_seconds=60,
                population=12,
                iterations=None,
                elapsed_seconds=60,
                generations=1,
                area=area,
            )
            for a, areas in zip(
                ("A0", *ARMS), [(90, 100), (80, 90), (90, 110), (100, 100)]
            )
            for s, area in enumerate(areas, 1)
        ]
        with TemporaryDirectory() as tmp:
            output = Path(tmp)

            def run(data):
                report(output, data, [1, 2], [path.name])

            run(rows)
            with (output / "by_map.csv").open(encoding="utf-8-sig") as f:
                table = {r["variant"]: r for r in csv.DictReader(f)}
            self.assertEqual(float(table["A5"]["rpd_2_pct"]), -10)
            self.assertEqual(float(table["A4"]["arpd_pct"]), 15)
            self.assertEqual(float(table["A0"]["reference_area"]), 100)
            with self.assertRaises(ValueError):
                run(rows[:-1])
            with self.assertRaises(ValueError):
                run(rows + rows[:1])
            with self.assertRaises(ValueError):
                run(rows[:-1] + [dict(rows[-1], budget_seconds=120)])
