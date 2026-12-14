import csv
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import combinations
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from ..schedule import SUPPLY_STATIONS, Point, read_map
from .. import calibrate
from ..exact import tiny_optimum
from ..learn import state, train_elites
from ..model import Schedule, replay
from ..run import checked_result
from ..solver import Solver


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_deadline_uses_full_instance_size(self):
        for n in (30, 60, 30):
            points = [Point(i, 500, 300, 45000, 1, (0,), total=45000) for i in range(n)]
            sol = Schedule()
            self.assertEqual(sol.assign(points[0], [0], points), n == 60)
            if n == 60:
                self.assertAlmostEqual(sol.seq[0].end, 15000)
                self.assertFalse(sol.assign(points[1], [0], points))
                checked_result(points, sol)

    def test_supply_and_staggered_arrivals(self):
        points = [
            Point(0, 500, 300, 7200, 2, (0,), distance=100),
            Point(1, 600, 300, 300, 2, (0,), distance=10),
        ]
        sol = Schedule()
        self.assertTrue(sol.assign(points[0], [0], points))
        v = sol.fleet[0].path[0]
        self.assertEqual(v.charges, 2)
        self.assertAlmostEqual(v.end, 2440, places=7)
        self.assertAlmostEqual(v.endurance, 1160, places=7)
        self.assertTrue(sol.assign(points[1], [0, 1], points))
        self.assertEqual(sol.seq[-1].assigned, (1,))
        checked_result(points, sol)
        v.volume += 1
        with self.assertRaises(ValueError):
            checked_result(points, sol)

    def test_exact_and_atomicity(self):
        points = [
            Point(0, 500, 300, 300, 1, (0,), related=(1,)),
            Point(1, 500, 300, 60000, 1, (0,), related=(0,)),
            Point(2, 500, 300, 3000, 1, (1,)),
        ]
        self.assertIsNone(replay([replace(points[0], assigned=(0,))], points))
        self.assertEqual(tiny_optimum(points).score, 3000)
        s = Solver(points, 1, 2, "rule")
        best, _ = s.run(1)
        self.assertEqual(checked_result(points, best).score, 3000)
        sol = Schedule()
        self.assertFalse(sol.assign(points[0], [14], points))
        self.assertFalse(sol.assign(points[0], [0, 1], points))

    def test_encoder_and_trajectory(self):
        points = [
            Point(0, 500, 300, 1200, 1, (0,), related=(1,)),
            Point(1, 505, 300, 600, 1, (0,), related=(0,)),
        ]
        s = Solver(points, 3, 2, "full")
        sol = Schedule()
        inputs = state(points, points[0], sol)
        perturbed = inputs[1].clone()
        perturbed[1, -1] += 1
        self.assertFalse(torch.allclose(s.model(inputs)[0], s.model((inputs[0], perturbed))[0]))
        old = next(s.model.encoders.parameters()).detach().clone()
        for p in points:
            sol.assign(p, [0], points)
        train_elites(s.model, s.opt, points, [sol])
        self.assertFalse(torch.equal(old, next(s.model.encoders.parameters())))

    def test_local_moves_preserve_assignments_and_replace_selected_field(self):
        points = [
            Point(0, 900, 300, 30, 1, (0,), total=30),
            Point(1, 501, 300, 30, 1, (0,), total=30),
        ]
        s = Solver(points, 1, 2, "rule")
        base = Schedule()
        for p in points:
            base.assign(p, [0], points)
        improved = s.improve(base)
        self.assertEqual([p.id for p in improved.seq], [1, 0])
        checked_result(points, improved)
        # Field 1 is the only occupied field. Group 0 exceeds the deadline.
        points = [
            Point(0, 500, 300, 10000000, 1, (0,), total=10000000),
            Point(1, 500, 300, 30, 1, (0,), total=30),
            Point(2, 500, 300, 120, 1, (0,), total=120),
        ]
        s = Solver(points, 1, 2, "rule")
        base = Schedule()
        base.assign(points[1], [0], points)
        with patch.object(s.rng, "choice", side_effect=lambda xs: max(xs)):
            improved = s.improve(base)
        self.assertIn(2, [p.id for p in improved.seq])
        self.assertEqual([p.id for p in base.seq], [1])
        checked_result(points, improved)

    def test_fixed_supply_stations(self):
        path = Path(__file__).resolve().parents[3] / "code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt"
        points = read_map(path, Random(1))
        other_seed = read_map(path, Random(2))
        archived = read_map(path, Random(1), stations=None)
        self.assertEqual(points[0].distance, 233.0)  # (708, 605) to (500, 500)
        for p, q, old in zip(points, other_seed, archived):
            self.assertEqual(p.related, old.related)
            self.assertEqual(p.distance, q.distance)
            nearest = min((p.x - x)**2 + (p.y - y)**2 for x, y in SUPPLY_STATIONS)
            self.assertAlmostEqual(p.distance, nearest**0.5, places=4)

    def test_real_map_variants(self):
        path = Path(__file__).resolve().parents[3] / "code/ar_uav-uatr_ma_v1.0/map_ini/map_30_1.txt"
        points = read_map(path, Random(1))
        for mode in ("full", "rule", "uniform"):
            best, gens = Solver(points, 1, 2, mode).run(1)
            self.assertEqual(gens, 1)
            self.assertGreater(checked_result(points, best).score, 0)

    def test_l27_design(self):
        configs = calibrate.load_design(calibrate.HERE / "calibration_L27.csv")
        self.assertEqual(len(configs), 27)
        for a, b in combinations(calibrate.FACTORS, 2):
            counts = Counter((getattr(p, a), getattr(p, b)) for p in configs.values())
            self.assertEqual(sorted(counts.values()), [3] * 9, (a, b))

    def test_calibration_resume_and_final_reference(self):
        with TemporaryDirectory() as output, redirect_stdout(StringIO()):
            argv = ["calibrate", "--configs", "C10", "C11", "--seeds", "1",
                    "--maps", str(calibrate.DEFAULT_MAPS[0]), "--iterations", "1",
                    "--output", output]
            first, second = Schedule(), Schedule()
            first.seq = [Point(0, 0, 0, 80, 1, (0,))]
            second.seq = [replace(first.seq[0], area=100)]
            with patch("sys.argv", argv), patch.object(
                calibrate, "run_once", side_effect=[(first, 1, 0.1), KeyboardInterrupt]
            ):
                with self.assertRaises(KeyboardInterrupt):
                    calibrate.main()
            with patch("sys.argv", argv), patch.object(
                calibrate, "run_once", return_value=(second, 1, 0.2)
            ) as solve:
                calibrate.main()
                calibrate.main()
                solve.assert_called_once()
                self.assertEqual(solve.call_args.kwargs["variant"], "enhanced")
            with (Path(output) / "runs.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(r["rpd_pct"]) for r in rows], [20.0, 0.0])
            self.assertEqual(rows[0]["train_fraction"], "0.5")
            self.assertEqual(rows[0]["actor"], "signed")
            self.assertEqual(rows[0]["spray_s"], "1800")


if __name__ == "__main__":
    unittest.main()
