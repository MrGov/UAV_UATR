"""Regression checks for the enhanced batch training and paired study."""

from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from .. import uatr_report, uatr_study
from ..calibrate import DEFAULT_MAPS, write_csv
from ..enhanced import EnhancedSolver
from ..learn import actor_weights, forward_batch, state, train_batch
from ..model import Schedule
from ..schedule import read_map
from ..solver import Parameters


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.points = read_map(DEFAULT_MAPS[4], Random(1))

    def make(self, **kwargs):
        return EnhancedSolver(
            self.points,
            1,
            variant="enhanced",
            **asdict(Parameters(population=4)),
            **kwargs,
        )

    def test_padded_forward(self):
        s = self.make()
        xs = [state(self.points, p, Schedule()) for p in self.points[:20]]
        self.assertGreater(len(set(len(field) for _, field in xs)), 1)
        with torch.no_grad():
            logits, values = forward_batch(s.model, xs)
            for i, x in enumerate(xs):
                single, value = s.model(x)
                torch.testing.assert_close(logits[i], single, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(values[i], value, atol=1e-5, rtol=1e-5)

    def test_detached_actor_weights(self):
        td = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
        for arm, expected in (
            ("signed", [-2.0, 0.0, 3.0]),
            ("positive", [0.0, 0.0, 3.0]),
            ("imitation", [1.0, 1.0, 1.0]),
        ):
            w = actor_weights(td, arm)
            self.assertFalse(w.requires_grad)
            self.assertEqual(w.tolist(), expected)
        with self.assertRaises(ValueError):
            actor_weights(td, "other")

    def test_top_fraction_leaves_eda_and_population_unchanged(self):
        original = self.make()
        pop = [original.initialize(i) for i in range(4)]
        scores = [x.score for x in pop]
        for fraction, n in ((1, 4), (0.5, 2), (0.25, 1)):
            s = self.make(train_fraction=fraction)
            with patch("python.paper.enhanced.train_batch", return_value=n) as train:
                s.update(pop)
            selected = train.call_args.args[3]
            self.assertEqual(len(selected), n)
            self.assertEqual([x.score for x in pop], scores)
            if fraction == 1:
                self.assertEqual(selected, pop)
                ref = s.q
            else:
                self.assertEqual(
                    [x.score for x in selected], sorted(scores, reverse=True)[:n]
                )
                torch.testing.assert_close(s.q, ref)

    def test_deadline_and_optimization_steps(self):
        s = self.make()
        episode = s.initialize(1)
        self.assertGreater(len(episode.seq), 1)
        with patch.object(s.opt, "step", wraps=s.opt.step) as step:
            s.train_population([episode, Schedule(), episode, Schedule()])
            self.assertEqual(step.call_count, 2)
            self.assertEqual(s.training_updates, 2)
            updates = train_batch(
                s.model, s.opt, self.points, [episode], 0.8, deadline=0
            )
            self.assertEqual(updates, 0)
            self.assertEqual(step.call_count, 2)
            self.assertFalse(s.model.training)

    def test_default_is_signed_top50(self):
        s = self.make()
        self.assertEqual(
            (s.training, s.actor, s.train_fraction), ("batch", "signed", 0.5)
        )
        pop = [s.initialize(i) for i in range(4)]
        s.update(pop)
        self.assertEqual(s.training_updates, 2)

    def test_physical_limits(self):
        from .. import schedule as m

        self.assertEqual((m.ENDURANCE, m.VOLUME), (1200, 1800))
        self.assertIsInstance(m.VOLUME, int)
        self.assertAlmostEqual(
            m.VOLUME * m.WORK_RATE * m.APPLICATION_L_PER_HA / 10000, m.TANK_CAPACITY_L
        )

    def test_old_point_control(self):
        s = self.make(training="point")
        pop = [s.initialize(1)]
        with patch("python.paper.solver.train_elites") as point:
            s.update(pop)
            point.assert_called_once()
        with self.assertRaises(ValueError):
            self.make(training="point", actor="positive")

    def test_design_and_budget(self):
        spec = uatr_study.plan(SimpleNamespace(workers=5, short=False, repeats=5))
        self.assertEqual(len(spec["jobs"]), 200)
        self.assertEqual(sum(j["budget_seconds"] for j in spec["jobs"]), 18000)
        for i in range(0, len(spec["jobs"]), 5):
            block = spec["jobs"][i : i + 5]
            self.assertEqual({x["arm"] for x in block}, set(uatr_study.ARMS))
            self.assertEqual(len({(x["instance_hash"], x["seed"]) for x in block}), 1)
            self.assertTrue(
                all(x["budget_seconds"] == 2 * x["task_size"] for x in block)
            )

    def test_report_checks_trajectories_and_incomplete_groups(self):
        args = SimpleNamespace(workers=1, short=True, repeats=1)
        with (
            TemporaryDirectory() as root,
            patch.object(uatr_study, "DEFAULT_MAPS", DEFAULT_MAPS[:1]),
            patch.object(uatr_report, "DEFAULT_MAPS", DEFAULT_MAPS[:1]),
        ):
            folder = Path(root)
            trials = folder / "trials"
            trials.mkdir()
            spec = uatr_study.plan(args)
            (folder / "plan.json").write_text(json.dumps(spec))
            rows = []
            for job in spec["jobs"]:
                row = dict(
                    **job,
                    area=0,
                    generations=0,
                    elapsed_seconds=10.0,
                    training_seconds=0.0,
                    updates=0,
                    worker_pid=1,
                )
                rows.append(row)
                (trials / f"{job['trial']:04}.json").write_text(
                    json.dumps(dict(**row, sequence=[], teams=[]))
                )
            write_csv(folder / "runs.csv", rows[:-1])
            with self.assertRaises(ValueError):
                uatr_report.verify(folder)
            write_csv(folder / "runs.csv", rows)
            runs, _, _ = uatr_report.verify(folder)
            self.assertEqual(len(runs), 5)
            rows[-1]["area"] = 1
            write_csv(folder / "runs.csv", rows)
            (trials / "0005.json").write_text(
                json.dumps(dict(**rows[-1], sequence=[], teams=[]))
            )
            with self.assertRaisesRegex(ValueError, "Invalid replay"):
                uatr_report.verify(folder)
