"""Publication defaults, interrupted runs and later pairing."""

import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .. import benchmark
from ..baselines.aaco import AACO
from ..baselines.settings import settings
from ..calibrate import MAPS
from ..schedule import TYPES, read_map
from ..learn import state
from ..model import Schedule


class BenchmarkTests(unittest.TestCase):
    def test_publication_parameters(self):
        points = read_map(MAPS / "map_60_1.txt", Random(1))
        lemo = settings("lemo-dist", points)
        self.assertEqual(
            (
                lemo["population"],
                lemo["per_cluster"],
                lemo["crossover"],
                lemo["tournament"],
                lemo["stagnation"],
            ),
            (400, 100, 0.8, 2, 50),
        )
        pga = settings("pga-vns", points)
        self.assertEqual(
            (
                pga["population"],
                pga["islands"],
                pga["ga_rounds"],
                pga["vns_rounds"],
                pga["mutation"],
            ),
            (400, 4, 50, 150, 0.25),
        )
        self.assertEqual(settings("seaa", points)["load_sigma"], 0.167)
        self.assertEqual(settings("seaa", points)["population"], 30)
        aedga = settings("aedga", points)
        self.assertEqual(
            (
                aedga["population"],
                aedga["top_fraction"],
                aedga["sigma"],
                aedga["smoothing"],
            ),
            (10, 0.6, 0.2, 0.1),
        )
        colony = AACO(points, 1, 192)
        self.assertEqual(len(colony.clusters(-1)[0]), min(24, len(colony.fields)))
        self.assertEqual(colony.params["frequency"], 10)
        self.assertEqual(colony.params["rho_min"], 0.001)
        self.assertEqual(colony.params["beta"], 1)

    def test_only_baselines_in_default_plan(self):
        with (
            patch("sys.argv", ["benchmark", "--dry-run"]),
            redirect_stdout(io.StringIO()) as out,
            patch.object(benchmark, "run_batch") as run,
        ):
            benchmark.main()
            args = run.call_args.args[0]
        instances, plan = benchmark.make_plan(args)
        self.assertEqual(set(instances), {p.name for p in MAPS.glob("*.txt")})
        self.assertEqual(args.seeds, [1, 2, 3, 4, 5])
        jobs = plan["jobs"]
        self.assertEqual(len(jobs), len(instances) * 5 * 5)
        self.assertEqual(
            {(j["map"], j["variant"], j["seed"]) for j in jobs},
            {
                (name, method, seed)
                for name in instances
                for method in benchmark.BASELINES
                for seed in args.seeds
            },
        )
        for job in jobs:
            self.assertIsNone(job["iterations"])
            self.assertEqual(job["budget_seconds"], 2 * len(instances[job["map"]][1]))
            self.assertEqual(job["repeat"], args.seeds.index(job["seed"]) + 1)
            self.assertEqual(job["task_size"], len(instances[job["map"]][1]))
            self.assertEqual(job["instance"], Path(job["map"]).stem)
        example = next(j for j in jobs if j["map"] == "map_30_1.txt")
        self.assertEqual((example["task_size"], example["instance_no"]), (30, 1))
        # Do not validate a new test plan against a user's archived batch.
        with TemporaryDirectory() as folder, redirect_stdout(out):
            args.output = Path(folder)
            benchmark.run_batch(args)
        hours = sum(2 * len(points) * 25 for _, points in instances.values()) / 3600
        self.assertIn(
            f"{len(jobs)} trials | {len(instances)} maps | 5 seeds | {hours:.3f} hours",
            out.getvalue(),
        )

    def test_repeat_columns_follow_seed_order(self):
        seeds = [13, 7, 8, 2, 4]
        path = MAPS / "map_60_20.txt"
        points = read_map(path, Random(1))
        info = benchmark.instance_info(path, points)
        self.assertEqual((info["task_size"], info["instance_no"]), (60, 20))
        with self.assertRaisesRegex(ValueError, "expected 30"):
            benchmark.instance_info(Path("map_30_20.txt"), points)
        rows = [
            dict(
                **info,
                map=path.name,
                instance_hash="abc",
                instance_seed=1,
                variant="seaa",
                repeat=i,
                seed=seeds[i - 1],
                area=i * 2,
                generations=1,
                elapsed_seconds=120,
                budget_seconds=120,
            )
            for i in (3, 1, 4, 5, 2)
        ]
        (partial,) = benchmark.by_map(rows[:2], seeds)
        self.assertFalse(partial["complete"])
        self.assertEqual((partial["area_2"], partial["area_3"]), ("", 6))
        self.assertEqual(partial["mean_area"], 4)
        (full,) = benchmark.by_map(rows, seeds)
        self.assertTrue(full["complete"])
        self.assertEqual([full[f"area_{i}"] for i in range(1, 6)], [2, 4, 6, 8, 10])
        self.assertEqual([full[f"seed_{i}"] for i in range(1, 6)], seeds)
        self.assertAlmostEqual(full["std_area"], 10**0.5)
        with self.assertRaisesRegex(ValueError, "Invalid repeat"):
            benchmark.by_map(rows + rows[:1], seeds)

    def test_discovery_and_type_codes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            text = "500 300 120 2 0\n501 301 120 2 1\n502 302 120 2 2\n"
            for file in ("trial10.txt", "trial2.TXT", "extra.txt", "other.csv"):
                (root / file).write_text(text, encoding="utf-8")
            self.assertEqual(
                [p.name for p in benchmark.discover_maps(root)],
                ["extra.txt", "trial2.TXT", "trial10.txt"],
            )
            points = read_map(root / "extra.txt", Random(1))
            self.assertEqual(TYPES, (0,) * 7 + (1,) * 8)
            self.assertEqual([p.types for p in points], [(0,), (1,), (0, 1)])
            self.assertFalse(Schedule().assign(points[0], [7], points))
            self.assertFalse(Schedule().assign(points[1], [6], points))
            for team in [[6], [7], [6, 7]]:
                self.assertTrue(Schedule().assign(points[2], team, points))
            points[0].related = (1, 2)
            _, features = state(points, points[0], Schedule())
            self.assertEqual((features[:, 1] * 3).round().tolist(), [1, 2, 3])
            (root / "bad.txt").write_text("500 300 120 2 -1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "column 5"):
                read_map(root / "bad.txt", Random(1))

    def test_workers_must_be_positive(self):
        for opts in (["--workers", "0"], ["--workers", "-1", "--eda", "enhanced"]):
            with (
                patch("sys.argv", ["benchmark", *opts, "--dry-run"]),
                redirect_stderr(io.StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                benchmark.main()
            self.assertIn("--workers", err.getvalue())

    def test_parallel_resume_with_gaps(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            path = root / "map_2_1.txt"
            path.write_text("500 300 1200 2 0\n510 350 600 2 1\n", encoding="utf-8")
            out = root / "parallel"

            def execute(dest, *extra):
                argv = [
                    "benchmark",
                    "--maps",
                    str(path),
                    "--seeds",
                    "17",
                    "9",
                    "--seconds",
                    "0.12",
                    "--output",
                    str(dest),
                    *extra,
                ]
                with patch("sys.argv", argv):
                    benchmark.main()

            execute(out, "--workers", "2")
            with (out / "runs.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["trial"]) for r in rows], list(range(1, 11)))
            self.assertTrue(all(r["workers"] == "2" and r["worker_pid"] for r in rows))
            self.assertEqual([int(r["seed"]) for r in rows], [17] * 5 + [9] * 5)
            saved = (out / "trials/0010.json").read_bytes()
            # Simulate an interrupted batch with out-of-order completed trials.
            (out / "trials/0002.json").unlink()
            (out / "trials/0007.json").unlink()
            with patch.object(
                benchmark, "run_pending", wraps=benchmark.run_pending
            ) as run:
                execute(out, "--workers", "2")
                self.assertEqual([i for i, _ in run.call_args.args[0]], [2, 7])
            self.assertEqual((out / "trials/0010.json").read_bytes(), saved)
            paths = (out / "paths.jsonl").read_text().splitlines()
            self.assertEqual(len(paths), 10)
            for i, line in enumerate(paths, 1):
                self.assertEqual(
                    line, (out / f"trials/{i:04}.json").read_text().strip()
                )
            with (out / "by_map.csv").open(encoding="utf-8-sig") as stream:
                groups = list(csv.DictReader(stream))
            self.assertEqual(len(groups), 5)
            self.assertTrue(
                all(r["complete"] == "True" and r["runs"] == "2" for r in groups)
            )
            execute(root / "eda", "--eda", "enhanced", "--workers", "2", "--reference", str(out))
            plan = json.loads((root / "eda/plan.json").read_text())
            self.assertEqual(plan["eda_config"], "C28")
            self.assertEqual(plan["jobs"][0]["parameters"], dict(
                population=12, eda_alpha=0.3, replacement_rate=0.5, exploration_prob=0.2,
                discount_gamma=0.8, adam_lr=0.003,
            ))
            self.assertTrue((root / "eda/paired.csv").exists())

    def test_resume_and_pairing(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            path = root / "test.txt"
            path.write_text("500 300 1200 2 0\n510 350 600 2 1\n", encoding="utf-8")

            def execute(name, *extra):
                argv = [
                    "benchmark",
                    "--maps",
                    str(path),
                    "--seconds",
                    "0.05",
                    "--seeds",
                    "1",
                    "--output",
                    str(root / name),
                    *extra,
                ]
                with patch("sys.argv", argv):
                    benchmark.main()

            original = benchmark.result_row

            def interrupt(*args):
                if (root / "external/trials/0001.json").exists():
                    raise KeyboardInterrupt
                return original(*args)

            with patch.object(benchmark, "result_row", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    execute("external")
            with patch.object(benchmark, "result_row", wraps=original) as solve:
                execute("external")
                self.assertEqual(solve.call_count, 4)
                execute("external")
                self.assertEqual(solve.call_count, 4)
            paths = (root / "external/paths.jsonl").read_text().splitlines()
            with (root / "external/runs.csv").open(encoding="utf-8-sig") as stream:
                runs = list(csv.DictReader(stream))
            with (root / "external/by_map.csv").open(encoding="utf-8-sig") as stream:
                wide = list(csv.DictReader(stream))
            self.assertEqual(len(runs), 5)
            self.assertEqual(len(wide), 5)
            for row, group in zip(runs, wide):
                self.assertEqual(row["repeat"], "1")
                self.assertEqual(row["instance"], "test")
                self.assertEqual(row["instance_no"], "")
                self.assertEqual(row["area"], group["area_1"])
                self.assertEqual(row["variant"], group["variant"])
            with (root / "external/instances.csv").open(encoding="utf-8-sig") as stream:
                info = next(csv.DictReader(stream))
                self.assertEqual(
                    [info["type_0_only"], info["type_1_only"], info["either_type"]],
                    ["1", "1", "0"],
                )
            self.assertEqual(len(paths), 5)
            for line in paths:
                row = json.loads(line)
                self.assertIn(row["variant"], benchmark.BASELINES)
                self.assertEqual(
                    row["population"], row["baseline_settings"]["population"]
                )
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                execute("external", "--baseline-policy", "arrival")
            self.assertIn("changed", err.getvalue())
            execute("eda", "--eda", "enhanced", "--reference", str(root / "external"))
            with (root / "eda/summary.csv").open(encoding="utf-8-sig") as stream:
                scores = list(csv.DictReader(stream))
            self.assertEqual(len(scores), 5)
            self.assertTrue(all(r["eda_variant"] == "enhanced" for r in scores))
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                execute(
                    "other",
                    "--eda",
                    "full",
                    "--instance-seed",
                    "3",
                    "--reference",
                    str(root / "external"),
                )
            self.assertIn("mismatched", err.getvalue())
