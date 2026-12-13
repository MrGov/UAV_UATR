"""Recheck exported JSON lines against their instance and resource trajectories."""

import argparse
import json
from dataclasses import replace
from math import isclose
from pathlib import Path
from random import Random

from .schedule import TYPES, Visit, read_map
from .model import Schedule
from .run import checked_result, instance_hash


def audit(row, maps):
    stations = row.get("supply_stations")
    points = read_map(maps / row["map"], Random(row["instance_seed"]), stations=stations)
    if row["instance_hash"] != instance_hash(points, stations) or len(row["paths"]) != len(TYPES):
        raise ValueError("Instance or fleet mismatch")
    sol = Schedule()
    teams = [[] for _ in row["sequence"]]
    ends = [0.0] * len(teams)
    for k, path in enumerate(row["paths"]):
        for raw in path:
            visit = Visit(**raw)
            if not 0 <= visit.no < len(teams) or row["sequence"][visit.no] != visit.id:
                raise ValueError("Visit outside task sequence")
            teams[visit.no].append(k)
            ends[visit.no] = visit.end
            sol.fleet[k].path.append(visit)
    sol.seq = [
        replace(points[j], no=i, assigned=tuple(teams[i]), end=ends[i])
        for i, j in enumerate(row["sequence"])
    ]
    checked = checked_result(points, sol)
    for logged, decoded in zip(sol.fleet, checked.fleet):
        if len(logged.path) != len(decoded.path):
            raise ValueError("Missing or surplus visits")
        for a, b in zip(logged.path, decoded.path):
            if (a.id, a.no, a.charges) != (b.id, b.no, b.charges) or not all(
                isclose(getattr(a, key), getattr(b, key), abs_tol=1e-6)
                for key in ("start", "end", "endurance", "volume")
            ):
                raise ValueError("Stored visit differs from decoded visit")
    if row["area"] != checked.score:
        raise ValueError("Reported area mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--maps",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "code/ar_uav-uatr_ma_v1.0/map_ini",
    )
    args = parser.parse_args()
    for path in args.files:
        rows = path.read_text(encoding="utf-8-sig").splitlines()
        for row in rows:
            audit(json.loads(row), args.maps)
        print(f"{path}: {len(rows)} schedules verified")
