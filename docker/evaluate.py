"""Check stored plans with stl_check.py and compare with the paper and its CSV files."""
import csv
import glob
import json
import os
import sys

import numpy as np

import stl_check

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../logs/satellite_stl")
FOLDERS = {1: "safety_and_goal_only", 2: "all_constraints"}
FILES = {
    "cg": "counterexample_guided",
    "nl64": "random_batch_64",
    "nl32": "random_batch_32",
    "nl1": "random_batch_1",
}


def authors_rows(mission, method, seeds):
    """Read the authors' own results for the given seeds."""
    rows = []
    for seed in seeds:
        name = f"{LOGS}/{FOLDERS[mission]}/comparison/{FILES[method]}_{seed}.csv"
        with open(name, encoding="utf-8") as stream:
            rows.append(
                {r["measurement"]: float(r["value"]) for r in csv.DictReader(stream)}
            )
    return rows


def evaluate(folder):
    """Return one record for each stored plan."""
    corners, inside = stl_check.test_starts()
    records = []
    for name in sorted(glob.glob(os.path.join(folder, "m[12]_*.json"))):
        with open(name, encoding="utf-8") as stream:
            record = json.load(stream)
        data = np.load(name[:-5] + ".npz")
        mission = record["mission"]
        saved = np.vstack((data["ep"], data["trace"]))[None]
        steps, fine, effort = stl_check.simulate(data["dp"], data["ep"])
        record["simulator_error"] = float(np.abs(steps - saved).max())
        record["effort_own"] = float(effort[0])
        record["robustness_own"] = float(stl_check.check_samples(saved)[mission][0])
        record["robustness_continuous"] = float(
            stl_check.check_continuous(fine)[mission][0]
        )
        margin = stl_check.check_samples(stl_check.simulate(data["dp"], corners)[0])
        record["corners_worst"] = float(margin[mission].min())
        margin = stl_check.check_samples(stl_check.simulate(data["dp"], inside)[0])
        record["random_ok"] = float((margin[mission] > 0).mean())
        record["random_worst"] = float(margin[mission].min())
        records.append(record)
    return records


def summary(records):
    """Print one table for each mission; return the numbers."""
    table = {}
    for mission in (1, 2):
        for method in FILES:
            rows = [
                r for r in records if (r["mission"], r["method"]) == (mission, method)
            ]
            if not rows:
                continue
            theirs = authors_rows(mission, method, [r["seed"] for r in rows])

            def median(key, source=rows):
                return float(np.median([r[key] for r in source]))

            entry = {
                "n": len(rows),
                "ok_authors_metric": sum(r["robustness_authors"] > 0 for r in rows),
                "ok_own": sum(r["robustness_own"] > 0 for r in rows),
                "ok_continuous": sum(r["robustness_continuous"] > 0 for r in rows),
                "ok_csv": sum(r["STL Robustness"] > 0 for r in theirs),
                "ok_all_corners": sum(r["corners_worst"] > 0 for r in rows),
                "random_ok_mean": float(np.mean([r["random_ok"] for r in rows])),
                "margin_authors_metric": median("robustness_authors"),
                "margin_own": median("robustness_own"),
                "margin_csv": median("STL Robustness", theirs),
                "effort": median("effort"),
                "effort_csv": median("Total effort (N-s)", theirs),
                "cost": median("cost"),
                "cost_csv": median("Cost", theirs),
                "time_mean": float(np.mean([r["opt_time"] for r in rows])),
                "time_mean_csv": float(
                    np.mean([r["Optimization time (s)"] for r in theirs])
                ),
                "population_median": median("population"),
                "population_max": max(r["population"] for r in rows),
                "simulator_error_max": max(r["simulator_error"] for r in rows),
            }
            table[f"m{mission}_{method}"] = entry
            print(f"mission {mission}, {method}")
            for key, value in entry.items():
                text = f"{value:.4g}" if isinstance(value, float) else value
                print(f"    {key:24s} {text}")
    return table


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.environ["OUT_DIR"]
    records = evaluate(folder)
    table = summary(records)
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump({"table": table, "records": records}, stream, indent=1)


if __name__ == "__main__":
    main()
