"""Check the internal consistency of aggregate paper tables, without model inputs."""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ("support", "contra")


def records(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def index(name, *fields):
    data = {}
    for row in records(name):
        key = tuple(row[f] for f in fields)
        if key in data:
            raise ValueError(f"Duplicate {name} key {key}")
        data[key] = row
    return data


def check(value, expected, label):
    if not math.isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {value} != {expected}")


def check_contrast(row, first, second, key, label):
    check(row[key], float(first) - float(second), label)
    if not -1 <= float(row["lower95"]) <= float(row["upper95"]) <= 1:
        raise ValueError(f"Invalid interval for {label}")


def main():
    # Differences use unrounded AP values. Each comparator needs a FULL row.
    rank = index("rankings", "panel", "task", "subset", "method")
    diffs = index("paired_AP", "panel", "task", "subset", "comparator")
    check(len(rank), 274, "rankings")
    check(len(diffs), 187, "contrasts")
    for key, r in rank.items():
        for metric in ("ap", "auc", "NDCG@10", "random_ap"):
            if not 0 <= float(r[metric]) <= 1:
                raise ValueError(f"Out of range {metric} for {key}")
        if key[-1] == "FULL":
            continue
        ref = rank[key[:-1] + ("FULL",)]
        for field in ("diseases", "P", "U", "fold_diseases", "fit_diseases", "random_ap"):
            check(ref[field], r[field], (key, field))
        contrast = diffs[key]
        check(contrast["diseases"], r["diseases"], key)
        check(contrast["bootstrap_draws"], 10000, key)
        check_contrast(contrast, ref["ap"], r["ap"], "AP_difference", key)

    counts = index("split_counts", "cell", "partition")
    check(len(counts), 15, "partitions")
    for key, r in counts.items():
        check(r["within_fold_overlap"], 0, key)
        check(r["protected_overlap"], 0, key)
    for field, expected in zip(("S", "C", "U"), (28968, 1804, 55055)):
        check(sum(int(r[field]) for (c, p), r in counts.items() if p == "outer"), expected, field)

    arms = index("ablation_runs", "cell", "seed_index", "task", "method")
    check(len(arms), 40, "training arms")
    for key, r in arms.items():
        matched = arms[key[:-1] + ("FULL",)]
        if key[-2:] == ("support", "NO_PATH") and float(r["FULL_minus_arm"]) <= 0:
            raise ValueError(f"Unexpected Support ablation direction for {key}")
        check(float(matched["AP"]) - float(r["AP"]), r["FULL_minus_arm"], key)
        check(r["n"], matched["n"], key)

    coverage = index("coverage", "cell", "task")
    deleted = index("path_deletion", "cell", "task", "min_paths")
    for task, queries, with_path, multi in zip(TASKS, (67347, 53291), (5111, 3102), (3641, 2226)):
        keys = [(f"R0F{fold}", task) for fold in range(5)]
        for field, expected in (("queries", queries), ("n_path_queries", with_path), ("eligible_step", 0)):
            check(sum(int(coverage[k][field]) for k in keys), expected, (task, field))
        check(sum(int(deleted[k + ("2",)]["n"]) for k in keys), multi, task)
        wins = sum(float(deleted[k + ("2",)]["top_larger_fraction"]) * int(deleted[k + ("2",)]["n"])
                   for k in keys)
        check(round(wins * 100 / multi, 2), 78.19 if task == "support" else 66.35, task)
        for key in keys:
            check(coverage[key]["n_path_queries"], deleted[key + ("1",)]["n"], key)
            r = deleted[key + ("2",)]
            check(float(r["top_abs"]) - float(r["random_abs"]), r["top_minus_random"], key)

    for name, n in (("contra_repeats", 16), ("path_bypass", 4)):
        data = index(name, "task", "analysis", "comparison")
        check(len(data), n, name)
        for key, r in data.items():
            check_contrast(r, r["AP"], r["comparator_AP"], "delta_AP", key)
            if name == "contra_repeats" and key[1] == "all":
                check(r["delta_AP"], diffs["outer", "contra", "all", key[2]]["AP_difference"], key)
    cohort = index("cohort_omissions", "omission_index_by_descending_positive_count")
    check(len(cohort), 13, "cohort")
    check(cohort[("",)]["AP_difference"],
          diffs["first_approval_year_cohort", "contra", "all", "cold_pair"]["AP_difference"], "cohort")
    check(cohort[("1",)]["P_removed"], 56, "largest contributor")
    check(cohort[("1",)]["evaluable_diseases"], 32, "surviving diseases")
    for key, r in cohort.items():
        check_contrast(r, r["EviHGT_AP"], r["PairMLP_D1_AP"], "AP_difference", key)
        check(int(r["P_removed"]) + int(r["remaining_P_before_eligibility"]), 95, key)
        check(int(r["evaluable_diseases"]) + int(r["lost_diseases"]), 79, key)
    print("Verified 274 metric rows, 187 paired contrasts, split counts, ablations and sensitivity tables.")


if __name__ == "__main__":
    main()
