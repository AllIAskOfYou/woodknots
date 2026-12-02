"""Leave-one-tree-out folds with inner validation trees.

Outer fold k tests on tree k (one group of groups.json) and holds a few of the
other trees out as its validation set. The sets are chosen jointly, minimising
lexicographically: how often any one tree is used for validation, the summed
|image share - target|, and the sets themselves (fold by fold).
"""
import json
import math
import time
from itertools import combinations
from pathlib import Path

from ortools.sat.python import cp_model

from mltools.common.data import log_names

SCHEME = "loto"
PARAMS = ("val_min_trees", "val_max_trees", "val_target", "val_tol", "val_min_knot_share", "val_stratify")
DEVIATION_SCALE = 10**9  # CP-SAT needs integers: |share - target| in units of 1e-9
EPS = 1e-9


def feasible_sets(
    fold: int, images: list[int], knots: list[int], species: list[str] | None, params: dict
) -> list[tuple[int, ...]]:
    """Every validation set of outer fold `fold` that meets the hard constraints,
    lexicographically sorted. Raises, naming the failing constraints, if there is none."""
    pool = [t for t in range(len(images)) if t != fold]
    pool_images, pool_knots = sum(images[t] for t in pool), sum(knots[t] for t in pool)
    sets, total = [], 0
    passed = {"image share": 0, "knot share": 0}
    if params["val_stratify"]:
        passed["more than one species"] = 0
    for size in range(params["val_min_trees"], min(params["val_max_trees"], len(pool)) + 1):
        for trees in combinations(pool, size):
            total += 1
            share = sum(images[t] for t in trees) / pool_images
            ok = {
                "image share": abs(share - params["val_target"]) <= params["val_tol"] + EPS,
                "knot share": sum(knots[t] for t in trees) >= params["val_min_knot_share"] * pool_knots - EPS,
            }
            if params["val_stratify"]:
                ok["more than one species"] = len({species[t] for t in trees}) > 1
            for name in passed:
                passed[name] += ok[name]
            if all(ok.values()):
                sets.append(trees)
    if not sets:
        counts = ", ".join(f"{name}: {n}/{total} sets pass" for name, n in passed.items())
        raise RuntimeError(
            f"Outer fold {fold} (test {log_names(len(images))[fold]}) has no feasible validation set "
            f"among the {total} of {params['val_min_trees']}-{params['val_max_trees']} trees ({counts}; "
            "if each passes some, they fail in combination)."
        )
    return sorted(sets)


def _deviation(trees, fold: int, images: list[int], target: float) -> float:
    return abs(sum(images[t] for t in trees) / (sum(images) - images[fold]) - target)


def choose_validation(
    images: list[int], knots: list[int], species: list[str] | None, params: dict,
    time_limit: float = 300.0, seed: int = 42,
) -> tuple[list[tuple[int, ...]], dict]:
    """One validation set (tree indices) per outer fold, plus solver info."""
    num_trees = len(images)
    sets = [feasible_sets(k, images, knots, species, params) for k in range(num_trees)]
    cost = [
        [round(DEVIATION_SCALE * _deviation(trees, k, images, params["val_target"])) for trees in sets[k]]
        for k in range(num_trees)
    ]
    fixed: dict[int, int] = {}  # fold -> chosen set index
    hint: dict[int, int] = {}

    def solve(objective, max_usage=None, max_cost=None):
        m = cp_model.CpModel()
        y = {k: [m.NewBoolVar(f"y_{k}_{i}") for i in range(len(sets[k]))] for k in range(num_trees)}
        usage = m.NewIntVar(0, num_trees if max_usage is None else max_usage, "usage")
        for k in range(num_trees):
            m.AddExactlyOne(y[k])
            if k in fixed:
                m.Add(y[k][fixed[k]] == 1)
            elif k in hint:
                for i, var in enumerate(y[k]):
                    m.AddHint(var, int(i == hint[k]))
        for t in range(num_trees):
            m.Add(sum(y[k][i] for k in range(num_trees) for i, trees in enumerate(sets[k]) if t in trees) <= usage)
        total_cost = sum(cost[k][i] * y[k][i] for k in range(num_trees) for i in range(len(sets[k])))
        if max_cost is not None:
            m.Add(total_cost <= max_cost)
        if objective == "usage":
            m.Minimize(usage)
        elif objective == "cost":
            m.Minimize(total_cost)
        else:  # fold index: its first possible set
            m.Minimize(sum(i * y[objective][i] for i in range(len(sets[objective]))))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.random_seed = seed
        solver.parameters.num_workers = 1
        status = solver.Solve(m)
        name = solver.StatusName(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(f"Objective {objective}: no solution in {time_limit}s ({name})")
        for k in range(num_trees):
            hint[k] = next(i for i, var in enumerate(y[k]) if solver.Value(var))
        return name, round(solver.ObjectiveValue()), round(solver.BestObjectiveBound())

    start = time.time()
    stages = []
    status, max_usage, bound = solve("usage")
    stages.append({"stage": "min_max_usage", "status": status, "objective": max_usage, "best_bound": bound})
    status, max_cost, bound = solve("cost", max_usage)
    stages.append({
        "stage": "min_sum_deviation", "status": status,
        "objective": max_cost / DEVIATION_SCALE, "best_bound": bound / DEVIATION_SCALE,
    })
    statuses = []
    for k in range(num_trees):
        status, fixed[k], _ = solve(k, max_usage, max_cost)
        statuses.append(status)
    stages.append({"stage": "tie_break", "status": "OPTIMAL" if set(statuses) == {"OPTIMAL"} else "FEASIBLE"})
    chosen = [sets[k][fixed[k]] for k in range(num_trees)]
    return chosen, {
        "stages": stages,
        "feasible_sets_per_fold": [len(s) for s in sets],
        "wall_time_s": round(time.time() - start, 1),
    }


def build_scheme(
    groups: list[list[str]], knots: list[int], chosen: list[tuple[int, ...]], metadata: dict
) -> dict:
    """Contents of a LOTO file. Its top level is a dict with a "scheme" key, so code
    that expects the list of a k-fold partition file fails on it instead of misreading it."""
    names = log_names(len(groups))
    folds = []
    for k, val in enumerate(chosen):
        roles = {"test": [k], "val": list(val), "train": [t for t in range(len(groups)) if t != k and t not in val]}
        entry = {"fold": k}
        for role, trees in roles.items():
            entry[f"{role}_trees"] = [names[t] for t in trees]
            entry[f"{role}_images"] = sum(len(groups[t]) for t in trees)
            entry[f"{role}_knots"] = sum(knots[t] for t in trees)
        for role, trees in roles.items():
            entry[role] = [case for t in trees for case in groups[t]]
        folds.append(entry)
    trees = [
        {"tree": names[t], "first_image": cases[0], "images": len(cases), "knots": knots[t]}
        for t, cases in enumerate(groups)
    ]
    return {"scheme": SCHEME, "metadata": metadata, "trees": trees, "folds": folds}


def _check(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def validate(
    path: str, groups: list[list[str]], knots: list[int], species: list[str] | None = None, params: dict | None = None
) -> dict:
    """Solver-independent checks on a written LOTO file against the raw data;
    raises ValueError on a violation. `params` (default: the file's own) are the
    hard constraints to check. Returns the file's contents."""
    scheme = json.loads(Path(path).read_text())
    _check(scheme.get("scheme") == SCHEME, f"{path} is not a {SCHEME} file")
    params = params or scheme["metadata"]["params"]
    names = log_names(len(groups))
    index = {name: t for t, name in enumerate(names)}
    folds = scheme["folds"]
    _check([f["test_trees"] for f in folds] == [[n] for n in names], "Not every tree is the test tree exactly once, in order")
    for t, entry in enumerate(scheme["trees"]):
        expected = {"tree": names[t], "first_image": groups[t][0], "images": len(groups[t]), "knots": knots[t]}
        _check(entry == expected, f"{names[t]}: file says {entry}, data says {expected}")

    usage, deviation = dict.fromkeys(names, 0), 0.0
    for k, f in enumerate(folds):
        tag = f"Fold {k}"
        trees = {role: [index[n] for n in f[f"{role}_trees"]] for role in ("test", "val", "train")}
        _check(sorted(t for ts in trees.values() for t in ts) == list(range(len(groups))),
               f"{tag}: test, val and train trees are not disjoint or do not cover every tree")
        for role, ts in trees.items():
            _check(f[role] == [case for t in ts for case in groups[t]], f"{tag}: {role} cases are not those of its trees")
            _check(f[f"{role}_images"] == len(f[role]), f"{tag}: wrong {role} image count")
            _check(f[f"{role}_knots"] == sum(knots[t] for t in ts), f"{tag}: wrong {role} knot count")
        cases = [case for role in trees for case in f[role]]
        _check(len(cases) == len(set(cases)) == sum(map(len, groups)), f"{tag}: images overlap or are missing")

        val = trees["val"]
        _check(params["val_min_trees"] <= len(val) <= params["val_max_trees"], f"{tag}: {len(val)} validation trees")
        share = len(f["val"]) / (len(f["val"]) + len(f["train"]))
        _check(abs(share - params["val_target"]) <= params["val_tol"] + EPS, f"{tag}: validation image share {share:.4f}")
        knot_share = f["val_knots"] / (f["val_knots"] + f["train_knots"])
        _check(knot_share >= params["val_min_knot_share"] - EPS, f"{tag}: validation knot share {knot_share:.4f}")
        if params["val_stratify"]:
            _check(len({species[t] for t in val}) > 1, f"{tag}: validation trees are all {species[val[0]]}")
        deviation += abs(share - params["val_target"])
        for n in f["val_trees"]:
            usage[n] += 1

    stages = {s["stage"]: s for s in scheme["metadata"]["solver"]["stages"]}
    _check(max(usage.values()) == stages["min_max_usage"]["objective"], "Recorded max usage differs from the folds")
    _check(math.isclose(deviation, stages["min_sum_deviation"]["objective"], abs_tol=len(folds) / DEVIATION_SCALE),
           "Recorded deviation differs from the folds")
    return scheme


def format_report(scheme: dict, species: list[str] | None = None) -> str:
    folds = scheme["folds"]
    names = [t["tree"] for t in scheme["trees"]]
    species = dict(zip(names, species)) if species else {}
    val_width = max(len(" ".join(f["val_trees"])) for f in folds)
    head = (f"{'fold':>4}  {'test':<5}{'species':<9}{'img':>4}{'knots':>6}  {'val trees':<{val_width}}"
            f"{'val img%':>10}{'val knot%':>11}{'train img':>11}{'  same-species train img'}")
    lines = [head, "-" * len(head)]
    for f in folds:
        test = f["test_trees"][0]
        same = sum(t["images"] for t in scheme["trees"]
                   if t["tree"] in f["train_trees"] and species.get(t["tree"]) == species.get(test))
        lines.append(
            f"{f['fold']:>4}  {test:<5}{species.get(test, '?'):<9}{f['test_images']:>4}{f['test_knots']:>6}  "
            f"{' '.join(f['val_trees']):<{val_width}}"
            f"{100 * f['val_images'] / (f['val_images'] + f['train_images']):>10.2f}"
            f"{100 * f['val_knots'] / (f['val_knots'] + f['train_knots']):>11.2f}{f['train_images']:>11}"
            f"{same if species else '?':>24}"
        )
    lines += ["", "Validation use per tree:"]
    for n in names:
        lines.append(f"  {n} {species.get(n, '?'):<8}{sum(n in f['val_trees'] for f in folds)}")
    return "\n".join(lines)
