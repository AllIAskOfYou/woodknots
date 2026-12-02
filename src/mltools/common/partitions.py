"""Several log-grouped k-fold partitions that differ in which logs share a fold.

A log is one group of groups.json, i.e. one tree. All partitions come from one
CP-SAT model in which no two logs share a fold in more than one partition (or,
if none is found, as few pairs as possible do), with the fold-size range
r[p] = max_f size - min_f size (in images) minimised lexicographically: first
max_p r[p], then sum_p r[p].
"""
import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

from ortools.sat.python import cp_model

from mltools.common.data import count_bounds, load_log_metadata, log_names  # noqa: F401


def partition_from_folds(folds: list[dict], groups: list[list[str]]) -> list[list[int]]:
    """Log indices per fold of a folds file, in file order. Raises unless each
    "val" list is a concatenation of whole groups, which is also what makes
    folds_from_partition rewrite it byte for byte."""
    log_of = {case: log for log, cases in enumerate(groups) for case in cases}
    partition = []
    for f, entry in enumerate(folds):
        logs = []
        for case in entry["val"]:
            if case not in log_of:
                raise ValueError(f"Fold {f}: case {case} belongs to no group")
            if not logs or logs[-1] != log_of[case]:
                logs.append(log_of[case])
        if [case for log in logs for case in groups[log]] != entry["val"]:
            raise ValueError(f"Fold {f}: val is not a concatenation of whole logs")
        partition.append(logs)
    return partition


def log_metadata_template(groups: list[list[str]]) -> dict:
    names = log_names(len(groups))
    return {
        "_doc": "One entry per group of groups.json, in order. species: e.g. beech, spruce, oak, "
        "larch. bark: e.g. bark, debarked. null = unknown.",
        "logs": [
            {"log": names[i], "first_image": cases[0], "n_images": len(cases), "species": None, "bark": None}
            for i, cases in enumerate(groups)
        ],
    }


def stratify_strata(metadata: list[dict]) -> dict[str, list[int]]:
    """Log indices per species and per bark status ("species=beech", ...). Bark is
    skipped when it isn't recorded at all; partly missing values raise."""
    strata = {}
    for key in ("species", "bark"):
        values = [entry.get(key) for entry in metadata]
        if key == "bark" and not any(values):
            continue
        missing = [entry["log"] for entry, v in zip(metadata, values) if not v]
        if missing:
            raise ValueError(f"--stratify needs {key} for every log, missing for {missing}")
        for log, v in enumerate(values):
            strata.setdefault(f"{key}={v.lower()}", []).append(log)
    return strata


def fold_sizes(partition: list[list[int]], sizes: list[int]) -> list[int]:
    return [sum(sizes[l] for l in logs) for logs in partition]


def cooccurrence(partitions: list[list[list[int]]], num_logs: int) -> list[list[int]]:
    """[i][j] = number of partitions in which logs i and j share a fold."""
    co = [[0] * num_logs for _ in range(num_logs)]
    for partition in partitions:
        for logs in partition:
            for i, j in combinations(logs, 2):
                co[i][j] += 1
                co[j][i] += 1
    return co


def repeated_pairs(co: list[list[int]]) -> list[tuple[int, int, int]]:
    return [(i, j, co[i][j]) for i, j in combinations(range(len(co)), 2) if co[i][j] > 1]


def _add_lex_leq(m: cp_model.CpModel, a: list, b: list):
    """a <= b lexicographically."""
    prefix_equal = None  # empty prefix: always equal
    for k in range(len(a)):
        ct = m.Add(a[k] <= b[k])
        if prefix_equal is not None:
            ct.OnlyEnforceIf(prefix_equal)
        if k == len(a) - 1:
            break
        same = m.NewBoolVar(f"same_{k}")
        m.Add(a[k] == b[k]).OnlyEnforceIf(same)
        m.Add(a[k] != b[k]).OnlyEnforceIf(same.Not())
        nxt = m.NewBoolVar(f"prefix_equal_{k + 1}")
        m.AddImplication(nxt, same)
        if prefix_equal is None:
            m.AddImplication(same, nxt)
        else:
            m.AddImplication(nxt, prefix_equal)
            m.AddBoolOr([prefix_equal.Not(), same.Not(), nxt])
        prefix_equal = nxt


class _Model:
    def __init__(self, sizes, num_folds, num_partitions, hard_pairs, strata=None, max_range=None):
        m = self.m = cp_model.CpModel()
        P, L, F = num_partitions, len(sizes), num_folds
        min_logs, max_logs = count_bounds(L, F)
        total = sum(sizes)
        x = self.x = {(p, l, f): m.NewBoolVar(f"x_{p}_{l}_{f}") for p in range(P) for l in range(L) for f in range(F)}

        for p in range(P):
            for l in range(L):
                m.AddExactlyOne([x[p, l, f] for f in range(F)])
            for f in range(F):
                m.AddLinearConstraint(sum(x[p, l, f] for l in range(L)), min_logs, max_logs)

        # b >= x_i AND x_j: the only direction an upper bound on sum(b) needs
        excess = []
        for i, j in combinations(range(L), 2):
            both = []
            for p in range(P):
                for f in range(F):
                    b = m.NewBoolVar(f"b_{p}_{f}_{i}_{j}")
                    m.AddBoolOr([x[p, i, f].Not(), x[p, j, f].Not(), b])
                    both.append(b)
            if hard_pairs:
                m.Add(sum(both) <= 1)
            else:
                e = m.NewIntVar(0, P - 1, f"excess_{i}_{j}")
                m.Add(e >= sum(both) - 1)
                excess.append(e)
        self.repeats = sum(excess)

        self.range = []
        for p in range(P):
            s = [m.NewIntVar(0, total, f"s_{p}_{f}") for f in range(F)]
            for f in range(F):
                m.Add(s[f] == sum(sizes[l] * x[p, l, f] for l in range(L)))
            hi, lo = m.NewIntVar(0, total, f"hi_{p}"), m.NewIntVar(0, total, f"lo_{p}")
            m.AddMaxEquality(hi, s)
            m.AddMinEquality(lo, s)
            r = m.NewIntVar(0, total, f"r_{p}")
            m.Add(r == hi - lo)
            self.range.append(r)
        self.worst = m.NewIntVar(0, total, "worst_range")
        m.AddMaxEquality(self.worst, self.range)
        self.total_range = sum(self.range)

        if max_range is not None:
            for p in range(P):
                m.Add(self.range[p] <= max_range)
        for logs in (strata or {}).values():
            for p in range(P):
                for f in range(F):
                    m.AddLinearConstraint(sum(x[p, l, f] for l in logs), *count_bounds(len(logs), F))

        # Fold labels: fold f opens with the lowest log not in folds < f, i.e. a log
        # in fold f >= 1 needs a lower log in fold f - 1.
        for p in range(P):
            m.Add(x[p, 0, 0] == 1)
            for l in range(1, L):
                for f in range(1, F):
                    m.AddBoolOr([x[p, l, f].Not()] + [x[p, k, f - 1] for k in range(l)])
        # Interchangeable partitions: order by their canonical fold-label vectors
        g = {}
        for p in range(P):
            for l in range(L):
                g[p, l] = m.NewIntVar(0, F - 1, f"g_{p}_{l}")
                m.Add(g[p, l] == sum(f * x[p, l, f] for f in range(F)))
        for p in range(P - 1):
            _add_lex_leq(m, [g[p, l] for l in range(L)], [g[p + 1, l] for l in range(L)])


def solve_partitions(
    sizes: list[int],
    num_folds: int,
    num_partitions: int,
    strata: dict[str, list[int]] = None,
    max_range: int = None,
    time_limit: float = 300.0,
    seed: int = 42,
    workers: int = 8,
    log_search: bool = False,
) -> tuple[list[list[list[int]]], dict]:
    """Partitions as log-index lists per fold, each fold holding
    floor to ceil of logs / folds, plus solver info for every stage."""
    stages, bounds, hint = [], {}, {}

    def run(name, hard_pairs, objective):
        mdl = _Model(sizes, num_folds, num_partitions, hard_pairs, strata, max_range)
        if "repeats" in bounds:
            mdl.m.Add(mdl.repeats <= bounds["repeats"])
        if "worst" in bounds:
            mdl.m.Add(mdl.worst <= bounds["worst"])
        mdl.m.Minimize(getattr(mdl, objective))
        for key, value in hint.items():
            mdl.m.AddHint(mdl.x[key], value)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.random_seed = seed
        solver.parameters.num_workers = workers
        solver.parameters.log_search_progress = log_search
        start = time.time()
        status = solver.Solve(mdl.m)
        info = {"stage": name, "status": solver.StatusName(status), "wall_time_s": round(time.time() - start, 1)}
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            info["objective"] = round(solver.ObjectiveValue())
            info["best_bound"] = round(solver.BestObjectiveBound())
            hint.clear()
            hint.update({key: solver.Value(var) for key, var in mdl.x.items()})
        stages.append(info)
        print(f"[{name}] {info}")
        return status, solver, mdl

    def require_solution(status, name):
        if status == cp_model.INFEASIBLE:
            raise RuntimeError(f"Stage {name} is infeasible: relax --stratify / --max-range.")
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(f"Stage {name} found no solution in {time_limit}s (status unknown): raise --time-limit.")

    hard, fallback_reason = True, None
    status, solver, mdl = run("min_worst_range", True, "worst")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        fallback_reason = (
            "proven infeasible" if status == cp_model.INFEASIBLE
            else f"no solution within {time_limit}s ({solver.StatusName(status)}), not proven infeasible"
        )
        print(f"Pair diversity (every pair shares a fold at most once): {fallback_reason}; "
              "falling back to minimising the number of repeated pairs first.")
        hard = False
        status, solver, mdl = run("min_repeated_pairs", False, "repeats")
        require_solution(status, "min_repeated_pairs")
        bounds["repeats"] = round(solver.ObjectiveValue())
        status, solver, mdl = run("min_worst_range", False, "worst")
    require_solution(status, "min_worst_range")
    bounds["worst"] = round(solver.ObjectiveValue())
    status, solver, mdl = run("min_total_range", hard, "total_range")
    require_solution(status, "min_total_range")

    partitions = [
        [[l for l in range(len(sizes)) if solver.Value(mdl.x[p, l, f])] for f in range(num_folds)]
        for p in range(num_partitions)
    ]
    return partitions, {"pair_constraint": "hard" if hard else "minimised", "fallback_reason": fallback_reason, "stages": stages}


def _check(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def validate(
    partition_files: list[str], groups: list[list[str]], num_folds: int
) -> tuple[list[list[list[int]]], list[list[int]]]:
    """Solver-independent checks on written folds files; raises ValueError on a
    violation. Returns the log partitions read back from the files and their
    co-occurrence matrix (pair repeats are left to the caller)."""
    num_logs = len(groups)
    min_logs, max_logs = num_logs // num_folds, -(-num_logs // num_folds)
    all_cases = sorted(case for cases in groups for case in cases)
    partitions = []
    for path in partition_files:
        folds = json.loads(Path(path).read_text())
        partition = partition_from_folds(folds, groups)
        _check(len(partition) == num_folds, f"{path}: {len(partition)} folds, expected {num_folds}")
        _check(sorted(l for logs in partition for l in logs) == list(range(num_logs)),
               f"{path}: not every log appears exactly once")
        _check(all(min_logs <= len(logs) <= max_logs for logs in partition),
               f"{path}: fold sizes in logs are {[len(logs) for logs in partition]}, expected {min_logs}-{max_logs} each")
        _check(sum(len(entry["val"]) for entry in folds) == len(all_cases),
               f"{path}: fold image counts do not sum to {len(all_cases)}")
        for f, entry in enumerate(folds):
            _check(set(entry["train"]).isdisjoint(entry["val"]) and sorted(entry["train"] + entry["val"]) == all_cases,
                   f"{path}: fold {f} train/val are not a partition of the dataset")
        partitions.append(partition)
    return partitions, cooccurrence(partitions, num_logs)


def _composition(values: list) -> str:
    counts = Counter("?" if v is None else v for v in values)
    return ", ".join(f"{v}x{n}" if n > 1 else v for v, n in sorted(counts.items()))


def format_report(partitions, sizes, co, metadata=None) -> str:
    names = log_names(len(sizes))
    species = [m.get("species") for m in metadata] if metadata else [None] * len(sizes)
    bark = [m.get("bark") for m in metadata] if metadata else [None] * len(sizes)
    lines = []
    for p, partition in enumerate(partitions):
        totals = fold_sizes(partition, sizes)
        lines.append(f"Partition {p}: fold sizes {totals}, r = {max(totals) - min(totals)}")
        lines.append(f"  {'fold':<5}{'logs':<15}{'images':>7}  {'largest log':<16}{'species':<26}bark")
        for f, logs in enumerate(partition):
            top = max(logs, key=lambda l: sizes[l])
            share = f"{sizes[top] / totals[f]:.2f} ({names[top]})"
            lines.append(
                f"  {f:<5}{' '.join(names[l] for l in logs):<15}{totals[f]:>7}  {share:<16}"
                f"{_composition([species[l] for l in logs]):<26}{_composition([bark[l] for l in logs])}"
            )
        lines.append("")
    lines.append("Co-occurrence (partitions in which a pair shares a fold):")
    lines.append("     " + " ".join(f"{n[1:]:>2}" for n in names))
    for i, row in enumerate(co):
        lines.append(f"{names[i]:<5}" + " ".join(" -" if i == j else f"{c:>2}" for j, c in enumerate(row)))
    pairs = repeated_pairs(co)
    lines.append(f"Repeated pairs: {[(names[i], names[j], c) for i, j, c in pairs] if pairs else 'none'}")
    return "\n".join(lines)
