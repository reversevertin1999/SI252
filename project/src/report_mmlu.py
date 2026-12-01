"""Evaluate a held-out MCQ routing benchmark across deadlines and mean communication budgets."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import (THRESHOLDS, FittedQ, default_deadlines, fit_temperatures, greedy_statistics,
                      load, nbytes, prepare_observations, read_rows, rollout, summarize, tempered)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_error_correlations(path, trace, test, pool):
    errors = np.asarray([[trace[q][m]["pred"] != trace[q][m]["gold"] for m in pool] for q in test], dtype=float)
    centered = errors - errors.mean(axis=0)
    gram = centered.T @ centered
    scales = np.sqrt(np.diag(gram))
    rows = []
    for i, m in enumerate(pool):
        record = {"model": m}
        for j, other in enumerate(pool):
            denominator = scales[i] * scales[j]
            record[other] = gram[i, j] / denominator if denominator else ""
        rows.append(record)
    write_csv(path, rows)


def paired(records, reference, bootstrap_indices):
    """Pair by qid. Bootstrap entire questions, keeping both answers together."""
    if [r["qid"] for r in records] != [r["qid"] for r in reference]:
        raise ValueError("Misaligned questions in paired comparison")
    diff = np.array([int(a["correct"]) - int(b["correct"]) for a, b in zip(records, reference)])
    bounds = np.quantile(diff[bootstrap_indices].mean(axis=1), [0.025, 0.975])
    return {"only_method_correct": int(sum(diff == 1)), "only_large_correct": int(sum(diff == -1)),
            "same_result": int(sum(diff == 0)), "delta_correct_count": int(diff.sum()),
            "delta_accuracy": float(diff.mean()), "delta_ci_low": float(bounds[0]), "delta_ci_high": float(bounds[1])}


def predefine_grid(trace, train, pool, large, comm, explicit_d, explicit_b):
    if explicit_d is None:
        ds = default_deadlines(trace, train, pool, comm, large)
        # Add a loose operating point determined before observing test results.
        longest = max(max(sum(trace[q][m]["latency_ms"] for m in pool),
                          trace[q][large]["latency_ms"], max(trace[q][m]["latency_ms"] for m in pool) + comm)
                      for q in train)
        ds.append(max(0.001, round(1.1 * longest, 3)))
    else:
        ds = explicit_d
    if explicit_b is None:
        costs = [np.mean([nbytes(trace[q][m]) for q in train]) for m in pool]
        typical = float(np.median(costs))
        targets = [min(costs), typical * 1.15, typical * 1.5, typical * 2, typical * 3, sum(costs) * 1.1]
        bs = [max(1, int(np.ceil(value / 64) * 64)) for value in targets]
    else:
        bs = explicit_b
    if not all(np.isfinite(ds)) or min(ds) <= 0 or not all(np.isfinite(bs)) or min(bs) < 0:
        raise ValueError("Deadlines must be positive; byte budgets must be nonnegative")
    return sorted(set(ds)), sorted(set(bs))


def main(args):
    large_ids = {row["model"] for row in read_rows(args.large_trace)}
    if len(large_ids) != 1:
        raise ValueError("--large-trace must contain one large-model ID")
    large = large_ids.pop()
    paths = list(dict.fromkeys(Path(p).resolve() for p in [*args.traces, args.large_trace]))
    questions, splits, trace, models = load(args.data, paths)
    pool = [m for m in models if m != large]
    if not pool:
        raise ValueError("Need at least one small model")
    if not np.isfinite(args.comm_ms) or args.comm_ms < 0:
        raise ValueError("Communication latency must be finite and nonnegative")
    lambdas = sorted(set(args.lambdas))
    if not all(np.isfinite(lambdas)) or min(lambdas) < 0:
        raise ValueError("Lambda grid must contain finite nonnegative values")

    train, val, test = (splits[k] for k in ("train", "val", "test"))
    ds, budgets = predefine_grid(trace, train, pool, large, args.comm_ms, args.deadlines_ms, args.budgets_bytes)
    temperatures = fit_temperatures(trace, train, pool)
    observations = prepare_observations(trace, splits, pool, temperatures)
    speed_order = sorted(pool, key=lambda m: np.mean([trace[q][m]["latency_ms"] for q in train]))
    ranked, median_ms, train_accuracy = greedy_statistics(trace, train, pool)
    policies = {}
    for lam in lambdas:
        fqi = FittedQ(pool, observations, questions, ds)
        fqi.fit(train, trace, ds, lam)
        policies[lam] = fqi
    print(f"Trained {len(policies)} FQI models on {len(train)} questions; evaluating {len(ds)} deadlines.", flush=True)

    fixed = {f"single/{m}": [("single", m)] for m in pool}
    families = {**fixed, "single_large": [("single", large)], "best_single_small": [("single", m) for m in pool],
                "fixed_threshold_cascade": [("cascade", t) for t in THRESHOLDS],
                "accuracy_only_greedy": [("accuracy_greedy", t) for t in THRESHOLDS],
                "serial_majority": [("serial_vote", None)], "ideal_parallel_majority": [("parallel_vote", None)],
                "fqi": [("fqi", lam) for lam in lambdas]}
    indices = np.random.default_rng(252).integers(0, len(test), size=(2000, len(test)))
    budget_rows, lambda_rows, fqi_large_rows, decisions = [], [], [], []
    for deadline in ds:
        @lru_cache(maxsize=None)
        def records(split, config):
            kind, param = config
            return [rollout(q, trace, pool, observations, speed_order, kind, param, deadline, args.comm_ms,
                            policies.get(param) if kind == "fqi" else None, (ranked, median_ms))
                    for q in splits[split]]

        @lru_cache(maxsize=None)
        def stats(split, config):
            return summarize(records(split, config), 0.0)

        @lru_cache(maxsize=None)
        def against_large(config):
            return paired(records("test", config), records("test", ("single", large)), indices)

        def pick(configs, *, lam=0.0, budget=None):
            # This selector can see validation summaries only. If no candidate
            # satisfies the validation budget, retain the cheapest for diagnosis.
            def utility_key(cfg):
                s = stats("val", cfg)
                return (s["effective_accuracy"] - lam * s["mean_bytes"] / 1024,
                        -s["mean_bytes"], -s["mean_issued_latency_ms"])
            available = [cfg for cfg in configs if budget is None or stats("val", cfg)["mean_bytes"] <= budget]
            if available:
                return max(available, key=utility_key)
            return max(configs, key=lambda cfg: (-stats("val", cfg)["mean_bytes"], *utility_key(cfg)))

        def measurements(family, config):
            v, t = stats("val", config), stats("test", config)
            val_data = {"val_correct": v["correct_on_time"], "val_n": v["n"], "val_mean_bytes": v["mean_bytes"],
                        "val_mean_issued_latency_ms": v["mean_issued_latency_ms"]}
            test_data = {"test_" + k: t[k] for k in (
                "n", "correct_on_time", "effective_accuracy", "timeouts", "mean_queries", "mean_bytes",
                "mean_latency_ms", "mean_issued_latency_ms", "mean_prompt_tokens", "mean_output_tokens",
                "multi_query_count", "first_wrong_to_on_time_correct", "first_correct_to_wrong_or_timeout")}
            return {"deadline_ms": deadline, "method": family, "setting": config[1],
                    **val_data, **test_data, **against_large(config)}

        for lam in lambdas:
            for family, configs in families.items():
                config = ("fqi", lam) if family == "fqi" else pick(configs, lam=lam)
                row = measurements(family, config)
                row.update(lambda_per_kib=lam,
                           test_utility=row["test_effective_accuracy"] - lam * row["test_mean_bytes"] / 1024)
                lambda_rows.append(row)
        for b in budgets:
            large_val_ok = stats("val", ("single", large))["mean_bytes"] <= b
            large_test_ok = stats("test", ("single", large))["mean_bytes"] <= b
            for family, configs in families.items():
                config = pick(configs, budget=b)
                row = measurements(family, config)
                val_ok, test_ok = row["val_mean_bytes"] <= b, row["test_mean_bytes"] <= b
                feasible = val_ok and test_ok
                large_feasible = large_val_ok and large_test_ok
                feasibility = {(True, True): "both", (True, False): "method_only",
                               (False, True): "large_only", (False, False): "neither"}
                row.update(budget_bytes=b, val_budget_ok=val_ok, test_budget_ok=test_ok,
                           large_val_budget_ok=large_val_ok, large_test_budget_ok=large_test_ok,
                           both_within_budget=feasible and large_feasible,
                           feasibility=feasibility[feasible, large_feasible])
                budget_rows.append(row)
                if family == "fqi":
                    delta = row["delta_correct_count"]
                    result = "more_correct" if delta > 0 else "fewer_correct" if delta < 0 else "equal_correct"
                    fqi_large_rows.append({**row, "observed_result": result if row["both_within_budget"]
                                   else "budget_incomparable"})
                    for record in records("test", config):
                        decisions.append({"deadline_ms": deadline, "budget_bytes": b, "lambda_per_kib": config[1],
                                          "qid": record["qid"], "models_queried": "|".join(record["actions"]),
                                          "prediction": record["prediction"], "gold": record["gold"],
                                          "correct_on_time": record["correct"], "on_time": record["on_time"],
                                          "bytes": record["bytes"], "latency_ms": record["latency_ms"]})
        records.cache_clear()
        stats.cache_clear()
        against_large.cache_clear()

    dest = args.out_dir
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "deadline_budget.csv", budget_rows)
    write_csv(dest / "deadline_lambda.csv", lambda_rows)
    write_csv(dest / "fqi_vs_large.csv", fqi_large_rows)
    write_csv(dest / "fqi_test_decisions.csv", decisions)
    write_error_correlations(dest / "test_error_correlation.csv", trace, test, pool)
    mass_report = {m: {} for m in models}
    for model in models:
        for split, qids in splits.items():
            known = [trace[q][model]["valid_option_mass"] for q in qids
                     if trace[q][model].get("valid_option_mass") is not None]
            mass_report[model][split] = {"exact_mass_count": len(known), "rows": len(qids),
                                         "mean_exact_mass": float(np.mean(known)) if known else None}
    calibration = {}
    for i, m in enumerate(pool):
        rows = [trace[q][m] for q in test]
        y = np.array([row["pred"] == row["gold"] for row in rows], dtype=float)
        baseline = [tempered(row, temperatures[m])[sorted(row["choice_probs"]).index(row["pred"])] for row in rows]
        fitted = [observations[q, 1 << i].confidence for q in test]
        calibration[m] = {"temperature_only_brier": float(np.mean((np.array(baseline) - y) ** 2)),
                          "single_stop_brier": float(np.mean((np.array(fitted) - y) ** 2)), "n": len(test)}
    def classify(b, status):
        return [r["deadline_ms"] for r in fqi_large_rows if r["budget_bytes"] == b and r["observed_result"] == status]
    summary = dict(
        splits=splits, small_models=pool, large_model=large, deadlines_ms=ds, mean_budgets_bytes=budgets,
        input_sha256={str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [Path(args.data), *paths]},
        lambdas_per_kib=lambdas, parallel_comm_ms=args.comm_ms,
        training_temperatures=temperatures, training_accuracy=train_accuracy,
        training_latency_order=speed_order, training_accuracy_order=ranked, training_median_ms=median_ms,
        mass_by_model_and_split=mass_report,
        test_single_calibration=calibration,
        observed_fqi_vs_large=[{"budget_bytes": b, **{k: classify(b, k) for k in
                                   ("more_correct", "equal_correct", "fewer_correct", "budget_incomparable")}}
                               for b in budgets],
        protocol={
            "split": "Train fits confidences, aggregation, FQI and greedy ordering. Val selects parameters separately per deadline. Same held-out qids score every method.",
            "mass": "Only valid_option_mass is treated as exact. Legacy top-20 observable mass is a truncated lower bound. Missing exact values have explicit missing indicators.",
            "scoring": "On-time correctness uses the selected valid-option answer, including for the large baseline. Unrestricted greedy token format is recorded separately by the collector.",
            "small_pool": "Large comparator cannot be queried by routing, voting, or cascades.",
            "accuracy_greedy": "Stop at validation-tuned confidence threshold or if no remaining candidate's training median latency fits. Otherwise query highest training accuracy among candidates that fit. With no initial candidate that fits, query the training-fastest median model.",
            "serial": "Warm-model same-qid replay; serial adds individual latencies, omits model swapping and stops dispatching after timeout. All issued calls are charged.",
            "parallel": "Ideal independent workers, all outputs required: max of measured delays plus assumed parallel communication time. Requests and response byte counts add.",
            "cost": "Request and response application-layer bytes per issued call; lambda penalizes KiB (1024 bytes). All budget constraints concern mean bytes per question.",
            "deadline_grid": "Explicit CLI deadlines if supplied; otherwise training latency quantiles and 110% of the longest training comparator or full-pool latency.",
            "budget_grid": "Explicit CLI budgets if supplied; otherwise rounded-up training byte targets: lowest mean singleton, 1.15/1.5/2/3 x median mean singleton, 1.1 x all-small mean sum.",
            "budget_selection": "Choose FQI lambda/baseline config with highest val on-time accuracy among configs within B. Ties use lower bytes then lower issued latency. No feasible config: expose cheapest and mark val_budget_ok false. Report realized test cost even when selected on val.",
            "lambda_selection": "FQI trained at each lambda. At that same lambda choose baseline params maximizing val accuracy minus lambda x val mean KiB.",
            "uncertainty": "Pointwise 95% paired percentile bootstrap over test questions, 2000 resamples, seed 252. No adjustment across grid points. A degenerate interval when all sampled outcomes tie cannot establish population equivalence. Discrete observed wins compare counts only where both methods meet val and test budget; deadlines between evaluated points are not inferred.",
            "correlation": "Test-question Pearson correlation of raw small-model error indicators; blank denotes zero variance."
        })
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Wrote {len(budget_rows)} deadline/budget rows and {len(lambda_rows)} deadline/lambda rows to {dest}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--traces", required=True, nargs="+", help="Small-model trace files")
    parser.add_argument("--large-trace", required=True, help="Single-large comparator trace")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--comm-ms", default=5.0, type=float)
    parser.add_argument("--lambdas", default=[0, 0.003, 0.01, 0.03, 0.1, 0.3], nargs="+", type=float)
    parser.add_argument("--deadlines-ms", nargs="+", type=float)
    parser.add_argument("--budgets-bytes", nargs="+", type=float)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
