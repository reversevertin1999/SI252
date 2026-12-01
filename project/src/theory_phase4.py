"""Fit the Phase 4 analytic comparisons using only the two primary training splits."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np

from collect_traces import canonical_number
from solver_dp import DELAYS, check as check_stopping_dp

PROJECT = Path(__file__).resolve().parents[1]
SMALL = ("qwen", "phi", "llama", "gemma", "mistral")
NETWORK = SMALL[:3]
COMM_MS = 5.0
BOOT = 2000
SEED = 252


def training_data(dataset):
    questions = [json.loads(s) for s in (PROJECT / "data" / f"{dataset}.jsonl").open()]
    questions = {r["qid"]: r for r in questions if r["split"] == "train"}
    qids = sorted(questions)
    rows = {}
    for m in (*SMALL, "large"):
        selected = {}
        with (PROJECT / "traces" / dataset / f"{m}.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                q = r["qid"]
                if q in questions:
                    target = questions[q]["gold"]
                    target = canonical_number(target) if dataset == "gsm500" else target
                    if q in selected or r["gold"] != target:
                        raise ValueError(f"Unpaired {dataset}/{m}/{q}")
                    selected[q] = r
        if set(selected) != set(qids):
            raise ValueError(f"Incomplete training traces for {m}")
        rows[m] = [selected[q] for q in qids]
    return qids, [questions[q].get("category", "gsm") for q in qids], rows


def cdf_counts(times, grid):
    return np.searchsorted(np.sort(times), grid, side="right")


def intervals(x, labels):
    result = []
    for i, label in enumerate(labels):
        if not result or result[-1]["state"] != label:
            if result:
                result[-1]["upper_ms"] = float(x[i])
            result.append({"lower_ms": float(x[i]), "upper_ms": None, "state": str(label)})
    return result


def crossings(grid, diff):
    # Bracket every change of strict leader at the last old-leader observation
    # and the first new-leader observation; ties can occupy an intervening plateau.
    nonzero = np.flatnonzero(diff)
    output = []
    for i, j in zip(nonzero, nonzero[1:]):
        if np.sign(diff[i]) == np.sign(diff[j]):
            continue
        output.append({"from": "network" if diff[i] > 0 else "large",
                       "to": "large" if diff[j] < 0 else "network",
                       "last_old_lead_ms": float(grid[i]), "new_lead_ms": float(grid[j]),
                       "tie_first_ms": float(grid[i+1]) if j > i+1 else None})
    return output


def simultaneous_width(large, network, grid, strata, empirical):
    """Paired stratified bootstrap maximum deviation across every ECDF jump."""
    n = len(large)
    rng = np.random.default_rng(SEED)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == key) for key in np.unique(strata)]
    observed_counts = np.rint(n * empirical).astype(int)
    errors = np.empty(BOOT, dtype=int)
    for b in range(BOOT):
        sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        counts = cdf_counts(network[sample], grid) - cdf_counts(large[sample], grid)
        errors[b] = np.max(np.abs(counts - observed_counts))
    return int(np.quantile(errors, .95, method="higher")) / n


def switch_summary(grid, diff):
    turns = crossings(grid, diff)
    last = next((c for c in reversed(turns) if c["from"] == "network"), None)
    return {"empirical_sign_intervals": intervals(grid, np.where(diff > 0, "network", np.where(diff < 0, "large", "tie"))),
            "crossings": turns, "last_network_to_large": last}


def fit(dataset):
    qids, subject, rows = training_data(dataset)
    n = len(qids)
    errors = np.column_stack([[not r["is_correct"] for r in rows[m]] for m in NETWORK])
    large_correct = np.asarray([r["is_correct"] for r in rows["large"]], bool)
    error_rates = errors.mean(axis=0)
    pair_columns = list(itertools.combinations(range(3), 2))
    pairs = {(NETWORK[i], NETWORK[j]): float(np.mean(errors[:, i] & errors[:, j])) for i, j in pair_columns}
    pair_sum = sum(pairs.values())
    triple = float(np.mean(errors.all(axis=1)))
    products = sum(error_rates[i] * error_rates[j] for i, j in pair_columns)
    scale = sum(np.sqrt(error_rates[i]*(1-error_rates[i])*error_rates[j]*(1-error_rates[j])) for i, j in pair_columns)
    weighted_rho = float((pair_sum - products) / scale) if scale > 0 else None
    majority_ok = errors.sum(axis=1) <= 1
    actual_vote_ok = []
    for i in range(n):
        votes = Counter(rows[m][i]["pred"] for m in NETWORK if rows[m][i]["pred"] is not None)
        answer = next((label for label, count in votes.items() if count >= 2), None)
        actual_vote_ok.append(answer == rows["large"][i]["gold"])
    assert np.array_equal(majority_ok, actual_vote_ok)
    assert abs(majority_ok.mean() - (1-pair_sum+2*triple)) < 1e-12

    latency = {m: np.asarray([r["latency_ms"] for r in run]) for m, run in rows.items()}
    cost = {m: np.mean([r["request_bytes"] + r["response_bytes"] for r in run]) for m, run in rows.items()}
    net_latency = np.maximum.reduce([latency[m] for m in NETWORK]) + COMM_MS
    large_latency = latency["large"]
    z_net = np.where(actual_vote_ok, net_latency, np.inf)
    z_large = np.where(large_correct, large_latency, np.inf)
    # All event times of the two correct-response subdistributions plus zero.
    grid = np.unique(np.r_[0., z_net[majority_ok], z_large[large_correct]])
    large_count = cdf_counts(z_large, grid)
    net_count = cdf_counts(z_net, grid)
    joint_terms = []
    cells = []
    successful_cdfs = []
    for state in itertools.product([0, 1], repeat=3):
        mask = np.all(errors == state, axis=1)
        pattern = "".join(str(x) for x in state)
        times = np.sort(net_latency[mask])
        good = sum(state) <= 1
        cells.append({"error_bits": pattern, "count": int(mask.sum()), "probability": float(mask.mean()),
                      "strict_majority_correct": good, "sorted_conditional_latency_ms": times.tolist()})
        if good and len(times):
            c = cdf_counts(times, grid)
            joint_terms.append(c)
            successful_cdfs.append(c / len(times))
    mixture_counts = np.sum(joint_terms, axis=0)
    if not np.array_equal(mixture_counts, net_count):
        raise AssertionError("Stratum mixture and direct same-question strict-majority replay disagree")
    fmin = np.min(successful_cdfs, axis=0)
    lower = fmin * (1-pair_sum+2*triple)
    diff = net_count - large_count
    empirical = diff / n
    delta_cost = sum(cost[m] for m in NETWORK) - cost["large"]
    width = simultaneous_width(z_large, z_net, grid, subject, empirical)
    decision = np.where(empirical > width, "network", np.where(empirical < -width, "large", "unresolved"))
    assert np.all(lower <= net_count / n + 1e-12)
    details = []
    for i, d in enumerate(grid):
        rhs = large_count[i] / n
        rho_cut = float((1-products+2*triple-rhs/fmin[i])/scale) if fmin[i] > 0 and scale > 0 else None
        is_sufficient = lower[i] > rhs + 1e-12
        if is_sufficient and diff[i] <= 0:
            raise AssertionError("Sufficient condition implied a false win")
        details.append({"deadline_ms": float(d), "network_accuracy": net_count[i]/n, "large_accuracy": rhs,
                        "delta": empirical[i], "bound_low": max(-1.,empirical[i]-width),
                        "bound_high": min(1.,empirical[i]+width), "min_conditional_cdf": fmin[i],
                        "network_lower_bound": lower[i], "sufficient_win": is_sufficient,
                        "rho_threshold": rho_cut,
                        "utility_break_even_lambda_per_kib": empirical[i]*1024/delta_cost if delta_cost else None})

    # An independent, predeclared choice rule for the single-model comparator.
    ranked = sorted(SMALL, key=lambda m: (-sum(r["is_correct"] for r in rows[m]), float(latency[m].mean()), m))
    best = ranked[0]
    z_best = np.where([r["is_correct"] for r in rows[best]], latency[best], np.inf)
    single_grid = np.unique(np.r_[0., z_best[np.isfinite(z_best)], z_large[large_correct]])
    single_diff = cdf_counts(z_best, single_grid) - cdf_counts(z_large, single_grid)
    switches = switch_summary(grid, diff)
    labels = intervals(grid, decision)
    if switches["last_network_to_large"]:
        switch = switches["last_network_to_large"]["new_lead_ms"]
        switches["uncertainty_component_at_last_crossing"] = next((r for r in labels if r["state"] == "unresolved"
            and r["lower_ms"] <= switch and (r["upper_ms"] is None or switch < r["upper_ms"])), None)
    else:
        switches["uncertainty_component_at_last_crossing"] = None

    return {
        "n": n, "split": "train", "n_strata": len(set(subject)), "network": list(NETWORK), "communication_ms": COMM_MS,
        "network_correct": int(majority_ok.sum()), "large_correct": int(large_correct.sum()),
        "network_mean_bytes": sum(cost[m] for m in NETWORK), "large_mean_bytes": cost["large"],
        "both_feasible_mean_budget_bytes": max(sum(cost[m] for m in NETWORK), cost["large"]),
        "r_i": dict(zip(NETWORK, error_rates)), "joint_pair_error": {"|".join(k):v for k,v in pairs.items()},
        "joint_triple_error": triple, "weighted_pair_error_rho": weighted_rho,
        "joint_error_cells": cells, "large_correct_sorted_latency_ms": np.sort(large_latency[large_correct]).tolist(),
        "large_incorrect_sorted_latency_ms": np.sort(large_latency[~large_correct]).tolist(),
        "bootstrap": {"B":BOOT,"seed":SEED,"simultaneous_halfwidth":width,
                      "stratification":"training subject" if dataset=="mmlu1000" else "paired questions"},
        "inference_sign_intervals": labels, "sufficient_win_intervals": intervals(grid, np.where(lower > large_count/n+1e-12, "sufficient", "uncertified")),
        **switches, "prediction_curve":details,
        "train_best_single": {"model":best, "correct":int(np.isfinite(z_best).sum()), "mean_bytes":cost[best],
            "all_train_accuracy":{m: sum(r["is_correct"] for r in rows[m])/n for m in SMALL},
            "comparison_to_large":switch_summary(single_grid,single_diff)},
        "checks": {"mixture_direct_count_disagreements":int(np.count_nonzero(mixture_counts!=net_count)),
                   "deadline_knots":len(grid), "false_sufficient_wins":0},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "results" / "phase4" / "theory.json")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dp = check_stopping_dp()
    if dp["max_absolute_query_value_error"] or dp["analytic_policy_mismatches"]:
        raise AssertionError("One-step Bellman verification failed")
    data = {"method":"Training-only static strict majority on the first three registered small models; waits for all",
            "interval_convention":"[lower_ms, upper_ms), null upper endpoint means all larger finite D",
            "theorem1":{"expert_q":.85,"query_penalty":.05,"latency_pmf_ms":{t:float(p) for t,p in DELAYS},
                        "dp_check":dp},
            "datasets":{key:fit(key) for key in ("mmlu1000","gsm500")}}
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item())+"\n")
    for name,d in data["datasets"].items():
        print(name,d["n"],d["network_correct"],d["large_correct"],d["last_network_to_large"],
              d["uncertainty_component_at_last_crossing"],d["both_feasible_mean_budget_bytes"])


if __name__=="__main__":
    main()
