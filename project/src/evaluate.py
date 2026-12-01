"""Train finite-horizon fitted Q iteration and evaluate policies on paired MCQ traces."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge


THRESHOLDS = (0, .5, .6, .7, .8, .9, .95, 1.01)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load(data_path, trace_paths):
    questions = {}
    splits = {name: [] for name in ("train", "val", "test")}
    for item in read_rows(data_path):
        qid = str(item["qid"])
        if qid in questions:
            raise ValueError(f"Duplicate question {qid}")
        questions[qid] = item
        splits[item["split"]].append(qid)
    if not all(splits.values()):
        raise ValueError("Each of train, val and test must contain at least one question")

    trace = {qid: {} for qid in questions}
    models = []
    for path in trace_paths:
        for row in read_rows(path):
            qid, model = str(row["qid"]), row["model"]
            if qid not in questions:
                continue
            if model in trace[qid]:
                raise ValueError(f"Duplicate trace for {qid}, {model}")
            if model not in models:
                models.append(model)
            trace[qid][model] = row
    if not models:
        raise ValueError("No traces matched the dataset")
    for qid, rows in trace.items():
        if set(rows) != set(models):
            raise ValueError(f"{qid} lacks traces for {set(models) - set(rows)}")
        first = rows[models[0]]
        labels = set(first["choice_probs"])
        gold = questions[qid].get("gold", first["gold"])
        for model, row in rows.items():
            for field in ("question", "options"):
                if field in questions[qid] and field in row and questions[qid][field] != row[field]:
                    raise ValueError(f"Trace {field} mismatches dataset for {qid}, {model}")
            p = np.asarray(list(row["choice_probs"].values()), dtype=float)
            if (len(labels) < 2 or set(row["choice_probs"]) != labels or gold not in labels or row["gold"] != gold
                    or row["pred"] not in labels or not np.isfinite(p).all()
                    or np.any(p < 0) or not np.isclose(p.sum(), 1, atol=1e-4)):
                raise ValueError(f"Inconsistent labels or probabilities for {qid}, {model}")
            mass = row.get("valid_option_mass")
            if mass is not None and (not np.isfinite(mass) or not 0 <= mass <= 1 + 1e-6):
                raise ValueError(f"Invalid exact valid_option_mass for {qid}, {model}: {mass}")
            if mass is not None and "choice_mass" in row:
                measured = row["choice_mass"]
                if (set(measured) != labels or not np.isclose(sum(measured.values()), mass, rtol=1e-6, atol=1e-15)
                        or any(v < 0 for v in measured.values())
                        or not all(np.isclose(measured[k], mass * row["choice_probs"][k],
                                              rtol=1e-6, atol=1e-15) for k in labels)):
                    raise ValueError(f"Inconsistent exact option masses for {qid}, {model}")
            for key in ("latency_ms", "request_bytes", "response_bytes", "prompt_tokens", "output_tokens"):
                if not np.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f"Invalid {key} for {qid}, {model}")
    return questions, splits, trace, models


def tempered(row, temperature):
    scores = np.array([row["choice_probs"][k] for k in sorted(row["choice_probs"])])
    logits = np.log(np.maximum(scores, 1e-12)) / temperature
    weights = np.exp(logits - max(logits))
    return weights / weights.sum()


def fit_temperatures(trace, train, models):
    estimates = {}
    for model in models:
        rows = [trace[q][model] for q in train]
        gold_indices = [sorted(row["choice_probs"]).index(row["gold"]) for row in rows]
        def loss(t):
            return -sum(np.log(tempered(row, t)[index]) for row, index in zip(rows, gold_indices))
        estimates[model] = min((1.0, 0.5, 0.7, 1.4, 2.0, 3.0, 5.0), key=loss)
    return estimates


@dataclass
class Observation:
    answer: str
    majority: str
    features: list
    confidence: float = 0.0


def mass_features(row):
    # Legacy top-20 traces give only a lower bound. Never substitute the sum of
    # their visible letter mass for a full-vocabulary mass.
    exact = row.get("valid_option_mass")
    if exact is None:
        return (0.0, 0.0, 0.0)
    mass = min(float(exact), 1.0)
    interior = min(max(mass, 1e-7), 1 - 1e-7)
    # Keep variation near 0 and 1 visible to regularized linear predictors.
    return mass, float(np.log(interior / (1 - interior)) / 10), 1.0


def single_stop_features(row, probabilities):
    mass, log_odds, present = mass_features(row)
    labels = sorted(row["choice_probs"])
    chosen = probabilities[labels.index(row["pred"])]
    ranked = np.sort(probabilities)
    entropy = -np.dot(probabilities, np.log(np.maximum(probabilities, 1e-12))) / np.log(len(labels))
    return [chosen, ranked[-1] - ranked[-2], entropy, mass, log_odds, chosen * mass, present]


def single_stop_confidences(trace, train, pool, temperatures):
    """Fit each model's answer-correctness probability on exact-mass training rows only."""
    result = {}
    for m in pool:
        qids = list(trace)
        x = np.asarray([single_stop_features(trace[q][m], tempered(trace[q][m], temperatures[m]))
                        for q in qids])
        probabilities = x[:, 0].copy()
        exact_train = [i for i, q in enumerate(qids) if q in train and x[i, -1]]
        if exact_train:
            y = [int(trace[qids[i]][m]["pred"] == trace[qids[i]][m]["gold"]) for i in exact_train]
            valid = x[:, -1] == 1
            if len(set(y)) == 1:
                probabilities[valid] = (sum(y) + 1) / (len(y) + 2)
            else:
                calibrator = LogisticRegression(C=1.0, max_iter=300).fit(x[exact_train], y)
                probabilities[valid] = calibrator.predict_proba(x[valid])[:, 1]
        result.update({(q, m): float(p) for q, p in zip(qids, probabilities)})
    return result


def candidate_features(rows, selected, pool, temperatures, use_mass):
    """One row per candidate. Unqueried models contribute zeros and a missing flag."""
    labels = sorted(rows[selected[0]]["choice_probs"])
    scores = {m: tempered(rows[m], temperatures[m]) for m in selected}
    votes = {m: np.asarray([rows[m]["pred"] == label for label in labels], dtype=float)
             for m in selected}
    all_scores = np.stack(list(scores.values()))
    mean_score = all_scores.mean(axis=0)
    vote_share = np.stack(list(votes.values())).mean(axis=0)
    columns = [mean_score, all_scores.max(axis=0), all_scores.min(axis=0), vote_share,
               np.full(len(labels), len(selected))]
    zeros = np.zeros(len(labels))
    for m in pool:
        if m in scores:
            p = scores[m]
            columns.extend([p, p - max(p), votes[m], np.ones(len(labels))])
        else:
            columns.extend([zeros, zeros, zeros, zeros])
        if use_mass:
            mass, log_odds, known = mass_features(rows[m]) if m in scores else (0.0, 0.0, 0.0)
            columns.extend([np.full(len(labels), mass), np.full(len(labels), log_odds), np.full(len(labels), known),
                            scores.get(m, zeros) * mass])
    return labels, np.column_stack(columns), mean_score, vote_share


def prepare_observations(trace, splits, pool, temperatures):
    members = {mask: [m for i, m in enumerate(pool) if mask & (1 << i)]
               for mask in range(1, 1 << len(pool))}
    use_mass = any(trace[q][m].get("valid_option_mass") is not None for q in splits["train"] for m in pool)
    single_stop = single_stop_confidences(trace, set(splits["train"]), pool, temperatures)
    # Each training target states whether this particular candidate is the gold
    # choice. Model identity allows disagreements to be resolved asymmetrically.
    training_x, training_y = [], []
    for q in splits["train"]:
        for selected in members.values():
            if len(selected) == 1:
                continue
            labels, x, _, _ = candidate_features(trace[q], selected, pool, temperatures, use_mass)
            gold = trace[q][selected[0]]["gold"]
            training_x.append(x)
            training_y.extend(int(label == gold) for label in labels)
    combiner = None
    if training_x:
        combiner = LogisticRegression(C=1.0, max_iter=300).fit(np.vstack(training_x), training_y)

    observations = {}
    for q, rows in trace.items():
        for mask, selected in members.items():
            labels, x, mean_score, vote_share = candidate_features(rows, selected, pool, temperatures, use_mass)
            if len(selected) == 1:
                choice = labels.index(rows[selected[0]]["pred"])
                probabilities = mean_score
            else:
                # Candidate-level correctness probabilities need not sum to one.
                # Use the learned scores to rank answers; retain their raw top
                # probability as the estimated STOP reward.
                probabilities = combiner.predict_proba(x)[:, 1]
                choice = int(np.argmax(probabilities))
            confidence = (single_stop[q, selected[0]] if len(selected) == 1 else float(probabilities[choice]))
            normalized = probabilities / probabilities.sum()
            ranks = np.argsort(-normalized, kind="stable")
            entropy = -np.dot(normalized, np.log(np.maximum(normalized, 1e-12))) / np.log(len(labels))
            majority = max(range(len(labels)), key=lambda j: (vote_share[j], mean_score[j]))
            features = [normalized[choice], normalized[ranks[0]] - normalized[ranks[1]],
                        vote_share[choice], entropy, len(selected)]
            if use_mass:
                for model in selected:  # The regression is specific to this subset.
                    features.extend(mass_features(rows[model]))
            observations[q, mask] = Observation(labels[choice], labels[majority], features, confidence)
    return observations


def nbytes(row):
    return row["request_bytes"] + row["response_bytes"]


def default_deadlines(trace, train, pool, parallel_comm, large_model):
    singles = [trace[q][m]["latency_ms"] for q in train for m in pool]
    totals = [sum(trace[q][m]["latency_ms"] for m in pool) for q in train]
    values = [*np.quantile(singles, [0.25, 0.75]), *np.quantile(totals, [0.5, 0.9])]
    parallel = [max(trace[q][m]["latency_ms"] for m in pool) + parallel_comm for q in train]
    values.append(np.median(parallel))
    if large_model is not None:
        large = [trace[q][large_model]["latency_ms"] for q in train]
        values.extend(np.quantile(large, [0.5, 0.9]))
    return sorted(set(max(0.001, float(round(v, 3))) for v in values))


class FittedQ:
    """One ridge regressor per subset and next action, fitted backwards with gamma=1."""

    def __init__(self, pool, observations, questions, deadlines):
        self.pool = pool
        self.obs = observations
        self.questions = questions
        self.scale = max(float(np.median(deadlines)), 1)
        self.weights = {}

    def features(self, q, mask, remaining, deadline):
        question = self.questions[q]
        text = str(question.get("question", question.get("prompt", "")))
        features = [remaining / self.scale, remaining / deadline, deadline / self.scale,
                    np.log1p(len(text)) / 10]
        if mask:
            obs = self.obs[q, mask]
            features.extend([*obs.features, obs.confidence])
        return features

    def fit(self, train, trace, deadlines, penalty):
        full = (1 << len(self.pool)) - 1
        grid = [(q, d) for q in train for d in deadlines]
        values = {}
        for mask in reversed(range(full + 1)):
            selected = [m for i, m in enumerate(self.pool) if mask & (1 << i)]
            elapsed = np.asarray([sum(trace[q][m]["latency_ms"] for m in selected)
                                  for q, _ in grid])
            left = np.asarray([d for _, d in grid]) - elapsed
            active = left >= 0
            stop = [self.obs[q, mask].confidence if mask else 0 for q, _ in grid]
            best = np.array(stop, dtype=float) if mask else np.full(len(grid), -np.inf)
            if active.any():
                x = np.asarray([self.features(q, mask, r, d)
                                for (q, d), r, ok in zip(grid, left, active) if ok])
                for i, model in enumerate(self.pool):
                    bit = 1 << i
                    if mask & bit:
                        continue
                    cost = np.asarray([nbytes(trace[q][model]) / 1024 for q, _ in grid])
                    # Next value is already zero for a query missing the deadline.
                    y = values[mask | bit] - penalty * cost
                    reg = Ridge(alpha=2.0).fit(x, y[active])
                    self.weights[mask, i] = (reg.coef_, float(reg.intercept_))
                    estimate = np.minimum(1.0, reg.predict(x))
                    best[active] = np.maximum(best[active], estimate)
            values[mask] = np.where(active, best, 0)

    def action(self, q, mask, remaining, deadline):
        best = self.obs[q, mask].confidence if mask else -np.inf
        selected = None
        features = self.features(q, mask, remaining, deadline)
        for i, model in enumerate(self.pool):
            if (mask, i) not in self.weights:
                continue
            w, bias = self.weights[mask, i]
            value = min(1.0, np.dot(w, features) + bias)
            if value > best:
                selected, best = model, value
        return selected


def greedy_statistics(trace, train, pool):
    mean_accuracy = {m: float(np.mean([trace[q][m]["pred"] == trace[q][m]["gold"] for q in train]))
                     for m in pool}
    median_ms = {m: float(np.median([trace[q][m]["latency_ms"] for q in train])) for m in pool}
    ranked = sorted(pool, key=lambda m: (-mean_accuracy[m], median_ms[m], m))
    return ranked, median_ms, mean_accuracy


def rollout(q, trace, pool, observations, order, kind, setting, deadline, comm, policy, greed=None):
    rows = trace[q]
    actions = []
    elapsed = 0.0
    mask = 0
    answer = None
    first = None
    if kind == "parallel_vote":
        actions = list(order)
        elapsed = max(rows[m]["latency_ms"] for m in actions) + comm
        if elapsed <= deadline:
            answer = observations[q, (1 << len(pool)) - 1].majority
    else:
        while True:
            if kind == "single":
                model = setting if not actions else None
            elif kind == "fqi":
                model = policy.action(q, mask, deadline - elapsed, deadline)
            elif kind == "accuracy_greedy":
                ranked, median_ms = greed
                if mask and observations[q, mask].confidence >= setting:
                    break
                affordable = (m for m in ranked if m not in actions and median_ms[m] <= deadline - elapsed)
                # With no prior answer every method must dispatch one query.
                model = next(affordable, None if actions else min(ranked, key=median_ms.get))
            elif len(actions) == len(order):
                model = None
            elif kind == "cascade" and mask and observations[q, mask].confidence >= setting:
                model = None
            else:
                model = order[len(actions)]
            if model is None:
                break
            actions.append(model)
            elapsed += rows[model]["latency_ms"]
            if elapsed > deadline:
                answer = None
                break
            if len(actions) == 1:
                first = rows[model]["pred"]
            if kind == "single":
                answer = first
                break
            mask |= 1 << pool.index(model)
            obs = observations[q, mask]
            answer = obs.majority if kind == "serial_vote" else obs.answer
    gold = rows[pool[0]]["gold"]  # Scoring only, after all actions have been chosen.
    return dict(qid=q, actions=actions, on_time=answer is not None, correct=answer == gold,
                prediction=answer, first_answer=first, gold=gold, latency_ms=min(elapsed, deadline),
                issued_latency_ms=elapsed, bytes=sum(nbytes(rows[m]) for m in actions),
                prompt_tokens=sum(rows[m]["prompt_tokens"] for m in actions),
                output_tokens=sum(rows[m]["output_tokens"] for m in actions))


def summarize(records, penalty):
    n = len(records)
    correct = sum(r["correct"] for r in records)
    on_time = sum(r["on_time"] for r in records)
    averages = {key: sum(r[key] for r in records) / n for key in
                ("latency_ms", "issued_latency_ms", "bytes", "prompt_tokens", "output_tokens")}
    fixes = sum(r["first_answer"] is not None and r["first_answer"] != r["gold"] and r["correct"]
                for r in records)
    losses = sum(r["first_answer"] == r["gold"] and not r["correct"] for r in records)
    return dict(n=n, correct_on_time=correct, effective_accuracy=correct / n, timeouts=n - on_time,
                mean_queries=sum(len(r["actions"]) for r in records) / n,
                **{"mean_" + k: v for k, v in averages.items()},
                utility=correct / n - penalty * averages["bytes"] / 1024,
                multi_query_count=sum(len(r["actions"]) > 1 for r in records),
                first_wrong_to_on_time_correct=fixes, first_correct_to_wrong_or_timeout=losses)


def evaluate(args):
    questions, splits, trace, models = load(args.data, args.traces)
    if args.large_model is not None and args.large_model not in models:
        raise ValueError(f"--large-model must match a trace model, available: {models}")
    pool = [m for m in models if m != args.large_model]
    if not pool:
        raise ValueError("At least one model must be available to the router")
    train = splits["train"]
    comm, penalty = args.comm_ms, args.lambda_per_kib
    deadlines = sorted(set(args.deadlines_ms or default_deadlines(trace, train, pool, comm, args.large_model)))
    if not all(np.isfinite([*deadlines, comm, penalty])) or min(deadlines) <= 0 or min(comm, penalty) < 0:
        raise ValueError("Deadlines must be positive and communication and penalty nonnegative")
    temperatures = fit_temperatures(trace, train, pool)
    obs = prepare_observations(trace, splits, pool, temperatures)
    order = sorted(pool, key=lambda m: np.mean([trace[q][m]["latency_ms"] for q in train]))
    ranked, median_ms, train_accuracy = greedy_statistics(trace, train, pool)
    fqi = FittedQ(pool, obs, questions, deadlines)
    fqi.fit(train, trace, deadlines, penalty)
    result = dict(splits=splits, models=models, small_models=pool, large_model=args.large_model,
                  deadlines_ms=deadlines, comm_ms=comm, lambda_per_kib=penalty,
                  trained_temperatures=temperatures, training_latency_order=order,
                  training_accuracy_order=ranked, training_accuracy=train_accuracy, training_median_ms=median_ms,
                  protocol=dict(
                      costs="All issued calls incur full token and byte counts even if late. Serial voting dispatches the next model only after the previous one returns on time.",
                      latency="Single and serial model calls use their measured local latency. Completed serial votes take sum(L). Waiting stops at D; issued_latency_ms includes service after timeout.",
                      parallel_vote="Ideal independent workers/links, all responses required, max model latency + one communication round.",
                      replay="Recorded per-question outcomes, fixed independent prompts, warm models, no model switching overhead.",
                      initial_state="Every method issues at least one query. FQI chooses its first model before observing any model outputs.",
                      aggregation="Each model uses train-only temperature scaling. Exact valid_option_mass enters the single-answer correctness calibrator, candidate-level multi-answer logistic ranker, and FQI. Legacy top-20 mass is not exact; singleton confidence then falls back to the temperature-scaled choice score.",
                      fqi="Backward fitted Q iteration on training questions, ridge per subset/action. Stop value uses train-calibrated aggregate confidence.",
                      selection="Maximum validation utility, ties resolved by fewer bytes then lower issued latency.",
                      uncertainty="Paired test counts describe this pilot; repeated deadlines reuse the same test questions."),
                  results=[])
    for d in deadlines:
        def replay(split, kind, param=None):
            return [rollout(q, trace, pool, obs, order, kind, param, d, comm, fqi, (ranked, median_ms))
                    for q in splits[split]]
        def select(kind, candidates):
            val = [(p, summarize(replay("val", kind, p), penalty)) for p in candidates]
            selected, metrics = max(val, key=lambda x: (x[1]["utility"], -x[1]["mean_bytes"],
                                                         -x[1]["mean_issued_latency_ms"]))
            return selected, metrics["utility"]
        single, single_val = select("single", pool)
        threshold, cascade_val = select("cascade", THRESHOLDS)
        greedy_threshold, greedy_val = select("accuracy_greedy", THRESHOLDS)
        cases = [(f"single/{m}", "single", m) for m in models] + [
            ("best_single_small", "single", single),
            ("fixed_threshold_cascade", "cascade", threshold),
            ("accuracy_only_greedy", "accuracy_greedy", greedy_threshold),
            ("serial_majority", "serial_vote", None), ("ideal_parallel_majority", "parallel_vote", None),
            ("fqi", "fqi", None)]
        metrics, scored = {}, {}
        for name, kind, setting in cases:
            records = replay("test", kind, setting)
            metrics[name] = summarize(records, penalty)
            scored[name] = records
        fqi_rows = scored["fqi"]
        comparisons = {}
        for name, rows in scored.items():
            comparisons[name] = {
                "fqi_only_correct": sum(a["correct"] and not b["correct"] for a, b in zip(fqi_rows, rows)),
                "baseline_only_correct": sum(b["correct"] and not a["correct"] for a, b in zip(fqi_rows, rows))}
        result["results"].append(dict(deadline_ms=d, best_single_small=single, cascade_threshold=threshold,
                                      greedy_threshold=greedy_threshold,
                                      validation_utility={"best_single_small": single_val,
                                                          "fixed_threshold_cascade": cascade_val,
                                                          "accuracy_only_greedy": greedy_val},
                                      metrics=metrics, paired_counts=comparisons, fqi_test_decisions=fqi_rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--traces", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comm-ms", type=float, default=0,
                        help="One extra communication round for ideal distributed parallel voting only")
    parser.add_argument("--lambda-per-kib", type=float, default=0)
    parser.add_argument("--deadlines-ms", type=float, nargs="+")
    parser.add_argument("--large-model", help="Exact model ID to reserve for the single-large baseline")
    args = parser.parse_args()
    result = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(result['splits']['test'])} test questions, {len(result['results'])} deadlines -> {args.out}")


if __name__ == "__main__":
    main()
