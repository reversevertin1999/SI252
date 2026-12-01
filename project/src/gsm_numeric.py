"""Numeric-answer observations for deadline-aware GSM8K trace replay."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from collect_traces import canonical_number, compact, final_number_span, numeric_token_fields
from evaluate import Observation

SMALL = ("qwen", "phi", "llama", "gemma", "mistral")
MODELS = (*SMALL, "large")
FORMAL_SCHEMA = "gsm-numeric-v3-strict-greedy"
# The generic rollout reserves None for a missed deadline. An in-time response
# with no numeric answer counts as incorrect and has zero stopping confidence.
UNPARSED = "<unparsed>"


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_pilot_costs(data, trace_dir, model_dir, output):
    """Encode the GSM20 pilot's real outputs under the GSM500 response protocol."""
    from transformers import AutoTokenizer
    qids = set(read_questions(data))
    artifact = {"protocol": "gsm-six-field-response-v1", "data_sha256": file_sha256(data), "models": {}}
    for m in MODELS:
        path = trace_dir / (m + ".jsonl")
        provenance = json.loads((model_dir / m / "source.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(model_dir / m, local_files_only=True)
        results = {}
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                if r["model"] != provenance["repo"] or r["qid"] in results:
                    raise ValueError(f"Wrong pilot tokenizer or duplicate question for {m}")
                fields = numeric_token_fields(tokenizer, r["response_text"], r["generated_token_ids"],
                                             r["generated_token_logprobs"], r["finish_reason"] == "max_new_tokens")
                payload = {k:r[k] for k in ("response_text", "mean_token_logprob", "output_tokens", "finish_reason")}
                payload.update(answer_mean_logprob=fields["answer_mean_logprob"],
                               answer_token_count=fields["answer_token_count"])
                results[r["qid"]] = {"original_response_bytes":r["response_bytes"],
                    "six_field_response_bytes":len(compact(payload).encode("utf-8")),
                    "pred":fields["pred"], "answer_mean_logprob":fields["answer_mean_logprob"],
                    "answer_token_count":fields["answer_token_count"]}
        if set(results) != qids:
            raise ValueError(f"Incomplete timing pilot for {m}")
        artifact["models"][m] = {"repo":r["model"], "revision":provenance["revision"],
                                 "trace_sha256":file_sha256(path), "questions":results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def apply_pilot_costs(path, data, folder, trace):
    artifact = json.loads(path.read_text())
    if artifact["protocol"] != "gsm-six-field-response-v1" or artifact["data_sha256"] != file_sha256(data):
        raise ValueError("Frozen pilot costs use a different question set or response protocol")
    delta = {}
    for m in MODELS:
        model = artifact["models"][m]
        if model["trace_sha256"] != file_sha256(folder/(m+".jsonl")) or set(model["questions"]) != set(trace):
            raise ValueError(f"Frozen pilot costs do not match the current {m} timing trace")
        differences = []
        for q in trace:
            old, corrected = trace[q][m], model["questions"][q]
            if old["response_bytes"] != corrected["original_response_bytes"]:
                raise ValueError(f"Mismatched raw response size for {m}/{q}")
            new = corrected["six_field_response_bytes"]
            differences.append(new-old["response_bytes"])
            old.update(response_bytes=new, pred=corrected["pred"] if corrected["pred"] is not None else UNPARSED,
                       answer_lp=corrected["answer_mean_logprob"], answer_tokens=corrected["answer_token_count"])
        delta[m] = sum(differences)/len(differences)
    return delta


def read_questions(path):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    questions = {row["qid"]: row for row in rows}
    if len(questions) != len(rows) or not rows:
        raise ValueError("Empty or repeated GSM8K question IDs")
    if len({" ".join(r["question"].casefold().split()) for r in rows}) != len(rows):
        raise ValueError("Repeated GSM8K question text")
    return questions


def read_formal_run(path, data_hash, warmup_hash, reference, count):
    stats = json.loads(path.read_text())
    signature = stats["collection_signature"]
    source = signature["model_source"]
    config = stats["decoding"]
    expected_id = hashlib.sha256(compact(signature).encode("utf-8")).hexdigest()
    if (signature["schema_version"] != FORMAL_SCHEMA or stats["schema_version"] != FORMAL_SCHEMA
        or signature["data_sha256"] != data_hash or signature["warmup_sha256"] != warmup_hash
        or signature["rows"] != count or stats["questions"] != count or stats["collection_id"] != expected_id
        or source["repo"] != reference["repo"] or source["revision"] != reference["revision"]
        or stats["model"] != source["repo"] or stats["resolved_commit"] != source["revision"]
        or config["do_sample"] is not False or config["use_model_defaults"] is not False or config["num_beams"] != 1):
        raise ValueError(f"Inconsistent formal model, data or decoding signature in {path}")
    return {"collection_id":expected_id, "repo":source["repo"], "revision":source["revision"],
            "stats_sha256":file_sha256(path), "segments":[s["id"] for s in stats["segments"]]}


def load_traces(questions, folder, require_answer_scores, expected_runs=None):
    trace = {q: {} for q in questions}
    names = {}
    for alias in MODELS:
        path = Path(folder) / f"{alias}.jsonl"
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                q = row["qid"]
                if q not in questions or alias in trace[q] or row["task"] != "gsm8k":
                    raise ValueError(f"Unexpected or repeated GSM row {q}/{alias}")
                if names.setdefault(alias, row["model"]) != row["model"]:
                    raise ValueError(f"Mixed model IDs in {path}")
                gold = canonical_number(questions[q]["gold"])
                number = canonical_number(row["pred"]) if row["pred"] is not None else None
                if (gold is None or canonical_number(row["gold"]) != gold or
                    row["question"] != questions[q]["question"] or row["parse_valid"] != (number is not None)
                    or row["is_correct"] != (number == gold)):
                    raise ValueError(f"Inconsistent question, answer or label for {q}/{alias}")
                if row["finish_reason"] not in ("eos", "max_new_tokens"):
                    raise ValueError(f"Unknown stopping reason for {q}/{alias}")
                if require_answer_scores:
                    fields = ("response_text", "mean_token_logprob", "answer_mean_logprob",
                              "answer_token_count", "output_tokens", "finish_reason")
                    payload = {key:row[key] for key in fields}
                    if (row.get("schema_version") != FORMAL_SCHEMA
                        or row.get("greedy_argmax_verified") is not True
                        or row["response_bytes"] != len(compact(payload).encode("utf-8"))
                        or row["generated_text_bytes"] != len(row["response_text"].encode("utf-8"))
                        or row["truncated"] != (row["finish_reason"] == "max_new_tokens")):
                        raise ValueError(f"Inconsistent GSM500 response protocol for {q}/{alias}")
                    if (expected_runs is None or row["collection_id"] != expected_runs[alias]["collection_id"]
                        or row["model"] != expected_runs[alias]["repo"] or row["segment_id"] not in expected_runs[alias]["segments"]):
                        raise ValueError(f"Wrong collection or run segment for {q}/{alias}")
                    span, method = final_number_span(row["response_text"], truncated=row["truncated"])
                    archived_span = tuple(row["answer_char_span"]) if row["answer_char_span"] is not None else None
                    expected_number = canonical_number(row["response_text"][slice(*span)]) if span is not None else None
                    if archived_span != span or row["answer_parse_method"] != method or number != expected_number:
                        raise ValueError(f"Final numeric span does not match prediction for {q}/{alias}")
                scores = np.asarray(row["generated_token_logprobs"], dtype=float)
                if (not scores.size or scores.size != row["output_tokens"] or scores.size != len(row["generated_token_ids"]) or not np.isfinite(scores).all()
                    or not np.isclose(scores.mean(), row["mean_token_logprob"], atol=1e-6)):
                    raise ValueError(f"Inconsistent generated log probabilities for {q}/{alias}")
                answer_lp = row.get("answer_mean_logprob")
                indices = row.get("answer_token_indices", [])
                if answer_lp is not None and (not indices or indices != sorted(set(indices)) or number is None or min(indices) < 0
                    or max(indices) >= scores.size or not np.isclose(answer_lp, scores[indices].mean(), atol=1e-6)):
                    raise ValueError(f"Inconsistent final-number log probabilities for {q}/{alias}")
                if row.get("answer_token_count", 0) != len(indices) or (indices and answer_lp is None):
                    raise ValueError(f"Inconsistent final-number token count for {q}/{alias}")
                if require_answer_scores and ((row["answer_logprob_sum"] is None) != (not indices)
                    or (indices and not np.isclose(row["answer_logprob_sum"], scores[indices].sum(), atol=1e-6))):
                    raise ValueError(f"Inconsistent final-number log probability sum for {q}/{alias}")
                costs = {k: row[k] for k in ("latency_ms", "request_bytes", "response_bytes",
                                             "output_tokens", "prompt_tokens")}
                if any(not np.isfinite(v) or v < 0 for v in costs.values()):
                    raise ValueError(f"Invalid measurement for {q}/{alias}")
                trace[q][alias] = {**costs, "gold": gold, "pred": number if number is not None else UNPARSED,
                                   "mean_lp": row["mean_token_logprob"], "answer_lp": answer_lp,
                                   "answer_tokens": len(indices), "truncated": row["finish_reason"] == "max_new_tokens"}
    if len(set(names.values())) != len(MODELS) or any(set(rows) != set(MODELS) for rows in trace.values()):
        raise ValueError("GSM8K requires exactly one observation per question and each of six distinct models")
    return trace, names


def single_features(row):
    # Log confidence of a whole generated solution and of the final numeric span.
    # A missing span score has a separate indicator; an observed logprob of zero is valid.
    return [max(-12., row["mean_lp"]), max(-12., row["answer_lp"] or 0.),
            float(row["answer_lp"] is not None), np.log1p(row["output_tokens"]) / 6,
            np.log1p(row["answer_tokens"]) / 3, float(row["truncated"])]


def fit_probability(features, targets, weights=None):
    if len(set(targets)) < 2:
        return (sum(targets) + 1) / (len(targets) + 2)
    return LogisticRegression(C=1.0, max_iter=400).fit(features, targets, sample_weight=weights)


def predict_probability(fit, features):
    if isinstance(fit, float):
        return np.full(len(features), fit)
    return fit.predict_proba(features)[:, 1]


def single_probabilities(trace, training, pool):
    scores = {}
    for m in pool:
        usable = [q for q in training if trace[q][m]["pred"] != UNPARSED]
        fit = fit_probability([single_features(trace[q][m]) for q in usable],
                              [int(trace[q][m]["pred"] == trace[q][m]["gold"]) for q in usable])
        qids = [q for q in trace if trace[q][m]["pred"] != UNPARSED]
        scores.update({(q, m): 0.0 for q in trace})
        if qids:
            probs = predict_probability(fit, [single_features(trace[q][m]) for q in qids])
            scores.update({(q, m): float(p) for q, p in zip(qids, probs)})
    return scores


def candidate_data(rows, models, probs, pool):
    candidates = sorted({rows[m]["pred"] for m in models} - {UNPARSED})
    votes = Counter(rows[m]["pred"] for m in models)
    features = []
    for number in candidates:
        supporters = [m for m in models if rows[m]["pred"] == number]
        other = [m for m in models if rows[m]["pred"] not in (number, UNPARSED)]
        columns = [len(supporters), len(supporters) / len(models), len(other), votes[UNPARSED],
                   len(candidates), np.mean([probs[m] for m in supporters]),
                   max(probs[m] for m in supporters), max((probs[m] for m in other), default=0.)]
        for m in pool:
            seen = m in models
            supports = m in supporters
            columns.extend([int(seen), int(supports), probs[m] if supports else 0.,
                            probs[m] if m in other else 0.])
        features.append(columns)
    return candidates, features


def observations(trace, train, pool=SMALL):
    """Fit on training qids, using only the members of the queried subset at inference."""
    scores = single_probabilities(trace, train, pool)
    members = {mask: [m for i, m in enumerate(pool) if mask & (1 << i)]
               for mask in range(1, 1 << len(pool))}
    x, y, weights = [], [], []
    cached = {}
    training = set(train)
    for q, rows in trace.items():
        for mask, selected in members.items():
            probs = {m: scores[q, m] for m in selected}
            numbers, feat = candidate_data(rows, selected, probs, pool)
            cached[q, mask] = numbers, feat
            if q in training and len(selected) > 1 and numbers:
                x.extend(feat)
                y.extend(int(value == rows[selected[0]]["gold"]) for value in numbers)
                # Each question/subset with candidates contributes equal weight.
                weights.extend([1 / len(numbers)] * len(numbers))
    fitter = fit_probability(x, y, weights)
    output = {}
    # Batch prediction across questions for each subset to keep replay on CPU.
    for mask, selected in members.items():
        multiple = len(selected) > 1
        if multiple:
            matrix = [v for q in trace for v in cached[q, mask][1]]
            prob = iter(predict_probability(fitter, matrix)) if matrix else iter(())
        for q, rows in trace.items():
            numbers, _ = cached[q, mask]
            votes = Counter(rows[m]["pred"] for m in selected)
            values = ([next(prob) for _ in numbers] if multiple else
                      [scores[q, selected[0]]] if numbers else [])
            if numbers:
                best = int(np.argmax(values))
                answer, confidence = numbers[best], float(values[best])
                # Tied vote counts use the highest single-model training-calibrated
                # confidence among supporters; numeric strings break a final tie.
                majority = max(numbers, key=lambda n: (votes[n], max(scores[q, m] for m in selected if rows[m]["pred"] == n)))
                second = sorted(values, reverse=True)[1] if len(values) > 1 else 0.
                margin = confidence - second
            else:
                answer, majority, confidence, margin = UNPARSED, UNPARSED, 0., 0.
            features = [confidence, margin, votes[answer] / len(selected) if numbers else 0.,
                        len(numbers) / len(selected), votes[UNPARSED] / len(selected)]
            for m in selected:
                features.extend([scores[q, m], *single_features(rows[m])])
            output[q, mask] = Observation(answer, majority, features, confidence)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze original GSM20 outputs under the six-field GSM500 byte protocol")
    parser.add_argument("--data", type=Path, default=Path("data/gsm20.jsonl"))
    parser.add_argument("--traces", type=Path, default=Path("traces/gsm20"))
    parser.add_argument("--model-dir", type=Path, default=Path(".models"))
    parser.add_argument("--out", type=Path, default=Path("data/gsm20_routing_costs.json"))
    args = parser.parse_args()
    freeze_pilot_costs(args.data, args.traces, args.model_dir, args.out)
