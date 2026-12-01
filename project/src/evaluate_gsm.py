"""Fit numeric GSM8K routing policies, with a primary holdout and five-fold out-of-fold evaluation."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import FittedQ, THRESHOLDS, greedy_statistics, nbytes, rollout, summarize
from gsm_numeric import (MODELS, SMALL, UNPARSED, apply_pilot_costs, file_sha256, load_traces,
                         observations, read_formal_run, read_questions)
from report_mmlu import paired, predefine_grid, write_csv

LAMBDAS = (0., .003, .01, .03, .1, .3)
METRICS = ("n", "correct_on_time", "effective_accuracy", "timeouts", "mean_queries", "mean_bytes",
           "mean_latency_ms", "mean_issued_latency_ms", "mean_prompt_tokens", "mean_output_tokens",
           "multi_query_count", "first_wrong_to_on_time_correct", "first_correct_to_wrong_or_timeout")


def selections(all_settings, stats, budget=None, penalty=0.):
    def utility(cfg):
        m = stats("val", cfg)
        return (m["effective_accuracy"] - penalty * m["mean_bytes"] / 1024,
                -m["mean_bytes"], -m["mean_issued_latency_ms"])
    affordable = [s for s in all_settings if budget is None or stats("val", s)["mean_bytes"] <= budget]
    if affordable:
        return max(affordable, key=utility)
    return max(all_settings, key=lambda s: (-stats("val", s)["mean_bytes"], *utility(s)))


def compare(records, baseline, indices):
    result = summarize(records, 0.)
    return {**{k: result[k] for k in METRICS},
            "on_time_unparsed": sum(r["on_time"] and r["prediction"] == UNPARSED for r in records),
            **paired(records, baseline, indices)}


def feasibility(row, budget, method_ok, large_ok, large_mean_bytes):
    row["test_budget_ok"] = row["mean_bytes"] <= budget
    row["large_test_budget_ok"] = large_mean_bytes <= budget
    row["val_budget_ok"], row["large_val_budget_ok"] = bool(method_ok), bool(large_ok)
    possible = (method_ok and row["test_budget_ok"], large_ok and row["large_test_budget_ok"])
    labels = {(True, True): "both", (True, False): "method_only", (False, True): "large_only", (False, False): "neither"}
    row["feasibility"] = labels[possible]
    delta = row["delta_correct_count"]
    row["observed_result"] = ("win" if delta > 0 else "loss" if delta < 0 else "tie") if all(possible) else "budget_incomparable"


def public_answer(value):
    return "" if value in (None, UNPARSED) else value


def decisions(split, d, b, selector, records, reference):
    for r, ref in zip(records, reference):
        yield {"split": split, "deadline_ms": d, "budget_bytes": b,
               "lambda_per_kib": selector, "qid": r["qid"], "gold": r["gold"],
               "models_queried": "|".join(r["actions"]), "first_answer": public_answer(r["first_answer"]),
               "prediction": public_answer(r["prediction"]), "on_time": r["on_time"],
               "correct": r["correct"], "bytes": r["bytes"], "issued_latency_ms": r["issued_latency_ms"],
               "large_prediction": public_answer(ref["prediction"]), "large_on_time": ref["on_time"],
               "large_correct": ref["correct"], "large_bytes": ref["bytes"]}


def evaluate_split(name, splits, questions, trace, deadlines, budgets, comm, storage):
    train, val, test = (splits[s] for s in ("train", "val", "test"))
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        raise ValueError(f"Data leakage in {name}")
    obs = observations(trace, train)
    order = sorted(SMALL, key=lambda m: np.mean([trace[q][m]["latency_ms"] for q in train]))
    ranked, median_ms, train_accuracy = greedy_statistics(trace, train, SMALL)
    storage["orders"][name] = {"mean_latency_order": order, "accuracy_order": ranked,
                               "median_latency_ms": median_ms, "raw_accuracy": train_accuracy}
    models = {}
    for cost in LAMBDAS:
        fqi = FittedQ(SMALL, obs, questions, deadlines)
        fqi.fit(train, trace, deadlines, cost)
        models[cost] = fqi
    families = {**{f"single/{m}": [("single", m)] for m in SMALL}, "single_large": [("single", "large")],
                "best_single_small": [("single", m) for m in SMALL],
                "fixed_threshold_cascade": [("cascade", t) for t in THRESHOLDS],
                "accuracy_only_greedy": [("accuracy_greedy", t) for t in THRESHOLDS],
                "serial_majority": [("serial_vote", None)], "ideal_parallel_majority": [("parallel_vote", None)],
                "fqi": [("fqi", x) for x in LAMBDAS]}
    idx = np.random.default_rng(252).integers(0, len(test), (2000, len(test)))
    for model_idx, m in enumerate(SMALL):
        raw = np.array([np.exp(trace[q][m]["mean_lp"]) if trace[q][m]["pred"] != UNPARSED else 0 for q in test])
        fitted = np.array([obs[q, 1 << model_idx].confidence for q in test])
        gold = np.array([trace[q][m]["pred"] == trace[q][m]["gold"] for q in test])
        storage["calibration"].append({"split": name, "model": m, "n": len(test),
                                       "raw_mean_token_brier": np.mean((raw - gold) ** 2),
                                       "fitted_single_brier": np.mean((fitted - gold) ** 2),
                                       "parse_valid": sum(trace[q][m]["pred"] != UNPARSED for q in test),
                                       "with_answer_span_confidence": sum(trace[q][m]["answer_lp"] is not None for q in test)})
    for q in test:
        top = obs[q, (1 << len(SMALL)) - 1]
        votes = Counter(trace[q][m]["pred"] for m in SMALL if trace[q][m]["pred"] != UNPARSED)
        storage["unlimited"].append({"split": name, "qid": q, "gold": trace[q]["large"]["gold"],
            "best_train_model": ranked[0], "best_train_pred": public_answer(trace[q][ranked[0]]["pred"]),
            "learned_answer": public_answer(top.answer), "majority_answer": public_answer(top.majority),
            "parsed_small": sum(votes.values()), "distinct_numeric_answers": len(votes),
            "largest_vote_count": max(votes.values(), default=0)})

    for deadline in deadlines:
        @lru_cache(maxsize=None)
        def rec(split, cfg):
            kind, param = cfg
            return [rollout(q, trace, SMALL, obs, order, kind, param, deadline, comm,
                            models.get(param) if kind == "fqi" else None, (ranked, median_ms)) for q in splits[split]]

        @lru_cache(maxsize=None)
        def stats(split, cfg):
            return summarize(rec(split, cfg), 0.)

        ref = rec("test", ("single", "large"))
        large_val = stats("val", ("single", "large"))["mean_bytes"]
        large_test = stats("test", ("single", "large"))["mean_bytes"]

        @lru_cache(maxsize=None)
        def test_metrics(cfg):
            return compare(rec("test", cfg), ref, idx)

        for family, choices in families.items():
            if name == "main":
                for lam in LAMBDAS:
                    cfg = ("fqi", lam) if family == "fqi" else selections(choices, stats, penalty=lam)
                    metric = test_metrics(cfg)
                    storage["lambda"].append({"method": family, "deadline_ms": deadline, "lambda_per_kib": lam,
                        "selected": cfg[1], **metric, "utility": metric["effective_accuracy"] - lam * metric["mean_bytes"] / 1024})
            for b in budgets:
                cfg = selections(choices, stats, budget=b)
                val_cost = stats("val", cfg)["mean_bytes"]
                row = {"split": name, "method": family, "deadline_ms": deadline, "budget_bytes": b, "selected": cfg[1],
                       "val_n": len(val), "val_mean_bytes": val_cost, "large_val_mean_bytes": large_val,
                       "large_test_mean_bytes": large_test, **test_metrics(cfg)}
                feasibility(row, b, val_cost <= b, large_val <= b, large_test)
                storage["budget"].append(row)
                records = rec("test", cfg)
                if family == "fqi":
                    storage["decisions"].extend(decisions(name, deadline, b, cfg[1], records, ref))
                if name != "main":
                    storage["oof"][deadline, b, family].append((row, records, ref))
        rec.cache_clear()
        stats.cache_clear()
        test_metrics.cache_clear()
    print(f"Finished {name} ({len(train)} train, {len(val)} validation, {len(test)} test).", flush=True)


def pool_folds(parts, expected_qids):
    rng = np.random.default_rng(252)
    nfold = [len(x[1]) for x in next(iter(parts.values()))]
    # Keep fixed fold memberships and resample paired questions within each fold.
    offsets = np.cumsum([0, *nfold[:-1]])
    indices = np.concatenate([off + rng.integers(0, n, (2000, n)) for off, n in zip(offsets, nfold)], axis=1)
    output = []
    for (d, b, family), blocks in parts.items():
        recs = [r for _, records, _ in blocks for r in records]
        refs = [r for _, _, records in blocks for r in records]
        if len(recs) != len(expected_qids) or {r["qid"] for r in recs} != expected_qids:
            raise ValueError("Incomplete or repeated out-of-fold predictions")
        fold = [r for r, _, _ in blocks]
        large_bytes = sum(r["bytes"] for r in refs) / len(refs)
        deltas = [r["delta_accuracy"] for r in fold]
        row = {"method": family, "deadline_ms": d, "budget_bytes": b, **compare(recs, refs, indices),
               "large_test_mean_bytes": large_bytes, "folds_both_feasible": sum(r["feasibility"] == "both" for r in fold),
               "folds_win": sum(r["observed_result"] == "win" for r in fold),
               "folds_loss": sum(r["observed_result"] == "loss" for r in fold),
               "folds_tie": sum(r["observed_result"] == "tie" for r in fold),
               "fold_delta_min": min(deltas), "fold_delta_max": max(deltas), "fold_delta_sd": np.std(deltas, ddof=1)}
        feasibility(row, b, all(r["val_budget_ok"] for r in fold), all(r["large_val_budget_ok"] for r in fold),
                    large_bytes)
        output.append(row)
    return output


def verify_fqi_replay(decision_rows, main, oof, trace):
    """Reconcile exported decisions with charged traces and both headline tables."""
    totals = {}
    for r in decision_rows:
        q = r["qid"]
        actions = r["models_queried"].split("|")
        if not actions or len(actions) != len(set(actions)) or not set(actions).issubset(SMALL):
            raise ValueError(f"Invalid FQI query path for {q}")
        issued = sum(trace[q][m]["latency_ms"] for m in actions)
        on_time = issued <= r["deadline_ms"]
        legal = {public_answer(trace[q][m]["pred"]) for m in actions}
        if (on_time != r["on_time"] or r["bytes"] != sum(nbytes(trace[q][m]) for m in actions)
            or not np.isclose(issued, r["issued_latency_ms"])
            or (r["prediction"] not in legal if on_time else r["prediction"] != "")
            or r["correct"] != (on_time and r["prediction"] == trace[q]["large"]["gold"])):
            raise ValueError(f"Unreconciled FQI decision for {q}")
        ref = trace[q]["large"]
        if r["large_correct"] != (ref["latency_ms"] <= r["deadline_ms"] and ref["pred"] == ref["gold"]):
            raise ValueError(f"Unreconciled large-model comparator for {q}")
        key = ("main" if r["split"] == "main" else "oof", r["deadline_ms"], r["budget_bytes"])
        qids, wins, large_wins, byte_sum = totals.get(key, (set(), 0, 0, 0))
        if q in qids:
            raise ValueError(f"Duplicate held-out prediction for {q}/{key}")
        qids.add(q)
        totals[key] = qids, wins + r["correct"], large_wins + r["large_correct"], byte_sum + r["bytes"]
    for name, rows in (("main", main), ("oof", oof)):
        for row in rows:
            if row["method"] != "fqi":
                continue
            ids, wins, large_wins, byte_sum = totals[name, row["deadline_ms"], row["budget_bytes"]]
            if (len(ids) != row["n"] or wins != row["correct_on_time"]
                or wins-large_wins != row["delta_correct_count"]
                or not np.isclose(byte_sum / len(ids), row["mean_bytes"])):
                raise ValueError(f"FQI table disagrees with primary data at {name}/{row['deadline_ms']}/{row['budget_bytes']}")


def error_metrics(trace, qids, scope, pairs, per_model):
    correct = np.array([[trace[q][m]["pred"] == trace[q][m]["gold"] for m in MODELS] for q in qids])
    for i, m in enumerate(MODELS):
        per_model.append({"scope": scope, "model": m, "n": len(qids), "correct": correct[:, i].sum(),
                          "unique_across_six": np.sum(correct[:, i] & (correct.sum(axis=1) == 1)),
                          "unique_among_small": np.sum(correct[:, i] & (correct[:, :-1].sum(axis=1) == 1)) if m != "large" else "",
                          "parse_invalid": sum(trace[q][m]["pred"] == UNPARSED for q in qids),
                          "truncated_outputs": sum(trace[q][m]["truncated"] for q in qids)})
        for j, other in enumerate(MODELS):
            if i == j:
                continue
            wrong = ~correct[:, i]
            fixes = np.sum(wrong & correct[:, j])
            rho = np.corrcoef(wrong, ~correct[:, j])[0, 1] if 0 < wrong.sum() < len(qids) and 0 < correct[:, j].sum() < len(qids) else ""
            both_parsed = np.array([UNPARSED not in (trace[q][m]["pred"], trace[q][other]["pred"]) for q in qids])
            agree = both_parsed & np.array([trace[q][m]["pred"] == trace[q][other]["pred"] for q in qids])
            disagree = both_parsed & ~agree
            pairs.append({"scope": scope, "first": m, "second": other, "error_rho": rho, "first_wrong": wrong.sum(),
                          "first_wrong_second_correct": fixes, "conditional_rescue_rate": fixes / wrong.sum() if wrong.any() else "",
                          "first_correct_second_wrong": np.sum(correct[:, i] & ~correct[:, j]),
                          "both_parsed": int(both_parsed.sum()), "agree_on_number": int(agree.sum()),
                          "agree_but_wrong": int(np.sum(agree & wrong)), "disagree_on_numbers": int(disagree.sum()),
                          "disagree_first_correct": int(np.sum(disagree & correct[:, i])),
                          "disagree_second_correct": int(np.sum(disagree & correct[:, j]))})
    small_oracle = correct[:, :-1].any(axis=1)
    return {"n": len(qids), "small_oracle_correct": int(small_oracle.sum()), "large_raw_correct": int(correct[:, -1].sum()),
            "small_oracle_only": int(np.sum(small_oracle & ~correct[:, -1])),
            "large_only": int(np.sum(~small_oracle & correct[:, -1])), "six_way_oracle_correct": int(correct.any(axis=1).sum())}


def run(args):
    questions = read_questions(args.data)
    qids = sorted(questions)
    runs = {}
    if not args.smoke:
        data_hash, warmup_hash = file_sha256(args.data), file_sha256(args.warmup_data)
        references = json.loads(args.pilot_costs.read_text())["models"]
        runs = {m:read_formal_run(args.stats / (m+".stats.json"), data_hash, warmup_hash, references[m], len(qids))
                for m in MODELS}
    trace, names = load_traces(questions, args.traces, require_answer_scores=not args.smoke, expected_runs=runs)
    pilot_q = read_questions(args.pilot_data)
    pilot, pilot_names = load_traces(pilot_q, args.pilot_traces, require_answer_scores=False)
    normalize = lambda text: " ".join(text.casefold().split())
    if (set(pilot_q) & set(qids) or {normalize(v["question"]) for v in pilot_q.values()} &
            {normalize(v["question"]) for v in questions.values()}) and not args.smoke:
        raise ValueError("The pilot and formal questions must be disjoint for fixed-grid OOF evaluation")
    if names != pilot_names:
        raise ValueError("Formal traces and pilot grid must use matching model IDs")
    old_deadlines, old_budgets = predefine_grid(pilot, sorted(pilot_q), SMALL, "large", args.comm_ms, None, None)
    byte_changes = apply_pilot_costs(args.pilot_costs, args.pilot_data, args.pilot_traces, pilot)
    deadlines, budgets = predefine_grid(pilot, sorted(pilot_q), SMALL, "large", args.comm_ms, None, None)
    if old_deadlines != deadlines:
        raise ValueError("Pilot repacking changed measured latencies")
    if args.smoke:
        # This exercises both protocols on gsm20; it is never a reported 500-question result.
        if args.data.resolve() != args.pilot_data.resolve() or args.traces.resolve() != args.pilot_traces.resolve():
            raise ValueError("Smoke mode must use the actual pilot fixture")
        trace = pilot
        folds = {q: i % 5 for i, q in enumerate(qids)}
        main_splits = {"train":qids[:12], "val":qids[12:16], "test":qids[16:]}
    else:
        folds = {q: questions[q]["cv_fold"] for q in qids}
        main_splits = {s:[q for q in qids if questions[q]["split"] == s] for s in ("train", "val", "test")}
        if [len(main_splits[k]) for k in ("train", "val", "test")] != [300, 100, 100] or Counter(folds.values()) != {i:100 for i in range(5)}:
            raise ValueError("Formal evaluation expects 300/100/100 and five disjoint 100-question folds")

    splitbook = {"main": main_splits}
    for fold in range(5):
        valid = (fold + 1) % 5
        splitbook[f"fold{fold}"] = {"train":[q for q in qids if folds[q] not in (fold, valid)],
                                    "val":[q for q in qids if folds[q] == valid],
                                    "test":[q for q in qids if folds[q] == fold]}
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    storage = {k:[] for k in ("decisions", "budget", "lambda", "unlimited", "calibration")}
    storage["orders"] = {}
    storage["oof"] = defaultdict(list)
    for name, split in splitbook.items():
        evaluate_split(name, split, questions, trace, deadlines, budgets, args.comm_ms, storage)
    oof = pool_folds(storage["oof"], set(qids))
    main = [r for r in storage["budget"] if r["split"] == "main"]
    fold_rows = [r for r in storage["budget"] if r["split"] != "main"]
    verify_fqi_replay(storage["decisions"], main, oof, trace)
    pairs, per_model = [], []
    coverage = {s:error_metrics(trace, subset, s, pairs, per_model) for s, subset in
                [("main_test", main_splits["test"]), ("all_oof_questions", qids)]}
    for scope, subset in [("main_test", [r for r in storage["unlimited"] if r["split"] == "main"]),
                          ("all_oof_questions", [r for r in storage["unlimited"] if r["split"] != "main"])]:
        for col in ("learned_answer", "majority_answer"):
            coverage[scope][col + "_correct"] = sum(r[col] == r["gold"] for r in subset)
            coverage[scope][col + "_fixes_vs_train_best"] = sum(r["best_train_pred"] != r["gold"] == r[col] for r in subset)
            coverage[scope][col + "_losses_vs_train_best"] = sum(r["best_train_pred"] == r["gold"] != r[col] for r in subset)
    tables = {"main_deadline_budget":main, "main_deadline_lambda":storage["lambda"],
              "fold_deadline_budget":fold_rows, "oof_deadline_budget":oof,
              "fqi_decisions":storage["decisions"], "single_calibration":storage["calibration"],
              "unlimited_predictions":storage["unlimited"], "pairwise_errors":pairs, "model_errors":per_model}
    for name, rows in tables.items():
        write_csv(dest / (name + ".csv"), rows)
    summary = {"mode":"smoke20" if args.smoke else "formal500", "models":names, "splits":splitbook,
               "pilot_qids":sorted(pilot_q), "grid_source":"GSM20 independent pilot (same fixture in smoke mode); no gold used for D or B",
               "pilot_cost_protocol":{"legacy_budgets_bytes":old_budgets,"repacked_budgets_bytes":budgets,
                                      "mean_added_response_bytes":byte_changes,"original_latencies_preserved":True,
                                      "legacy_llama":"The GSM20 Llama generation config inherited sampling (temperature 0.6, top_p 0.9). Historical measured latencies and archived scores used to reconstruct response sizes set the common grid only and do not train or score formal policies.",
                                      "artifact":str(args.pilot_costs), "sha256":file_sha256(args.pilot_costs)},
               "deadlines_ms":deadlines, "mean_budgets_bytes":budgets, "lambdas_per_kib":LAMBDAS,
               "ideal_parallel_comm_ms":args.comm_ms, "coverage":coverage, "training_only_orders":storage["orders"],
               "verified_collections":runs,
               "protocol":{"split":"Primary train/val/test remain fixed; separate OOF holds out each cv_fold once with next fold modulo five used for tuning.",
                           "policy":"Logistic single-model correctness and numeric-candidate aggregation; subset/action ridge fitted Q iteration. The large model is reference only.",
                           "budget":"Average request + response bytes per question. Select feasible highest validation on-time accuracy. If none feasible, disclose cheapest and mark incomparable.",
                           "bootstrap":"2000 paired resamples on qids with seed 252; OOF stratified by fixed outer fold. Pointwise 95% intervals conditional on fitted policies.",
                           "parse":"Unparsed timely results have zero correctness. Deadline timeouts and in-time unparsed results are distinct."},
               "hashes":{str(p):file_sha256(p) for p in (args.data,args.pilot_data,*[args.traces/(m+".jsonl") for m in MODELS],
                                                   *[args.pilot_traces/(m+".jsonl") for m in MODELS])}}
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    write_report(dest, summary, main, oof, per_model, pairs)
    print("Saved GSM8K evaluation at", dest, flush=True)


def write_report(dest, summary, main, oof, per_model, pairs):
    ds, bs = summary["deadlines_ms"], summary["mean_budgets_bytes"]
    mid_d, mid_b = ds[len(ds)//2], bs[len(bs)//2]
    smoke = summary["mode"] == "smoke20"
    lines = ["# GSM8K 数值路由" + ("代码冒烟验证" if smoke else "评估"), "",
             ("下表使用 20 道计时题检验程序，网格也取自这 20 题，所有数字仅用于代码核对。" if smoke else
              "主表使用 300 题训练、100 题选参、100 题测试。五折另行训练，每折将下一折的 100 题用于内部验证，剩余 300 题训练。每题在每组截止时间和预算下恰好产生一次折外结果。两种评估覆盖的题目有重叠。"),
             "", f"截止时间沿用先导 20 题的实测延迟，平均预算依据这 20 题真实回答按正式六字段协议重新编码后的字节数设定。每次调用计入请求和响应字节。串行调用逐项累加用时，理想并行投票等待最慢模型并另加 {summary['ideal_parallel_comm_ms']:g} ms。限时内返回但无法解析的回答单独计为答错。",
             "", "历史先导实验的 Llama 继承了模型采样配置（temperature 0.6、top-p 0.9），其记录分数来自该步最高分 token。先导的原始实测延迟和按归档分数重新编码的响应大小只用于冻结比较网格。正式 500 题的六模型轨迹逐题核验生成 token 与所有步骤的 argmax 一致，评估器检查每行的严格版 schema 和核验标记。[先导计时及解码口径修订](../gsm20/timing.md)",
             "", "## 截止时间、通信预算与 32B 的比较", "",
             f"网格含 {len(ds)} 档截止时间和 {len(bs)} 档平均预算。下列三点固定取两轴的最小值、中间序号、最大值。差值按同题的按时答对率计算，区间为 2,000 次逐题配对 bootstrap 的点态 95% 区间。折外重采样保持各折样本量，区间条件于已经训练的策略；折间稳定性另列。",
             "", "| 样本 | 截止秒 | 预算 KiB | FQI 按时对 | 32B 按时对 | 差值 [95% CI] | 预算可比性 |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    pair_points = [(ds[0],bs[0]),(mid_d,mid_b),(ds[-1],bs[-1])]
    for label, rows in (("主测试",main),("五折 OOF",oof)):
        fqi = [r for r in rows if r["method"] == "fqi"]
        for d,b in pair_points:
            row = next(r for r in fqi if r["deadline_ms"] == d and r["budget_bytes"] == b)
            large_correct = row["correct_on_time"] - row["delta_correct_count"]
            lines.append(f"| {label} | {d/1000:.2f} | {b/1024:.2f} | {row['correct_on_time']}/{row['n']} | "
                         f"{large_correct}/{row['n']} | {100*row['delta_accuracy']:+.1f} [{100*row['delta_ci_low']:+.1f}, "
                         f"{100*row['delta_ci_high']:+.1f}] pp | {row['feasibility']} |")
    lines.extend(["", "`both` 表示两者均满足验证与测试平均预算。折外汇总要求每一折的验证预算通过，同时检查全部折外题汇总的实耗。各个单元复用相同题目，网格计数彼此相关。"])
    for label, rows in (("主测试",main),("五折 OOF",oof)):
        outcomes = Counter(r["observed_result"] for r in rows if r["method"] == "fqi")
        lines.append(f"{label}可比较点中 FQI 胜 / 平 / 负分别为 {outcomes['win']} / {outcomes['tie']} / {outcomes['loss']}，另有 {outcomes['budget_incomparable']} 个点至少一方超预算。")
    midpoint = next(r for r in oof if r["method"]=="fqi" and r["deadline_ms"]==mid_d and r["budget_bytes"]==mid_b)
    lines.extend(["", f"在预设中点，五折各自可比 {midpoint['folds_both_feasible']}/5，胜 / 平 / 负为 {midpoint['folds_win']} / {midpoint['folds_tie']} / {midpoint['folds_loss']}。五折准确率差值范围为 {100*midpoint['fold_delta_min']:+.1f} 到 {100*midpoint['fold_delta_max']:+.1f} 个百分点。",
         "", "## 主测试的固定中点", "", f"以下使用 {mid_d/1000:.2f} 秒截止时间、平均 {mid_b/1024:.2f} KiB 预算。阈值、单模型和 λ 均在内部验证集上选择。",
         "", "| 方法 | 选定设置 | 按时答对 | 超时 | 平均 KiB | 平均查询数 | 与 32B 的预算可比性 |",
         "| --- | --- | ---: | ---: | ---: | ---: | --- |"])
    for row in main:
        if row["deadline_ms"] == mid_d and row["budget_bytes"] == mid_b:
            selected = row["selected"] if row["selected"] is not None else "固定"
            lines.append(f"| {row['method']} | {selected} | {row['correct_on_time']}/{row['n']} | {row['timeouts']} | "
                         f"{row['mean_bytes']/1024:.2f} | {row['mean_queries']:.2f} | {row['feasibility']} |")
    lines.extend(["", "## 错误互补性", "", "| 样本 | 题数 | 五小模型中至少一位正确 | 仅小模型池可解 | 仅 32B 可解 | 学习聚合对 | 对准确率最高的训练单模型纠正 / 丢失 |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for label,scope in (("主测试","main_test"),("五折 OOF","all_oof_questions")):
        c = summary["coverage"][scope]
        lines.append(f"| {label} | {c['n']} | {c['small_oracle_correct']} | {c['small_oracle_only']} | {c['large_only']} | "
                     f"{c['learned_answer_correct']} | {c['learned_answer_fixes_vs_train_best']} / {c['learned_answer_losses_vs_train_best']} |")
    unique = ", ".join(f"{r['model']} {r['unique_among_small']}" for r in per_model
                       if r["scope"] == "main_test" and r["model"] != "large")
    lines.extend(["",f"主测试中每个小模型独自解对的题数为 {unique}。上述覆盖率按不限截止时间的原始答案计算，oracle 代表可供选择的正确答案上界。",
        "", "单模型的正确概率以完整回答和最终数字段的平均 token logprob、数字段分数是否可用、生成长度及截断标记拟合。聚合器只接受已查询模型实际给出的规范化数字，学习不同家族的支持、分歧和置信度。未解析结果弃权，无可用候选时停止置信度为零。多数投票平手时选支持模型中校准置信度最高的数字，再平手按规范化字符串顺序。FQI 在各个已查询子集上向后拟合，后续模型结果由查询动作揭示。",
        "", "所有单模型、最佳单小模型、固定阈值级联、按训练准确率选专家、串行和理想并行多数投票均纳入表格。预算内优先采用验证集按时准确率最高的设置，平手依次选择较少字节、较短用时。FQI 的通信惩罚和基线阈值只在内部验证集选择。",
        "", "[主测试 D/B 表](main_deadline_budget.csv) · [主测试 D/λ 表](main_deadline_lambda.csv) · [五折 OOF 表](oof_deadline_budget.csv) · [逐折表](fold_deadline_budget.csv)",
        "", "[逐题 FQI 与 32B](fqi_decisions.csv) · [跨模型错误相关与相互纠错](pairwise_errors.csv) · [唯一解题、截断与解析失败](model_errors.csv) · [单模型置信度校准](single_calibration.csv) · [不限时聚合预测](unlimited_predictions.csv) · [划分与输入哈希](summary.json)", ""])
    eligible = [r for r in pairs if r["scope"]=="main_test" and r["first"] in SMALL and r["second"] in SMALL]
    correlations = [r for r in eligible if r["first"] < r["second"] and r["error_rho"] != ""]
    if correlations:
        lo = min(correlations, key=lambda r:r["error_rho"])
        hi = max(correlations, key=lambda r:r["error_rho"])
        fixes = max(eligible, key=lambda r:r["first_wrong_second_correct"])
        lines.extend([f"主测试上，错误指示的 Pearson 相关系数从 {lo['first']} / {lo['second']} 的 {lo['error_rho']:.3f} 到 {hi['first']} / {hi['second']} 的 {hi['error_rho']:.3f}。"
                      f"按纠正题数计，{fixes['first']} 的 {fixes['first_wrong']} 道错题中 {fixes['second']} 答对 {fixes['first_wrong_second_correct']} 道。", ""])
    (dest/"report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/gsm500.jsonl"))
    parser.add_argument("--traces", type=Path, default=Path("traces/gsm500"))
    parser.add_argument("--stats", type=Path, default=Path("results/gsm500"))
    parser.add_argument("--warmup-data", type=Path, default=Path("data/gsm_warmup.jsonl"))
    parser.add_argument("--pilot-data", type=Path, default=Path("data/gsm20.jsonl"))
    parser.add_argument("--pilot-traces", type=Path, default=Path("traces/gsm20"))
    parser.add_argument("--pilot-costs", type=Path, default=Path("data/gsm20_routing_costs.json"))
    parser.add_argument("--out", type=Path, default=Path("results/gsm500"))
    parser.add_argument("--comm-ms", type=float, default=5.)
    parser.add_argument("--smoke", action="store_true", help="Exercise the evaluator on GSM20 without reporting a formal result")
    args = parser.parse_args()
    if args.smoke and (args.out.resolve() == Path("results/gsm500").resolve() or len(read_questions(args.data)) != 20):
        parser.error("--smoke requires a separate output directory and the 20-question fixture")
    if not np.isfinite(args.comm_ms) or args.comm_ms < 0:
        parser.error("--comm-ms must be finite and nonnegative")
    with threadpool_limits(limits=1):
        run(args)
