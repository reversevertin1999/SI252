"""Out-of-fold agreement of GSM8K FQI with a monotone first-return stopping rule."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from evaluate import FittedQ, rollout
from evaluate_gsm import public_answer
from gsm_numeric import MODELS, SMALL, file_sha256, load_traces, observations, read_questions
from report_mmlu import write_csv


BUDGET = 7168
STOP, QUERY = "STOP", "QUERY"


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def frozen_inputs(data, traces, results):
    summary = json.loads((results / "summary.json").read_text())
    questions = read_questions(data)
    inputs = [(data, "data/gsm500.jsonl")] + [(traces / f"{m}.jsonl", f"traces/gsm500/{m}.jsonl") for m in MODELS]
    for path, frozen_key in inputs:
        if file_sha256(path) != summary["hashes"][frozen_key]:
            raise ValueError(f"Frozen input has changed: {path}")
    if summary["mode"] != "formal500" or len(questions) != 500 or BUDGET != max(summary["mean_budgets_bytes"]):
        raise ValueError("Expected the frozen GSM500 evaluation and its widest budget")
    trace, _ = load_traces(questions, traces, True, summary["verified_collections"])
    deadlines = summary["deadlines_ms"]
    splits = {f:summary["splits"][f"fold{f}"] for f in range(5)}
    if any(set(splits[f]["test"]) != {q for q in questions if questions[q]["cv_fold"] == f}
           or set(splits[f]["val"]) != {q for q in questions if questions[q]["cv_fold"] == (f+1) % 5}
           or set(splits[f]["train"]) != set(questions) - set(splits[f]["test"]) - set(splits[f]["val"])
           for f in splits):
        raise ValueError("Unexpected outer or inner folds")
    selected = {(int(r["split"][4:]), float(r["deadline_ms"])):float(r["selected"])
                for r in read_table(results / "fold_deadline_budget.csv")
                if r["method"] == "fqi" and int(r["budget_bytes"]) == BUDGET}
    expected = {}
    for r in read_table(results / "fqi_decisions.csv"):
        if r["split"] == "main" or int(r["budget_bytes"]) != BUDGET:
            continue
        f, d = int(r["split"][4:]), float(r["deadline_ms"])
        key = f, d, r["qid"]
        if key in expected or r["qid"] not in splits[f]["test"] or float(r["lambda_per_kib"]) != selected[f,d]:
            raise ValueError(f"Invalid archived decision: {key}")
        expected[key] = r
    if len(expected) != len(questions)*len(deadlines) or len(selected) != len(splits)*len(deadlines):
        raise ValueError("Missing frozen decisions")
    return questions, trace, deadlines, splits, selected, expected


def check_path(current, archive):
    if ("|".join(current["actions"]) != archive["models_queried"]
        or public_answer(current["first_answer"]) != archive["first_answer"]
        or public_answer(current["prediction"]) != archive["prediction"]
        or str(current["on_time"]) != archive["on_time"] or str(current["correct"]) != archive["correct"]
        or current["bytes"] != int(archive["bytes"])
        or not np.isclose(current["issued_latency_ms"], float(archive["issued_latency_ms"]), atol=1e-6, rtol=0)):
        raise ValueError(f"Rebuilt FQI differs from frozen decision: {archive['split']}/{archive['deadline_ms']}/{current['qid']}")


def raw_features(rows):
    features = [[r["confidence"], np.log1p(r["remaining_ms"] / 1000)] for r in rows]
    return np.asarray(features)


class MonotoneStop:
    """Regularized logistic rule with model intercepts and two shared signed slopes."""

    def design(self, rows):
        values = (raw_features(rows) - self.center) / self.scale
        model = np.array([[r["first_model"] == m for m in SMALL] for r in rows])
        return np.column_stack((np.ones(len(rows)), values, model))

    def fit(self, rows):
        # Give each training question the same total weight across its observed deadlines.
        counts = Counter(r["qid"] for r in rows)
        w = np.array([1/counts[r["qid"]] for r in rows])
        values = raw_features(rows)
        self.center = np.average(values, axis=0, weights=w)
        self.scale = np.maximum(np.sqrt(np.average((values-self.center)**2, axis=0, weights=w)), 1e-8)
        x = self.design(rows)
        y = np.array([r["action"] == STOP for r in rows])

        def objective(beta):
            logits = x @ beta
            loss = w @ (np.logaddexp(0, logits) - y * logits) + np.dot(beta[1:], beta[1:]) / 2
            grad = x.T @ (w * (expit(logits) - y))
            grad[1:] += beta[1:]
            return loss, grad

        bounds = [(None, None), (0, None), (None, 0)] + [(None, None)] * len(SMALL)
        fitted = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, bounds=bounds,
                          options={"ftol":1e-12, "maxiter":500})
        if not fitted.success:
            raise RuntimeError(fitted.message)
        self.beta = fitted.x
        self.majority = STOP if w @ y >= w.sum()/2 else QUERY
        self.model_majority = {}
        for model in SMALL:
            mask = np.array([r["first_model"] == model for r in rows])
            self.model_majority[model] = (STOP if w[mask] @ y[mask] >= w[mask].sum()/2 else QUERY) if mask.any() else self.majority

    def probabilities(self, rows):
        return expit(self.design(rows) @ self.beta)


def first_returns(fold, split, selected, expected, questions, trace, deadlines):
    obs = observations(trace, split["train"])
    models = {}
    for lam in sorted({selected[fold,d] for d in deadlines}):
        models[lam] = FittedQ(SMALL, obs, questions, deadlines)
        models[lam].fit(split["train"], trace, deadlines, lam)
    states = {"train":[], "test":[]}
    for part in states:
        for d in deadlines:
            lam = selected[fold, d]
            for q in split[part]:
                r = rollout(q, trace, SMALL, obs, SMALL, "fqi", lam, d, 0, models[lam])
                if part == "test":
                    check_path(r, expected[fold,d,q])
                actions = r["actions"]
                m = actions[0]
                remaining = d - trace[q][m]["latency_ms"]
                if remaining < 0:
                    continue
                states[part].append({"qid":q, "fold":fold, "deadline_ms":d, "budget_bytes":BUDGET,
                    "first_model":m, "remaining_ms":remaining, "confidence":obs[q,1 << SMALL.index(m)].confidence,
                    "action":QUERY if len(actions)>1 else STOP, "next_model":actions[1] if len(actions)>1 else "",
                    "lambda_per_kib":lam})
    return states


def classify(fold, states, deadlines):
    rule = MonotoneStop()
    rule.fit(states["train"])
    test = states["test"]
    for r, p in zip(test, rule.probabilities(test)):
        r.update(proxy_action=STOP if p >= .5 else QUERY, proxy_stop_probability=float(p),
                 train_majority_action=rule.majority, model_majority_action=rule.model_majority[r["first_model"]])
    grid, coefficients = [], []
    for i, m in enumerate(SMALL):
        seen = [r for r in states["train"] if r["first_model"] == m]
        coefficients.append({"fold":fold, "first_model":m, "train_states":len(seen),
            "intercept":float(rule.beta[0]+rule.beta[3+i]), "confidence_slope":float(rule.beta[1]),
            "log_time_slope":float(rule.beta[2]), "confidence_center":rule.center[0], "confidence_scale":rule.scale[0],
            "log_time_center":rule.center[1], "log_time_scale":rule.scale[1]})
        if not seen:
            continue
        t_min, t_max = min(r["remaining_ms"] for r in seen), max(r["remaining_ms"] for r in seen)
        b_min, b_max = min(r["confidence"] for r in seen), max(r["confidence"] for r in seen)
        points = [{"fold":fold, "first_model":m, "remaining_ms":t, "confidence":b,
                   "in_training_rectangle":bool(t_min<=t<=t_max and b_min<=b<=b_max)}
                  for t in np.linspace(0, max(deadlines), 41) for b in np.linspace(0, 1, 31)]
        for point, p in zip(points, rule.probabilities(points)):
            point.update(proxy_action=STOP if p >= .5 else QUERY, proxy_stop_probability=float(p))
        grid.extend(points)
    return grid, coefficients


def metrics(rows, scope, group, runs):
    y = np.array([r["action"] == STOP for r in rows])
    p = np.array([r["proxy_action"] == STOP for r in rows])
    accuracy = np.mean(p == y)
    by_q = defaultdict(list)
    for r, matched in zip(rows, p==y):
        by_q[r["qid"]].append(matched)
    return {"scope":scope, "group":group, "n_paths":runs if runs is not None else "",
            "n_states":len(y), "first_timeouts":runs-len(y) if runs is not None else "",
            "unique_qids_with_state":len(by_q), "fqi_stop":int(y.sum()), "fqi_query":int((~y).sum()),
            "proxy_stop":int(p.sum()), "agree_stop":int((y & p).sum()), "agree_query":int((~y & ~p).sum()),
            "agreement":accuracy, "qid_macro_agreement":np.mean([np.mean(v) for v in by_q.values()]),
            "stop_recall":p[y].mean() if y.any() else "", "query_recall":(~p[~y]).mean() if (~y).any() else "",
            "balanced_accuracy":(p[y].mean()+(~p[~y]).mean())/2 if y.any() and (~y).any() else "",
            "always_stop_agreement":y.mean(), "always_stop_balanced_accuracy":.5 if y.any() and (~y).any() else "",
            "training_majority_agreement":np.mean([r["action"]==r["train_majority_action"] for r in rows]),
            "model_majority_agreement":np.mean([r["action"]==r["model_majority_action"] for r in rows])}


def cluster_intervals(rows):
    # Sample one index per question; all its decisions travel together. Folds keep their original size.
    counts = defaultdict(lambda:np.zeros(4))
    for r in rows:
        actual = r["action"] == STOP
        pred = r["proxy_action"] == STOP
        counts[r["fold"],r["qid"]] += [int(actual and pred), int(actual and not pred),
                                        int(not actual and pred), int(not actual and not pred)]
    rng = np.random.default_rng(252)
    cm = np.zeros((2000, 4))
    for fold in range(5):
        table = np.array([counts[k] for k in sorted(counts) if k[0]==fold])
        cm += table[rng.integers(len(table), size=(len(cm), len(table)))].sum(axis=1)
    tp, fn, fp, tn = cm.T
    accuracy = (tp+tn)/cm.sum(axis=1)
    stop = (tp+fn)/cm.sum(axis=1)
    balanced = (tp/(tp+fn)+tn/(tn+fp))/2
    return {k:np.quantile(v,[.025,.975]).tolist() for k,v in
            (("agreement",accuracy), ("balanced_accuracy",balanced), ("agreement_minus_always_stop",accuracy-stop))}


def report(out, groups, meta, states):
    all_states = groups[0]
    ci = meta["qid_cluster_bootstrap_95pct"]
    def percent(number):
        return f"{100*number:.2f}%"
    def interval(values):
        return f"[{percent(values[0])}, {percent(values[1])}]"

    hits = all_states["agree_stop"] + all_states["agree_query"]
    lines = ["# 定理一的单调停止结构与 GSM8K 首跳决策", "",
             f"在八档截止时间、每题平均 {BUDGET:,} 字节预算下重建了全部 {meta['source_paths_checked']:,} 条五折 FQI 路径。"
             f"{all_states['first_timeouts']} 条首跳已超时，其余 {all_states['n_states']:,} 个首跳状态来自 {all_states['unique_qids_with_state']} 道题。"
             f"其中 STOP {all_states['fqi_stop']:,} 次，QUERY {all_states['fqi_query']:,} 次。",
             "", f"单调阈值代理命中 {hits:,}/{all_states['n_states']:,} 个真实动作，一致率 {percent(all_states['agreement'])}，"
             f"按题聚类的 95% 区间 {interval(ci['agreement'])}。先求每题一致率再等权平均为 {percent(all_states['qid_macro_agreement'])}。"
             f"STOP 召回为 {all_states['agree_stop']:,}/{all_states['fqi_stop']:,}，QUERY 召回为 "
             f"{all_states['agree_query']:,}/{all_states['fqi_query']:,}。平衡准确率 {percent(all_states['balanced_accuracy'])}，"
             f"95% 区间 {interval(ci['balanced_accuracy'])}。始终停止的一致率为 {percent(all_states['always_stop_agreement'])}，"
             f"平衡准确率 50%。两者一致率之差为 {100*(all_states['agreement']-all_states['always_stop_agreement']):.2f} 个百分点，"
             f"配对区间为 [{100*ci['agreement_minus_always_stop'][0]:.2f}, {100*ci['agreement_minus_always_stop'][1]:.2f}] 个百分点。",
             "", f"每折恒取训练多数动作时，折外一致率为 {percent(all_states['training_majority_agreement'])}。"
             f"在训练数据内分别选取每种首跳模型的多数动作时为 {percent(all_states['model_majority_agreement'])}。"
             "训练多数类同样按题等权，各折的多数类可能不同。",
             "", "## 各截止时间上的折外表现", "",
             "| D（秒） | 有效首跳 | FQI STOP / QUERY | STOP 命中 | QUERY 命中 | 总一致率 | 平衡准确率 |",
             "| ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in groups:
        if r["scope"] == "deadline_ms":
            lines.append(f"| {r['group']/1000:.2f} | {r['n_states']} | {r['fqi_stop']} / {r['fqi_query']} | "
                         f"{r['agree_stop']} | {r['agree_query']} | {percent(r['agreement'])} | {percent(r['balanced_accuracy'])} |")
    lines.extend(["", "## 按首跳模型与首答置信度分组", "",
                  "| 首跳模型或区间 | 有效首跳 | FQI STOP / QUERY | 总一致率 | 平衡准确率 |",
                  "| --- | ---: | --- | ---: | ---: |"])
    for r in groups:
        if r["scope"] in ("first_model", "confidence_band"):
            bal = percent(r["balanced_accuracy"]) if r["balanced_accuracy"] != "" else "—"
            lines.append(f"| {r['group']} | {r['n_states']} | {r['fqi_stop']} / {r['fqi_query']} | "
                         f"{percent(r['agreement'])} | {bal} |")
    next_models = Counter(r["next_model"] for r in states if r["action"] == QUERY)
    lines.extend(["", "真实 QUERY 的下一模型为 " + "、".join(f"{m} {next_models[m]} 次" for m in SMALL) + "。Mistral 没有担任首跳。",
        "", "## 拟合和复核口径", "",
        "1. 每折用原来的 300 题重建数值校准器、聚合器和 FQI，用原来 100 道内层验证题已选定的各截止时间通信惩罚。"
        "对 100 道外层测试题逐题逐截止时间核对完整查询路径、初答、末答、按时与正确标记、字节和已发出查询总耗时。",
        "2. 阈值代理仅在该折的 300 道训练题所访问的及时首跳状态上学习模仿 FQI。"
        "每道训练题跨各个有效截止时间的权重之和为 1。固定设计为含首跳模型截距的逻辑回归，"
        "自变量为经训练集加权标准化的置信度 b 和 log(1 + 剩余秒数)，其系数依次约束为非负、非正。"
        "除全局截距外各系数采用固定强度 1 的 L2 惩罚。代理 STOP 分数大于等于 0.5 时停止。",
        "3. 分母为能在首跳后实际作出第二个决策的状态。未解析但及时的回复仍有决策，置信度记为零。"
        "同一道题在不同截止时间可能重复出现。95% 区间在每个外折内对题号有放回抽样 2,000 次，每次共同抽取该题全部状态。"
        "区间条件于已经拟合的五套 FQI 和代理，逐状态汇总与按题等权结果均已保存。",
        "4. 定理一要求二分类、仅余一次查询、对称专家和独立延迟。GSM8K 允许多个后续模型，b 是对数字候选的经验校准值。"
        "上述一致率衡量受约束代理能复现多少真实首跳动作。可选的后续专家、生成长度和初始截止时间仍可能影响 FQI。"
        "分组表单列了 b ≥ 0.5 的状态。",
        "", "[逐题首跳原始点](threshold_oof.csv) · [分组指标](threshold_metrics.csv) · "
        "[折内模型系数](threshold_coefficients.csv) · [绘图网格](threshold_grid.csv) · [完整统计与输入哈希](threshold_summary.json)", ""])
    (out/"threshold_report.md").write_text("\n".join(lines))


def main(args):
    questions, trace, ds, splits, selected, expected = frozen_inputs(args.data, args.traces, args.results)
    states, grid, coefficients = [], [], []
    for fold, split in splits.items():
        visits = first_returns(fold, split, selected, expected, questions, trace, ds)
        points, params = classify(fold, visits, ds)
        grid.extend(points)
        coefficients.extend(params)
        states.extend(visits["test"])
        print(f"Verified fold {fold}: {len(visits['test'])} timely first returns.", flush=True)
    groups = [metrics(states, "all", "all", len(expected))]
    dimensions = {"deadline_ms":ds, "fold":list(splits), "first_model":SMALL}
    for key, values in dimensions.items():
        for value in values:
            rows = [r for r in states if r[key]==value]
            if rows:
                if key == "first_model":
                    n = sum(r["models_queried"].split("|")[0]==value for r in expected.values())
                else:
                    n = sum((d if key=="deadline_ms" else f)==value for f,d,_ in expected)
                groups.append(metrics(rows, key, value, n))
    for label, predicate in (("b = 0", lambda b: b == 0), ("0 < b < 0.5", lambda b: 0 < b < .5),
                             ("b >= 0.5", lambda b: b >= .5)):
        subset = [r for r in states if predicate(r["confidence"])]
        if subset:
            groups.append(metrics(subset, "confidence_band", label, None))
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix, table in (("oof",states), ("grid",grid), ("coefficients",coefficients), ("metrics",groups)):
        write_csv(args.out/f"threshold_{suffix}.csv", table)
    ci = cluster_intervals(states)
    meta = {"source_paths_checked":len(expected), "budget_bytes":BUDGET, "summary":groups[0],
            "qid_cluster_bootstrap_95pct":ci, "unvisited_first_models":[m for m in SMALL if not any(r["first_model"]==m for r in states)],
            "frozen_inputs_sha256":{str(p):file_sha256(p) for p in (args.data, args.results/"summary.json",
                                    args.results/"fold_deadline_budget.csv", args.results/"fqi_decisions.csv")}}
    (args.out/"threshold_summary.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    report(args.out, groups, meta, states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/gsm500.jsonl"))
    parser.add_argument("--traces", type=Path, default=Path("traces/gsm500"))
    parser.add_argument("--results", type=Path, default=Path("results/gsm500"))
    parser.add_argument("--out", type=Path, default=Path("results/phase4"))
    with threadpool_limits(limits=1):
        main(parser.parse_args())
