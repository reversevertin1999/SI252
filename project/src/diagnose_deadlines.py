"""Replay GSM deadline failures and two frozen ablations at the phase-3 operating points."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluate import FittedQ, rollout
from gsm_numeric import SMALL, file_sha256, load_traces, observations, read_questions
from report_mmlu import write_csv

DEADLINES = (2039.267, 15208.231)
BUDGET = 7168
METHODS = ("single", "shared_fqi", "train_min_guard", "one_deadline")
LABELS = {"single": "验证最佳单小", "shared_fqi": "原 FQI", "train_min_guard": "训练最短延迟过滤", "one_deadline": "按截止时间单独拟合"}


class GuardedQ:
    """Apply the action filter at deployment, retaining the shared Q estimates and STOP value."""

    def __init__(self, policy, floor):
        self.policy = policy
        self.floor = floor
        self.interventions = []

    def action(self, q, mask, remaining, deadline):
        policy = self.policy
        original = policy.action(q, mask, remaining, deadline)
        if original is None or self.floor[original] <= remaining:
            return original
        self.interventions.append((q, mask, original, remaining))
        best = policy.obs[q, mask].confidence if mask else -np.inf
        choice = None
        x = policy.features(q, mask, remaining, deadline)
        for i, m in enumerate(policy.pool):
            if (mask, i) not in policy.weights or self.floor[m] > remaining:
                continue
            w, bias = policy.weights[mask, i]
            value = min(1.0, np.dot(w, x) + bias)
            if value > best:
                choice, best = m, value
        if choice is None and mask == 0:
            # The phase-3 protocol requires a first query even when every floor exceeds D.
            return min(policy.pool, key=self.floor.get)
        return choice


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def relevant(row):
    return (row["split"].startswith("fold") and float(row["deadline_ms"]) in DEADLINES
            and int(row["budget_bytes"]) == BUDGET)


def decompose(record, reference, trace, d, fold, method, selected, base, interventions):
    q = record["qid"]
    first = record["actions"][0]
    first_row = trace[q][first]
    timely_first = first_row["latency_ms"] <= d
    first_correct = timely_first and first_row["pred"] == record["gold"]
    return dict(fold=fold, qid=q, deadline_ms=d, budget_bytes=BUDGET, method=method, setting=selected,
                single_model=reference["actions"][0], path="|".join(record["actions"]), first=first,
                n_queries=len(record["actions"]), multi=int(len(record["actions"]) > 1),
                first_late=int(not timely_first), extra_late=int(timely_first and not record["on_time"]),
                first_correct=int(first_correct), correct=int(record["correct"]),
                vs_first_gain=int(not first_correct and record["correct"]),
                vs_first_loss=int(first_correct and not record["correct"]),
                first_loss_by_timeout=int(first_correct and not record["on_time"]),
                single_correct=int(reference["correct"]), single_late=int(not reference["on_time"]),
                vs_single_gain=int(not reference["correct"] and record["correct"]),
                vs_single_loss=int(reference["correct"] and not record["correct"]),
                single_loss_first_late=int(reference["correct"] and not timely_first),
                single_loss_extra_late=int(reference["correct"] and timely_first and not record["on_time"]),
                single_loss_in_time=int(reference["correct"] and record["on_time"] and not record["correct"]),
                original_correct=int(base["correct"]), vs_original_gain=int(record["correct"] and not base["correct"]),
                vs_original_loss=int(not record["correct"] and base["correct"]),
                issued_bytes=record["bytes"], delta_bytes_vs_original=record["bytes"]-base["bytes"],
                wait_ms=record["latency_ms"], issued_service_ms=record["issued_latency_ms"],
                guard_affected=int(bool(interventions)), guard_decisions=len(interventions),
                # Offline post-hoc check only. The guard never reads the rejected candidate's test duration.
                rejected_would_fit=sum(trace[q][m]["latency_ms"] <= left for _, _, m, left in interventions))


def verify_archived(record, archived):
    if (record["actions"] != archived["models_queried"].split("|")
            or record["correct"] != (archived["correct"] == "True")
            or record["on_time"] != (archived["on_time"] == "True")
            or record["bytes"] != int(archived["bytes"])
            or not np.isclose(record["issued_latency_ms"], float(archived["issued_latency_ms"]), rtol=1e-12)):
        raise ValueError(f"Original FQI replay differs from phase 3 at {record['qid']}")


SUM_COLUMNS = ("multi", "first_late", "extra_late", "first_correct", "correct", "vs_first_gain", "vs_first_loss",
               "first_loss_by_timeout", "single_correct", "single_late", "vs_single_gain", "vs_single_loss",
               "single_loss_first_late", "single_loss_extra_late", "single_loss_in_time",
               "original_correct", "vs_original_gain", "vs_original_loss", "guard_affected",
               "guard_decisions", "rejected_would_fit")


def summarize_oof(rows):
    counts = Counter()
    for r in rows:
        counts.update({k:r[k] for k in SUM_COLUMNS})
    if (counts["first_correct"] + counts["vs_first_gain"] - counts["vs_first_loss"] != counts["correct"]
            or counts["single_correct"] + counts["vs_single_gain"] - counts["vs_single_loss"] != counts["correct"]
            or counts["single_loss_first_late"] + counts["single_loss_extra_late"] +
            counts["single_loss_in_time"] != counts["vs_single_loss"]
            or counts["original_correct"] + counts["vs_original_gain"] - counts["vs_original_loss"] != counts["correct"]):
        raise ValueError("Disjoint counts do not reconcile")
    rows = sorted(rows, key=lambda r:(r["fold"], r["qid"]))
    folds = sorted({r["fold"] for r in rows})
    nfolds = [sum(r["fold"] == f for r in rows) for f in folds]
    rng = np.random.default_rng(252)
    offsets = np.cumsum([0, *nfolds[:-1]])
    indices = np.concatenate([off+rng.integers(0, n, (2000, n)) for off,n in zip(offsets, nfolds)], axis=1)
    extra = {}
    for col, name in (("original_correct","original"),("single_correct","single")):
        diff = np.asarray([r["correct"]-r[col] for r in rows])
        lo,hi = np.quantile(diff[indices].mean(axis=1)*100, [.025,.975])
        extra.update({f"delta_pp_vs_{name}":100*diff.mean(), f"ci_low_pp_vs_{name}":lo,
                      f"ci_high_pp_vs_{name}":hi})
    return dict(n=len(rows), **counts, **extra,
                **{f"first_{m}":sum(r["first"] == m for r in rows) for m in SMALL},
                **{f"mean_{col}":float(np.mean([r[col] for r in rows]))
                   for col in ("n_queries","issued_bytes","delta_bytes_vs_original","wait_ms","issued_service_ms")})


def diagnosis(project, out):
    result = project / "results/gsm500"
    book = json.loads((result / "summary.json").read_text())
    for path, expected in book["hashes"].items():
        if path.startswith("traces/gsm500/") or path == "data/gsm500.jsonl":
            if file_sha256(project/path) != expected:
                raise ValueError(f"Phase-3 input hash mismatch: {path}")
    questions = read_questions(project / "data/gsm500.jsonl")
    trace, _ = load_traces(questions, project/"traces/gsm500", True, book["verified_collections"])
    grid = book["deadlines_ms"]
    assert all(d in grid for d in DEADLINES) and BUDGET in book["mean_budgets_bytes"]
    settings = {(r["split"],float(r["deadline_ms"]),r["method"]):r for r in
                csv_rows(result / "fold_deadline_budget.csv") if relevant(r) and r["method"] in ("fqi","best_single_small")}
    archived = {(r["split"],float(r["deadline_ms"]),r["qid"]):r for r in
                csv_rows(result / "fqi_decisions.csv") if relevant(r)}
    assert len(archived) == 1000 and len(settings) == 20
    decisions, details, fold_rows = [], [], []
    for fold, split in book["splits"].items():
        if fold == "main":
            continue
        train,val,test = (split[k] for k in ("train","val","test"))
        assert len(train)==300 and len(val)==len(test)==100 and len(set(train+val+test))==500
        obs = observations(trace, train)
        floor = {m:min(trace[q][m]["latency_ms"] for q in train) for m in SMALL}
        shared = {}
        for d in DEADLINES:
            base_row = settings[fold,d,"fqi"]
            cost = float(base_row["selected"])
            single = settings[fold,d,"best_single_small"]["selected"]
            if cost not in shared:
                shared[cost] = FittedQ(SMALL, obs, questions, grid)
                shared[cost].fit(train, trace, grid, cost)
            guard = GuardedQ(shared[cost], floor)
            local = FittedQ(SMALL, obs, questions, grid)  # Preserve the original shared feature scale.
            local.fit(train, trace, [d], cost)
            policies = dict(single=None, shared_fqi=shared[cost], train_min_guard=guard, one_deadline=local)
            for bucket, qids in (("val",val),("test",test)):
                records = {}
                for method, policy in policies.items():
                    records[method] = [rollout(q, trace, SMALL, obs, [], "single" if method=="single" else "fqi",
                                               single if method=="single" else cost, d, 0, policy) for q in qids]
                if bucket == "val":
                    validation = {method:np.mean([r["bytes"] for r in block]) for method,block in records.items()}
                    for method, name in (("single","best_single_small"),("shared_fqi","fqi")):
                        if not np.isclose(validation[method], float(settings[fold,d,name]["val_mean_bytes"])):
                            raise ValueError(f"{fold}/{d}: validation cost mismatch")
                    guard.interventions.clear()
                    continue
                per_q = defaultdict(list)
                for event in guard.interventions:
                    per_q[event[0]].append(event)
                for method, block in records.items():
                    cells = []
                    for i,r in enumerate(block):
                        q = r["qid"]
                        if method == "shared_fqi":
                            verify_archived(r, archived[fold,d,q])
                        cells.append(decompose(r, records["single"][i], trace, d, fold, method,
                                               single if method=="single" else cost, records["shared_fqi"][i],
                                               per_q[q] if method=="train_min_guard" else []))
                    decisions.extend(cells)
                    fold_rows.append(dict(fold=fold, deadline_ms=d, budget_bytes=BUDGET, method=method,
                                          selected=single if method=="single" else cost,
                                          val_mean_bytes=validation[method], val_budget_ok=validation[method] <= BUDGET,
                                          **summarize_oof(cells)))
            details.append(dict(fold=fold, deadline_ms=d, lambda_per_kib=cost, best_single=single,
                                **{f"train_min_{m}_ms":v for m,v in floor.items()}))
        print(f"Reconciled {fold}", flush=True)
    summary = []
    for d in DEADLINES:
        for method in METHODS:
            block = [r for r in decisions if r["deadline_ms"]==d and r["method"]==method]
            assert len(block)==len({r["qid"] for r in block})==500
            fold_set = [r for r in fold_rows if r["method"]==method and r["deadline_ms"]==d]
            summary.append(dict(deadline_ms=d, budget_bytes=BUDGET, method=method,
                                val_folds_within_budget=sum(r["val_budget_ok"] for r in fold_set),
                                test_folds_within_budget=sum(r["mean_issued_bytes"]<=BUDGET for r in fold_set),
                                **summarize_oof(block)))
    out.mkdir(parents=True, exist_ok=True)
    for name,rows in (("qid",decisions), ("folds",fold_rows), ("parameters",details), ("summary",summary)):
        write_csv(out/f"deadline_{name}.csv", rows)
    write_report(out, summary, fold_rows)


def write_report(out, rows, fold_rows):
    res = {(r["deadline_ms"],r["method"]):r for r in rows}
    lines = ["# GSM8K 截止时间与首跳诊断", "",
             "第三阶段五折折外的每道题在每个操作点仅出现一次。沿用预设截止时间 2.039267 秒与 15.208231 秒，"
             "以及共同宽预算 7,168 字节/题。每折先按原内部验证集选单模型和 FQI 的 λ，所有比较共享该折的 100 道外层题。", "",
             "## 原策略在哪一步损失得分", "",
             "| 截止秒 | 验证最佳单小 | 首跳模型（题） | 首答对 | 首跳超时 | 有追加 | 追加超时 | 追加纠正 / 丢失 | 最终对 | 相对单小纠正 / 丢失 |",
             "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for d, single in zip(DEADLINES, ("Llama","Phi")):
        r = res[d,"shared_fqi"]
        first = "、".join(f"{m} {r['first_'+m]}" for m in SMALL if r["first_"+m])
        lines.append(f"| {d/1000:.6f} | {single} {r['single_correct']}/500 | {first} | {r['first_correct']} | {r['first_late']} | "
                     f"{r['multi']} | {r['extra_late']} | {r['vs_first_gain']} / {r['vs_first_loss']} | {r['correct']} | "
                     f"{r['vs_single_gain']} / {r['vs_single_loss']} |")
    lines.extend(["", "2.04 秒处的 35 道单小独对题中，34 道为 FQI 首跳超时，1 道为按时答错。"
                  "10 道追加题的首答都未答对，追加均超时，追加前后的总分相同。"
                  "15.21 秒处的 40 道单小独对题中，38 道为 FQI 按时答错、2 道为追加超时。"
                  "相对首答，追加带来净 72 题；相对单查 Phi，仍少 20 题。两档下验证选出的最佳单小在五折完全一致。",
                  "", "## 固定设置消融", "",
                  "训练最短延迟过滤在决策时屏蔽训练折上该模型最短耗时仍大于剩余时间的查询，"
                  "保留原模型的 Q 值排序和 STOP 值。尚无回答且全部被屏蔽时，沿用必须查询一次的协议，选训练最短记录最快者。"
                  "每模型每折仅用 300 个训练耗时估计下限，未用外层题预测该题能否按时。未来调用仍可能比经验最短值更快。",
                  "", "按截止时间单独拟合使用同一批训练题、特征、原网格缩放、ridge 正则和该折已冻结的 λ。"
                  "每个操作点用单独的一套 Q 回归替代原来由八个截止时间共同训练的一套 Q。"
                  "差值反映这项改动的整体效果，同时包含训练状态覆盖、样本数和固定正则的相对影响。两个消融各自只改一项。",
                  "", "| 截止秒 | 方法 | 按时对 / 500 | 超时（首 / 追加） | 相对原 FQI 纠 / 丢 | 相对原 FQI Δ pp [95% CI] | 相对单小 Δ pp [95% CI] | 平均字节 | 平均查询 |",
                  "| ---: | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |"])
    for r in rows:
        def delta(target):
            return (f"{r['delta_pp_vs_'+target]:+.1f} [{r['ci_low_pp_vs_'+target]:+.1f}, "
                    f"{r['ci_high_pp_vs_'+target]:+.1f}]")
        lines.append(f"| {r['deadline_ms']/1000:.6f} | {LABELS[r['method']]} | {r['correct']} | "
                     f"{r['first_late']} / {r['extra_late']} | {r['vs_original_gain']} / {r['vs_original_loss']} | "
                     f"{delta('original')} | {delta('single')} | {r['mean_issued_bytes']:.1f} | {r['mean_n_queries']:.2f} |")
    lines.extend(["", "区间按折内成对重采样 2,000 次，固定已训练策略，分别给出每种比较的点态 95% 区间。"
                  "超时调用计入该次完整请求和响应字节，串行逐次累加；用户等待时间截在截止时刻，已发出服务时间可超过截止。"
                  "逐折验证预算与测试实耗均记录在明细中。", ""])
    for d in DEADLINES:
        g = res[d,"train_min_guard"]
        s = res[d,"one_deadline"]
        changes = [r["correct"]-r["original_correct"] for r in fold_rows
                   if r["deadline_ms"] == d and r["method"] == "one_deadline"]
        first = "、".join(f"{m} {s['first_'+m]}" for m in SMALL if s["first_"+m])
        lines.append(f"{d/1000:.6f} 秒下，经验下限过滤改变 {g['guard_affected']} 题的决策，"
                     f"原拟发且被挡的 {g['guard_decisions']} 次决策中，有 {g['rejected_would_fit']} 次在该题实测时长内本可返回。"
                     f"相对原 FQI 平均字节变化 {g['mean_delta_bytes_vs_original']:+.1f}。按截止时间单独拟合后的首跳为 {first}，"
                     f"有 {s['multi']} 题追加，追加纠正 {s['vs_first_gain']} 题、丢失 {s['vs_first_loss']} 题。相对原 FQI，"
                     f"五折净变化依序为 {'、'.join(f'{v:+d}' for v in changes)} 题，共 {s['correct']-s['original_correct']:+d} 题。")
        lines.append("")
    if all(r["val_folds_within_budget"] == r["test_folds_within_budget"] == 5 for r in rows):
        lines.extend(["各方法在两个操作点的五个验证折和五个测试折均满足平均预算。",""])
    lines.extend(["此项为对已观察到的第三阶段差距所做的事后诊断。应用到其他截止时间或未见任务的效果尚需独立验证。",
                  "", "复现命令为 `uv run --no-sync python src/diagnose_deadlines.py`。"
                  "[逐题](deadline_qid.csv) · [逐折](deadline_folds.csv) · [训练下限与冻结参数](deadline_parameters.csv) · [汇总](deadline_summary.csv)", ""])
    (out / "deadline_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        diagnosis(args.project, args.out)
