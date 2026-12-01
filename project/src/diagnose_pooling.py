"""Fit log-linear pools on train, fix a validation-selected primary, then open held-out outcomes."""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from evaluate import fit_temperatures, load, nbytes, tempered

REGULARIZATION = (0., .01, .1, 1., 10.)


@dataclass
class Choices:
    qids: list
    labels: list
    logps: np.ndarray
    legal: np.ndarray
    gold: np.ndarray
    member_preds: np.ndarray


def pack(trace, qids, models, temperatures):
    labels = [sorted(trace[q][models[0]]["choice_probs"]) for q in qids]
    kmax = max(map(len, labels))
    logps = np.zeros((len(qids), kmax, len(models)))
    legal = np.zeros(logps.shape[:2], dtype=bool)
    gold = np.empty(len(qids), dtype=int)
    member_preds = np.empty((len(qids), len(models)), dtype=int)
    for i, (q, options) in enumerate(zip(qids, labels)):
        gold[i] = options.index(trace[q][models[0]]["gold"])
        legal[i, :len(options)] = True
        for j, m in enumerate(models):
            r = trace[q][m]
            logps[i, :len(options), j] = np.log(tempered(r, temperatures[m]))
            member_preds[i, j] = options.index(r["pred"])
    return Choices(qids, labels, logps, legal, gold, member_preds)


def probabilities(x, legal, weights):
    logits = x @ weights
    logits[~legal] = -np.inf
    logz = logsumexp(logits, axis=1, keepdims=True)
    return logits - logz


def train_pool(x, train, alpha):
    n, _, k = x.shape
    equal = np.full(k, 1 / k)
    target_mean = x[np.arange(n), train.gold, :].mean(axis=0)
    def objective(w):
        logs = probabilities(x, train.legal, w)
        loss = -logs[np.arange(n), train.gold].mean() + .5 * alpha * np.sum((w - equal) ** 2)
        grad = np.einsum("qc,qcm->m", np.exp(logs), x) / n - target_mean + alpha * (w - equal)
        return loss, grad
    opt = minimize(objective, equal, jac=True, bounds=[(0, 1)] * k, method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                 "jac": lambda w: np.ones(k)}],
                   options={"ftol": 1e-11, "maxiter": 250})
    if not opt.success:
        raise RuntimeError(f"Nonnegative pool fit failed: {opt.message}")
    w = np.maximum(opt.x, 0)
    w[w < 1e-10] = 0
    return w / w.sum()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def choose(train, val, models, sizes=(2, 3, 5)):
    by_k, candidates = {}, []
    for k in sizes:
        for ids in combinations(range(len(models)), k):
            train_x, val_x = train.logps[:, :, ids], val.logps[:, :, ids]
            for a in REGULARIZATION:
                weights = train_pool(train_x, train, a)
                logs = probabilities(val_x, val.legal, weights)
                hit = int(sum(logs.argmax(axis=1) == val.gold))
                nll = float(-logs[np.arange(len(val.qids)), val.gold].mean())
                cfg = {"k": k, "ids": list(ids), "models": [models[j] for j in ids],
                       "alpha": a, "weights": weights.tolist(), "val_correct": hit, "val_nll": nll}
                candidates.append(cfg)
                if k not in by_k or (hit, -nll) > (by_k[k]["val_correct"], -by_k[k]["val_nll"]):
                    by_k[k] = cfg
    return by_k, candidates


def oracle_pool(x, truth, tol=1e-10):
    # Exists w in simplex with (log p_gold - log p_other) dot w >= 0 for every rival.
    # Ties are accepted, making this an optimistic representability upper bound.
    result = linprog(np.zeros(x.shape[1]), A_ub=x - x[truth], b_ub=np.full(x.shape[0], tol),
                     A_eq=np.ones((1, x.shape[1])), b_eq=[1.0], bounds=(0, 1), method="highs")
    if result.status not in (0, 2):
        raise RuntimeError(f"Oracle feasibility failed: {result.message}")
    return result.success


def holm(pvalues):
    ids = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(len(ids))
    prev = 0
    for rank, j in enumerate(ids):
        prev = max(prev, min(1, (len(ids) - rank) * pvalues[j]))
        adjusted[j] = prev
    return adjusted


def assess(test, cfg, phi_idx, resamples):
    ids = cfg["ids"]
    x = test.logps[:, :, ids]
    logs = probabilities(x, test.legal, np.asarray(cfg["weights"]))
    preds = logs.argmax(axis=1)
    correct = preds == test.gold
    phi = test.member_preds[:, phi_idx] == test.gold
    difference = correct.astype(int) - phi.astype(int)
    wins, losses = int(sum(difference == 1)), int(sum(difference == -1))
    bounds = np.quantile(difference[resamples].mean(axis=1), [.025, .975])
    selector = np.any(test.member_preds[:, ids] == test.gold[:, None], axis=1)
    oracle = (selector | correct).copy()
    for q in np.flatnonzero(~oracle):
        oracle[q] = oracle_pool(x[q, test.legal[q], :], test.gold[q])
    rows = []
    for i, q in enumerate(test.qids):
        labels = test.labels[i]
        rows.append({"qid": q, "k": cfg["k"], "gold": labels[test.gold[i]],
                     "phi_pred": labels[test.member_preds[i, phi_idx]], "phi_correct": bool(phi[i]),
                     "pool_pred": labels[preds[i]], "pool_correct": bool(correct[i]),
                     "oracle_member_correct": bool(selector[i]), "oracle_pool_can_rank_gold_first": bool(oracle[i])})
    return ({"k": cfg["k"], "members": "|".join(cfg["models"]), "alpha": cfg["alpha"],
             "weights": "|".join(f"{w:.8g}" for w in cfg["weights"]), "positive_weights": sum(w > 1e-8 for w in cfg["weights"]),
             "val_correct": cfg["val_correct"], "val_nll": cfg["val_nll"], "n": len(phi), "phi_correct": int(phi.sum()),
             "pool_correct": int(correct.sum()), "pool_nll": float(-logs[np.arange(len(phi)), test.gold].mean()),
             "pool_only_correct": wins, "phi_only_correct": losses, "delta_accuracy": float(difference.mean()),
             "delta_ci_low": float(bounds[0]), "delta_ci_high": float(bounds[1]),
             "paired_exact_p": float(binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.,
             "oracle_select_member_count": int(selector.sum()), "oracle_pool_upper_count": int(oracle.sum()),
             "pool_correct_all_member_top1_wrong": int((correct & ~selector).sum())}, rows)


def baseline_tables(dest, frozen, test, names, trace_dir, phase2_dir):
    index = json.loads((phase2_dir / "summary.json").read_text())
    if index["splits"]["test"] != test.qids or any(index["input_sha256"][name] != digest
                                                   for name, digest in frozen["source_sha256"].items()):
        raise ValueError("Phase 2 comparison differs in test questions or source file hashes")
    n = len(test.qids)
    lines = ["### 五个单小模型", "", f"按同一批 {n} 道测试题的选项预测逐题核对，假设每个模型都能及时回答。", "",
             "| 单小模型 | 答对 / 200 | 准确率 |", "|---|---:|---:|"]
    for j, m in enumerate(frozen["models"]):
        hits = int((test.member_preds[:, j] == test.gold).sum())
        lines.append(f"| {m.split('/')[-1]} | {hits} / {n} | {hits/n:.1%} |")
    raw_path = os.path.relpath(trace_dir, dest)
    table = phase2_dir / "deadline_budget.csv"
    budget = max(index["mean_budgets_bytes"])
    with table.open(newline="") as stream:
        values = {(float(r["deadline_ms"]), r["method"]): r for r in csv.DictReader(stream)
                  if float(r["budget_bytes"]) == budget}
    lines += ["", f"逐题预测和计分口径见[六模型轨迹]({raw_path})与"
              "[固定版本题库](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be)。",
              "", "### 原 FQI、最佳单小模型和 32B", "",
              f"复用第二阶段共同宽预算 {budget:,} 字节/题，表中均为 {n} 题内按时答对的题数。"
              "每个截止时间的最佳单小模型按验证集选定。", "",
              "| 截止时间（ms） | 原 FQI | 最佳单小模型 | 单 32B |",
              "|---:|---:|---|---:|"]
    for d in index["deadlines_ms"]:
        fqi, best, large = (values[d, method] for method in ("fqi", "best_single_small", "single_large"))
        if not all(int(r["test_n"]) == n and r["both_within_budget"] == "True" for r in (fqi, best, large)):
            raise ValueError(f"Missing common feasible comparator at D={d}, B={budget}")
        lines.append(f"| {d:.3f} | {fqi['test_correct_on_time']} | {best['test_correct_on_time']}（{names[best['setting']]}） | "
                     f"{large['test_correct_on_time']} |")
    lines += ["", f"截止时间、逐方法成本和配对统计见[第二阶段期限与预算表]({os.path.relpath(table, dest)})。"]
    return lines


def write_report(dest, frozen, rows, primary, trigger, test, trace_dir, phase2_dir):
    names = dict(zip(frozen["models"], ("Qwen", "Llama", "Gemma", "Phi", "Mistral")))
    lines = ["# 固定查询集合能否超过单 Phi？", "",
             f"主候选由验证集选出，查询 {primary['k']} 个模型。测试集上聚合答对 {primary['pool_correct']}/200，"
             f"单 Phi 答对 {primary['phi_correct']}/200。聚合独自答对 {primary['pool_only_correct']} 题，"
             f"Phi 独自答对 {primary['phi_only_correct']} 题。"
             + ("按预设规则启动 FQI 升级评估。" if trigger else "按预设规则沿用第二阶段 FQI。"), "",
             "| k | 验证选定的模型 | 验证答对 / 200 | 测试答对 / 200 | 聚合独对 / Phi 独对 | "
             "相对 Phi 的差及 95% 区间（百分点） | 精确 p | 平均 KiB / 题 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        members = "、".join(names[m] for m in r["members"].split("|"))
        lines.append(f"| {r['k']} | {members} | {r['val_correct']} | {r['pool_correct']} | "
                     f"{r['pool_only_correct']} / {r['phi_only_correct']} | {100*r['delta_accuracy']:+.1f} "
                     f"[{100*r['delta_ci_low']:+.1f}, {100*r['delta_ci_high']:+.1f}] | "
                     f"{r['paired_exact_p']:.3f} | {r['mean_bytes']/1024:.2f} |")
    full = rows[-1]
    lines += ["", f"单 Phi 在验证集中答对 {frozen['val_phi_correct']}/200。每个 k 都在验证集上选择子集和正则强度，"
              "主检验只看验证选出的一个 k。三种 k 的 Holm 校正 p 值和候选权重均保存在结果表。"
              "区间按题配对重采样 10,000 次。测试集复用第二阶段题目。", "",
              "### 答案互补与 oracle 上界", "",
              "| k | 固定权重答对 | 至少一个成员首选答对 | 逐题选择权重时正确选项可排第一 | 成员首选全错但固定池答对 |",
              "|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['k']} | {r['pool_correct']} | {r['oracle_select_member_count']} | "
                     f"{r['oracle_pool_upper_count']} | {r['pool_correct_all_member_top1_wrong']} |")
    lines += ["", f"五模型中至少有一个成员首选答对 {full['oracle_select_member_count']}/200 题。"
              f"逐题允许利用真值挑选非负权重时，{full['oracle_pool_upper_count']}/200 题的正确选项可居首（含并列）。"
              "这两列分别描述完美挑选成员答案及同类池化函数的空间。表中固定权重只由训练和验证题确定。", "",
              "训练先按每个模型的候选选项负对数似然选择温度，再在非负且和为 1 的约束下拟合对数概率权重。"
              "诊断假设所选模型均在答题前返回，字节按这些查询的完整请求和响应累计。", "",
              *baseline_tables(dest, frozen, test, names, trace_dir, phase2_dir), "",
              "从项目目录复现可运行以下命令。", "",
              "```bash", "CUDA_VISIBLE_DEVICES='' uv run --no-sync python src/diagnose_pooling.py", "```", "",
              "[预设判据](protocol.md) · [冻结权重与输入哈希](frozen_selection.json) · "
              "[验证候选](validation_candidates.csv) · [固定集合结果](fixed_k_test.csv) · "
              "[逐题测试预测](test_predictions.csv) · [升级判定](decision.json)"]
    (dest / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(args):
    names = ("qwen", "llama", "gemma", "phi", "mistral")
    paths = [args.trace_dir / (m + ".jsonl") for m in names]
    _, splits, trace, models = load(args.data, paths)
    if [len(splits[s]) for s in ("train", "val", "test")] != [600, 200, 200]:
        raise ValueError("Expected frozen 600/200/200 split")
    if len(models) != 5 or len([m for m in models if "phi" in m.lower()]) != 1:
        raise ValueError(f"Expected five small models, including a single Phi: {models}")
    phi_idx = next(i for i, m in enumerate(models) if "phi" in m.lower())
    train_q, val_q = splits["train"], splits["val"]
    temps = fit_temperatures(trace, train_q, models)
    train = pack(trace, train_q, models, temps)
    val = pack(trace, val_q, models, temps)
    selected, candidates = choose(train, val, models)
    primary = max(selected, key=lambda k: (selected[k]["val_correct"], -k))
    dest = args.out_dir
    dest.mkdir(parents=True, exist_ok=True)
    frozen = {"temperatures": temps, "models": models, "fixed_reference": models[phi_idx],
              "train_qids": train_q, "val_qids": val_q, "val_phi_correct": int(sum(val.gold == val.member_preds[:, phi_idx])),
              "candidates_count": len(candidates), "selected": selected, "primary_k": primary,
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.data, *paths]}}
    write_json(dest / "frozen_selection.json", frozen)
    write_csv(dest / "validation_candidates.csv", [
        {k: "|".join(map(str, v)) if isinstance(v, list) else v for k, v in cfg.items()} for cfg in candidates])

    test = pack(trace, splits["test"], models, temps)
    resamples = np.random.default_rng(252).integers(0, len(test.qids), size=(10_000, len(test.qids)))
    results, predictions = [], []
    for k, cfg in selected.items():
        summary, cases = assess(test, cfg, phi_idx, resamples)
        byte_counts = [sum(nbytes(trace[q][m]) for m in cfg["models"]) for q in test.qids]
        serial_ms = [sum(trace[q][m]["latency_ms"] for m in cfg["models"]) for q in test.qids]
        summary.update(mean_bytes=float(np.mean(byte_counts)), mean_serial_latency_ms=float(np.mean(serial_ms)))
        for case, cost, latency in zip(cases, byte_counts, serial_ms):
            case.update(bytes=cost, serial_latency_ms=latency)
        results.append(summary)
        predictions.extend(cases)
    for row, adj in zip(results, holm([r["paired_exact_p"] for r in results])):
        row.update(holm_p_across_three=float(adj), primary=row["k"] == primary)
    main_row = next(r for r in results if r["primary"])
    trigger = main_row["delta_accuracy"] > 0 and main_row["paired_exact_p"] < .05
    write_json(dest / "decision.json", {"primary_k": primary, "primary": main_row, "upgrade_fqi": trigger,
               "rule": "Positive paired difference against fixed Phi and two-sided exact McNemar p < 0.05 for the validation-selected primary; others do not trigger."})
    write_csv(dest / "fixed_k_test.csv", results)
    write_csv(dest / "test_predictions.csv", predictions)
    write_report(dest, frozen, results, main_row, trigger, test, args.trace_dir, args.phase2_dir)
    print(json.dumps({"primary_k": primary, "upgrade": trigger,
                      "tests": [{k: row[k] for k in ("k", "val_correct", "pool_correct", "phi_correct", "pool_only_correct",
                                 "phi_only_correct", "paired_exact_p", "oracle_select_member_count", "oracle_pool_upper_count")}
                                for row in results]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mmlu1000.jsonl"))
    parser.add_argument("--trace-dir", type=Path, default=Path("traces/mmlu1000"))
    parser.add_argument("--phase2-dir", type=Path, default=Path("results/mmlu1000"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3_mmlu"))
    with threadpool_limits(limits=1):
        main(parser.parse_args())
