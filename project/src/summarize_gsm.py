"""Summarize the six paired GSM8K timing runs and project serial collection time."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODELS = ("qwen", "phi", "llama", "gemma", "mistral", "large")
BOOTSTRAPS = 10000
SEED = 252


def model_run(alias, qids, trace_dir, result_dir):
    stats = json.loads((result_dir / f"{alias}.stats.json").read_text())
    lines = (trace_dir / f"{alias}.jsonl").read_text().splitlines()
    rows = {r["qid"]: r for r in map(json.loads, lines)}
    if len(lines) != len(qids) or set(rows) != set(qids) or stats["questions"] != len(qids):
        raise ValueError(f"{alias}: missing or duplicated formal questions")
    if stats["task"] != "gsm8k" or stats["max_tokens"] != 512 or stats["warmup_questions"] != 10:
        raise ValueError(f"{alias}: incompatible measurement protocol")
    rows = [rows[q] for q in qids]
    if any(r["model"] != stats["model"] or r["task"] != "gsm8k" for r in rows):
        raise ValueError(f"{alias}: trace and stats model/task mismatch")
    lat_s = np.array([r["latency_ms"] / 1000 for r in rows])
    tokens = np.array([r["output_tokens"] for r in rows])
    if min(lat_s) <= 0 or min(tokens) <= 0 or max(tokens) > 512:
        raise ValueError(f"{alias}: invalid latency or token count")
    peaks = stats["gpu_process_peak_bytes_by_uuid"]
    cgroup = max(int((result_dir / f"{alias}.cgroup_peak_bytes").read_text()),
                 stats.get("cgroup_peak_bytes") or 0)
    startup = stats["total_seconds"] - stats["measured_seconds"]
    per_question = stats["measured_seconds"] / len(rows)
    metrics = {
        "alias": alias, "model": stats["model"], "revision": stats["resolved_commit"], "questions": len(rows),
        "mean_latency_s": float(lat_s.mean()), "p50_latency_s": float(np.median(lat_s)),
        "p95_latency_s": float(np.quantile(lat_s, .95)), "total_output_tokens": int(tokens.sum()),
        "mean_output_tokens": float(tokens.mean()), "p50_output_tokens": float(np.median(tokens)),
        "p95_output_tokens": float(np.quantile(tokens, .95)), "max_output_tokens": int(tokens.max()),
        "reached_512_count": int((tokens == 512).sum()),
        "stopped_by_length_count": sum(r["finish_reason"] == "max_new_tokens" for r in rows),
        "parse_valid_count": sum(r["parse_valid"] for r in rows),
        "measured_loop_seconds": stats["measured_seconds"], "loop_seconds_per_question": per_question,
        "startup_and_warmup_seconds": startup, "output_tokens_per_loop_second": float(tokens.sum()) / stats["measured_seconds"],
        "visible_devices": stats["visible_devices"], "gpu_peak_by_uuid_bytes": peaks,
        "simultaneous_process_gpu_peak_bytes": stats["gpu_process_peak_bytes"],
        "rss_peak_bytes": stats["host_process_peak_rss_bytes"], "cgroup_peak_bytes": cgroup,
    }
    return metrics, lat_s


def interval(values):
    return list(map(float, np.quantile(values, [.025, .975])))


def estimate(metrics, latencies):
    # Match qids across models to preserve question-length correlations in the total.
    draws = np.random.default_rng(SEED).integers(0, len(latencies[0]), size=(BOOTSTRAPS, len(latencies[0])))
    combined = {n: np.zeros(BOOTSTRAPS) for n in (500, 1000)}
    projections = {}
    for row, lat_s in zip(metrics, latencies):
        sample_shift = lat_s[draws].mean(axis=1) - lat_s.mean()
        per_q = row["loop_seconds_per_question"]
        row["mean_latency_bootstrap95_s"] = interval(lat_s.mean() + sample_shift)
        results = {}
        for n, total in combined.items():
            point = row["startup_and_warmup_seconds"] + n * per_q
            samples = point + n * sample_shift
            total += samples
            results[n] = {"seconds": point, "bootstrap95_s": interval(samples)}
        projections[row["alias"]] = results
    for n, samples in combined.items():
        combined[n] = {"seconds": sum(p[n]["seconds"] for p in projections.values()),
                       "bootstrap95_s": interval(samples)}
    return {
        "method": "total_seconds - measured_seconds + N * measured_seconds / 20 per model; sum across models",
        "bootstrap": {"samples": BOOTSTRAPS, "seed": SEED, "paired_resampling_unit": "same question ID across models",
                      "interval": "percentile 95%; fixed measured setup and write-loop overhead; sampled question variation only"},
        "models": projections, "six_models_serial": combined,
    }


def md_report(rows, est):
    lines = [
        "# GSM8K 串行采集耗时", "",
        "六个模型各自先运行 10 道独立预热题，再对同一组 20 道题逐题生成至 EOS 或 512 tokens。Qwen、Phi、Gemma、Mistral 和 32B 基线采用贪心解码。Llama 的历史运行继承模型默认采样参数（temperature 0.6、top-p 0.9），当时记录的是每步最高分 token 的 logprob。表中保留的是这些运行的实际耗时与输出长度。", "",
        "这批数据用于冻结后续 500 题的评估网格。截止时间沿用原始延迟，平均通信预算按六字段响应重新编码。正式采集显式指定贪心解码，并逐题验证所有生成 token 都等于相应步的 argmax。[按题重算的响应字节](../../data/gsm20_routing_costs.json)", "",
        "| 模型 | 单题均值 / P50 / P95（秒） | 输出 token 总数 / 均值 | 达到 512 / 因长度停止（题） | 循环吞吐（输出 token/s） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['mean_latency_s']:.2f} / {r['p50_latency_s']:.2f} / {r['p95_latency_s']:.2f} | "
                     f"{r['total_output_tokens']} / {r['mean_output_tokens']:.1f} | {r['reached_512_count']} / {r['stopped_by_length_count']} | "
                     f"{r['output_tokens_per_loop_second']:.1f} |")
    lines += ["", "## 内存峰值", "",
              "GPU 栏按物理卡列出此采集进程的采样显存峰值（含 CUDA 上下文）。CSV 保留完整 UUID 和字节值。主机 RSS 和整个 systemd 服务对应两种统计范围。", "",
              "| 模型 | 每卡 GPU 进程峰值（GiB，卡号为 UUID 末八位） | 主机 RSS（GiB） | 服务 cgroup（GiB） |",
              "| --- | --- | ---: | ---: |"]
    for r in rows:
        peaks = "、".join(f"{k[-8:]} {v/2**30:.2f}" for k, v in r["gpu_peak_by_uuid_bytes"].items()) or "未读到"
        lines.append(f"| {r['model']} | {peaks} | {r['rss_peak_bytes']/2**30:.2f} | {r['cgroup_peak_bytes']/2**30:.2f} |")
    lines += ["", "## 扩展到 500 或 1,000 题", "",
              "每个模型单独启动一次。估算小时数包含一次加载和 10 题预热，正式循环按实测平均每题墙钟耗时线性外推。"
              "全套耗时按六个模型串行求和。区间以同一题号为单位对 20 题配对重采样，保持各模型在相同题目上的长度相关性。", "",
              "| 模型 | 启动及预热（秒） | 正式循环（秒/题） | 500 题小时［95% 区间］ | 1,000 题小时［95% 区间］ |",
              "| --- | ---: | ---: | ---: | ---: |"]

    def hours(p):
        low, high = p["bootstrap95_s"]
        return f"{p['seconds']/3600:.2f} ［{low/3600:.2f}, {high/3600:.2f}］"

    for r in rows:
        e = est["models"][r["alias"]]
        lines.append(f"| {r['model']} | {r['startup_and_warmup_seconds']:.1f} | {r['loop_seconds_per_question']:.2f} | "
                     f"{hours(e[500])} | {hours(e[1000])} |")
    total = est["six_models_serial"]
    lines.append(f"| **六模型合计** | {sum(r['startup_and_warmup_seconds'] for r in rows):.1f} | "
                 f"{sum(r['loop_seconds_per_question'] for r in rows):.2f} | **{hours(total[500])}** | **{hours(total[1000])}** |")
    lines += ["", "单题耗时包括提示编码、逐 token 生成与响应处理。正式循环另含轨迹写盘。估算使用相同模型、提示、512-token 上限、单题批量和相近的 GPU 负载。"
              "20 题的 P95 对少数长输出敏感，95% 区间只估计抽题差异。下载、等待空闲 GPU、机器负载变化和重试会改变排期。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/gsm20.jsonl"))
    parser.add_argument("--traces", type=Path, default=Path("traces/gsm20"))
    parser.add_argument("--results", type=Path, default=Path("results/gsm20"))
    parser.add_argument("--formal", action="store_true", help="Summarize the measured 500-question run")
    args = parser.parse_args()
    qids = sorted(json.loads(s)["qid"] for s in args.data.read_text().splitlines())
    count = 500 if args.formal else 20
    if len(set(qids)) != count or len(qids) != count:
        raise ValueError(f"Expected {count} distinct questions")
    runs = [model_run(alias, qids, args.traces, args.results) for alias in MODELS]
    rows, latencies = zip(*runs)
    if args.formal:
        for row in rows:
            row["total_seconds"] = row["startup_and_warmup_seconds"] + row["measured_loop_seconds"]
            if row["cgroup_peak_bytes"] > 50_000_000_000:
                raise ValueError(f"Host memory exceeded for {row['model']}")
    else:
        est = estimate(rows, latencies)
    with (args.results / "timing.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    if not args.formal:
        (args.results / "timing.md").write_text(md_report(rows, est), encoding="utf-8")
        (args.results / "estimate.json").write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
