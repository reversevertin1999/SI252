"""Compare unrestricted first-token formatting on the same 50 pilot questions."""
from collections import Counter
import json
from math import exp
from pathlib import Path
from statistics import mean, median


def compare(alias):
    stages = (("original", Path("traces")), ("trial", Path("traces/prefix_trial")),
              ("final", Path("traces/recheck")))
    result = {}
    baseline = {}
    for stage, folder in stages:
        path = folder / f"{alias}.jsonl"
        if stage == "trial" and not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if stage == "original":
            valid = [r["generated_token"].strip() in r["choice_probs"] for r in rows]
            masses = [r["choice_mass_covered"] for r in rows]
            baseline = {r["qid"]: v for r,v in zip(rows,valid)}
        else:
            valid = [r["raw_format_valid"] for r in rows]
            masses = [r["valid_option_mass"] for r in rows]
        if len(rows) != 50 or {r["qid"] for r in rows} != set(baseline):
            raise ValueError(f"Pilot rows do not match for {alias} and {stage}")
        result[stage] = dict(n=len(rows), valid=sum(valid),
                             mass_source="observed top20 lower bound" if stage=="original" else "full vocabulary",
                             mean_mass=mean(masses), median_mass=median(masses), min_mass=min(masses),
                             under_one_pct=sum(m < 0.01 for m in masses),
                             choice_accuracy=mean(r["is_correct"] for r in rows),
                             invalid_tokens=dict(Counter(r["generated_token"] for r,v in zip(rows,valid) if not v)),
                             paired_recovered=sum(v and not baseline[r["qid"]] for r,v in zip(rows,valid)),
                             paired_lost=sum(not v and baseline[r["qid"]] for r,v in zip(rows,valid)))
        if stage == "original":
            # Known non-letter mass cannot be part of the true legal-option mass.
            # Give the unrecorded tail entirely to letters for a conservative bound.
            upper = [min(1.0, max(lo, 1.0 + 1e-5 - sum(
                exp(t["logprob"]) for t in r["top_logprobs"]
                if t["token"].strip() not in r["choice_probs"]
            ))) for r, lo in zip(rows, masses)]
            result[stage]["mean_mass_upper_bound"] = mean(upper)
    return result


if __name__ == "__main__":
    report = {m:compare(m) for m in ("phi","qwen")}
    Path("results/recheck/paired_summary.json").write_text(json.dumps(report,indent=2)+"\n")
