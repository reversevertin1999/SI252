"""Exact one-query binary stopping DP for the analytic threshold check."""

import argparse
import json
from fractions import Fraction
from pathlib import Path


# Independent response time for the final expert. Equality with the deadline
# is on time, and a request pays its entire cost even if it times out.
DELAYS = ((25, Fraction(3, 5)), (60, Fraction(3, 10)), (100, Fraction(1, 10)))


def query_value(belief, accuracy, time_left, cost):
    value = -cost
    for delay, p_delay in DELAYS:
        if delay > time_left:
            continue
        for answer in (0, 1):
            # For each observation, the terminal DP chooses the more likely
            # true class. Joint masses already include P(answer).
            joint = [
                prior * (accuracy if answer == truth else 1 - accuracy)
                for truth, prior in enumerate((1 - belief, belief))
            ]
            value += p_delay * max(joint)
    return value


def check():
    beliefs = [Fraction(i, 100) for i in range(50, 101)]
    accuracies = [Fraction(i, 100) for i in (50, 70, 85, 100)]
    costs = [Fraction(i, 100) for i in (0, 5, 20)]
    times = (0, 24, 25, 45, 59, 60, 85, 99, 100, 150)
    count = ties = query_states = mismatches = 0
    largest_difference = Fraction(0)
    examples = []
    for accuracy in accuracies:
        for cost in costs:
            for time_left in times:
                on_time = sum(p for delay, p in DELAYS if delay <= time_left)
                threshold = on_time * accuracy - cost
                for belief in beliefs:
                    query = query_value(belief, accuracy, time_left, cost)
                    analytic = on_time * max(belief, accuracy) - cost
                    largest_difference = max(largest_difference, abs(query - analytic))
                    mismatches += (query > belief) != (belief < threshold)
                    query_states += query > belief
                    ties += query == belief
                    count += 1
                if accuracy == Fraction(85, 100) and cost == Fraction(5, 100) and time_left in (0, 25, 60, 100):
                    examples.append({"remaining_ms": time_left, "on_time_probability": float(on_time),
                                     "query_if_below": float(threshold)})
    return {
        "model": "binary symmetric last expert, response and delay conditionally independent of history given truth; delay also independent of truth",
        "stop_reward": "MAP probability b; timeout reward 0; strict improvement required to query",
        "latency_pmf_ms": {delay: float(p) for delay, p in DELAYS},
        "expert_accuracies": list(map(float, accuracies)), "query_costs": list(map(float, costs)),
        "belief_grid": "0.50 through 1.00 by 0.01", "remaining_ms": list(times),
        "states_checked": count, "query_states": query_states, "stop_states": count - query_states,
        "ties_resolved_to_stop": ties, "max_absolute_query_value_error": float(largest_difference),
        "analytic_policy_mismatches": mismatches, "arithmetic": "exact rational",
        "example_q_0.85_cost_0.05": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "dp_check.json")
    args = parser.parse_args()
    result = check()
    if result["analytic_policy_mismatches"] or result["max_absolute_query_value_error"]:
        raise RuntimeError("Exact Bellman values or optimal actions differ from the analytic formula")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['states_checked']} states checked, zero policy/value discrepancies")


if __name__ == "__main__":
    main()
