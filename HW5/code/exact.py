"""Exact independent-set statistics for the HW5 conflict graph.

Computes the full independence polynomial P(x) = sum_s c_s x^s by DFS
enumeration with pruning (30,247 sets - fast), plus hard-core Gibbs
statistics at arbitrary activity lambda:

    pi_lambda(x) = lambda^{|x|} / Z(lambda),   Z = sum_x lambda^{|x|}

All quantities are exact (integer coefficients; stable log-space powers).
"""
import math
from functools import lru_cache

from mis_lib import N, NEIGHB


@lru_cache(maxsize=None)
def _poly(v, forbidden):
    """Independence polynomial of the subgraph on v..N given a frozen-out set."""
    if v > N:
        return (1,)
    # exclude v
    res = list(_poly(v + 1, forbidden))
    # include v (if allowed)
    if v not in forbidden:
        sub = _poly(v + 1, frozenset(forbidden | NEIGHB[v]))
        while len(res) < len(sub) + 1:
            res.append(0)
        for s, c in enumerate(sub):
            res[s + 1] += c
    return tuple(res)


def independence_polynomial():
    """Return coefficient vector c where c[s] = # independent sets of size s."""
    return list(_poly(1, frozenset()))


def hard_core_stats(lam):
    """(pmf over sizes 0..alpha, E|S|, P(|S|=alpha), Z, alpha) at activity lam."""
    c = independence_polynomial()
    m = max(s for s, k in enumerate(c) if k)
    logl = math.log(lam)
    logs = [math.log(k) + s * logl if k else -math.inf
            for s, k in enumerate(c)]
    mx = max(logs)
    lse = mx + math.log(sum(math.exp(t - mx) for t in logs if t > -math.inf))
    pmf = [math.exp(t - lse) if t > -math.inf else 0.0 for t in logs]
    ES = sum(s * p for s, p in enumerate(pmf))
    return pmf, ES, pmf[m], lse, m


if __name__ == "__main__":
    c = independence_polynomial()
    print("independence polynomial coefficients:")
    print({s: k for s, k in enumerate(c) if k})
    print("total IS:", sum(c), " alpha:", max(s for s, k in enumerate(c) if k))
    for lam in (1, 5, 10, 20, 50, 100, 500):
        pmf, ES, popt, Z, m = hard_core_stats(lam)
        print(f"lambda={lam:6.1f}  E|S|={ES:.3f}  P(|S|={m})={popt:.3f}  logZ={Z:.1f}")
