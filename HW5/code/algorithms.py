"""Samplers and optimizers for the HW5 conflict graph (true structure).

Six algorithms, all reversible w.r.t. the hard-core measure

    pi_lambda(x) = lambda^{|x|} 1{x independent} / Z(lambda):

  (a)  dtmc_mh            single-site Metropolis-Hastings, discrete time
  (b1) ctmc_glauber       single-site heat-bath CTMC (baseline)
  (b2) ctmc_block         block heat-bath CTMC: resample an entire ring
                          color-class {13,15,...,23} / {14,16,...,24} at once
                          (multi-site jumps -> genuinely different generator)
  (b3) ctmc_bd            birth-death CTMC (in the writeup we PROVE this is a
                          time rescaling of Glauber - kept as the counterexample)
  (b4) ctmc_swap          triangle heat-bath CTMC: resample the occupied vertex
                          of an inner triangle {i,j,k} (or none) - moves mass
                          between MIS modes without passing through smaller sets
  (c)  simulated_annealing  DTMC-MH with lambda(t): 0.01 -> 500, three schedules

Conventions
-----------
DTMC: trace[t] = state after t steps.
CTMC: (times, states) with states[k] the state entered at times[k]; dwell time
      diff(times) belongs to states[k]; the final dwell is appended so total
      simulated time equals times[-1] - times[0].
"""
import numpy as np

from mis_lib import N, NEIGHB

RNG = np.random.default_rng

# Ring color classes for the block dynamics (outer ring, alternating).
BLOCK_ODD = tuple(range(13, 25, 2))     # {13,15,17,19,21,23}
BLOCK_EVEN = tuple(range(14, 25, 2))    # {14,16,17,...,24}
BLOCKS = (BLOCK_ODD, BLOCK_EVEN)

# Inner triangles, keyed by their smallest vertex for indexing.
TRIS = ((1, 5, 9), (2, 6, 10), (3, 7, 11), (4, 8, 12))


def random_start(rng, max_iter=200):
    """Random greedy maximal independent set."""
    x = set()
    order = list(rng.permutation(np.arange(1, N + 1)))
    for v in order:
        if not (NEIGHB[v] & x):
            x.add(int(v))
    return x


# ----------------------------------------------------------------------------
# (a) discrete-time single-site MH
# ----------------------------------------------------------------------------

def dtmc_mh(n_steps, lam, x0=None, seed=0):
    rng = RNG(seed)
    x = set(x0) if x0 is not None else random_start(rng)
    best, best_x = len(x), frozenset(x)
    trace = np.empty(n_steps + 1, dtype=np.int16)
    trace[0] = len(x)
    acc = 0
    for t in range(n_steps):
        i = int(rng.integers(1, N + 1))
        if i in x:                                  # propose removal
            x.discard(i)
            if rng.random() * lam < 1.0:            # min(1, 1/lam)
                acc += 1
            else:
                x.add(i)
        elif not (NEIGHB[i] & x):                   # propose addition
            x.add(i)
            if rng.random() < lam:                  # min(1, lam)
                acc += 1
            else:
                x.discard(i)
        # else: infeasible flip -> reject (self-loop)
        s = len(x)
        trace[t + 1] = s
        if s > best:
            best, best_x = s, frozenset(x)
    return trace, best, frozenset(best_x), acc / n_steps


# ----------------------------------------------------------------------------
# CTMC driver: exact thinning-free simulation
# ----------------------------------------------------------------------------

def _ctmc_run(n_events, x0, rng, total_rate, jump):
    """Run a CTMC; jump(x, rng) -> y (next state); total_rate(x) -> exit rate."""
    x = set(x0) if x0 is not None else random_start(rng)
    t = 0.0
    times = [0.0]
    states = [frozenset(x)]
    best, best_x = len(x), frozenset(x)
    for _ in range(n_events):
        r = total_rate(x)
        t += rng.exponential() / r
        x = jump(x, rng)
        times.append(t)
        states.append(frozenset(x))
        if len(x) > best:
            best, best_x = len(x), frozenset(x)
    return np.array(times), states, best, best_x


# ----------------------------------------------------------------------------
# (b1) single-site Glauber / heat-bath
# ----------------------------------------------------------------------------

def ctmc_glauber(n_events, lam, x0=None, seed=0):
    rng = RNG(seed)

    def total_rate(x):
        return N  # per-site rate-1 clocks

    def jump(x, rng):
        i = int(rng.integers(1, N + 1))
        free = not (NEIGHB[i] & x)
        p_on = lam / (1.0 + lam) if free else 0.0
        y = set(x)
        if rng.random() < p_on:
            y.add(i)
        else:
            y.discard(i)
        return y

    return _ctmc_run(n_events, x0, rng, total_rate, jump)


# ----------------------------------------------------------------------------
# (b2) block heat-bath on ring color classes
# ----------------------------------------------------------------------------

def ctmc_block(n_events, lam, x0=None, seed=0):
    """Block heat-bath: two ring color-class clocks (rate 1 each) resample
    all six class vertices simultaneously (multi-site jumps); a rate-24
    clock drives single-site heat-bath on the INNER vertices, keeping the
    chain irreducible. Total exit rate 26."""
    rng = RNG(seed)

    def total_rate(x):
        return 26.0

    def jump(x, rng):
        u = rng.random() * 26.0
        y = set(x)
        if u < 24.0:                       # inner single-site heat-bath
            i = 1 + int(u // 2.0)          # inner vertices 1..12 (rate 2 each)
            free = not (NEIGHB[i] & y)
            p_on = lam / (1.0 + lam) if free else 0.0
            if rng.random() < p_on:
                y.add(i)
            else:
                y.discard(i)
        else:                              # ring-class block update
            B = BLOCKS[0 if u < 25.0 else 1]
            for v in B:                    # class vertices mutually non-adjacent
                free = not (NEIGHB[v] & (y - {v}))
                p_on = lam / (1.0 + lam) if free else 0.0
                if rng.random() < p_on:
                    y.add(v)
                else:
                    y.discard(v)
        return y

    return _ctmc_run(n_events, x0, rng, total_rate, jump)


# ----------------------------------------------------------------------------
# (b3) birth-death (time rescaling of Glauber; kept as the counterexample)
# ----------------------------------------------------------------------------

def ctmc_bd(n_events, lam, x0=None, seed=0):
    rng = RNG(seed)

    def total_rate(x):
        addable = sum(1 for v in range(1, N + 1)
                      if v not in x and not (NEIGHB[v] & x))
        return lam * addable + len(x)

    def jump(x, rng):
        r = total_rate(x)
        u = rng.random() * r
        acc = 0.0
        for v in range(1, N + 1):
            if v in x:
                acc += 1.0
                if u < acc:
                    y = set(x); y.discard(v); return y
            elif not (NEIGHB[v] & x):
                acc += lam
                if u < acc:
                    y = set(x); y.add(v); return y
        return set(x)

    return _ctmc_run(n_events, x0, rng, total_rate, jump)


# ----------------------------------------------------------------------------
# (b4) triangle heat-bath (clique resampling; multi-site moves)
# ----------------------------------------------------------------------------

def ctmc_swap(n_events, lam, x0=None, seed=0):
    rng = RNG(seed)

    def total_rate(x):
        return 12.0 + len(TRIS)  # ring single-site clocks + 4 triangle clocks

    def jump(x, rng):
        u = rng.random() * (12.0 + len(TRIS))
        y = set(x)
        if u < 12.0:                       # ring single-site heat-bath (13..24)
            i = 13 + int(u)
            free = not (NEIGHB[i] & y)
            p_on = lam / (1.0 + lam) if free else 0.0
            if rng.random() < p_on:
                y.add(i)
            else:
                y.discard(i)
            return y
        T = TRIS[int(u - 12.0)]
        # Conditional law of the triangle given the rest: the triangle is a
        # clique, so at most one of its vertices can be active. Candidate
        # singleton {v} is feasible iff v's neighbors OUTSIDE T are all idle.
        choices = [()]  # empty
        for v in T:
            outside = NEIGHB[v] - set(T)
            if not (outside & x):
                choices.append((v,))
        w = np.array([1.0 if not c else lam for c in choices])
        w /= w.sum()
        pick = choices[int(rng.choice(len(choices), p=w))]
        y = set(x) - set(T)
        y |= set(pick)
        return y

    return _ctmc_run(n_events, x0, rng, total_rate, jump)


def ctmc_spokepair(n_events, lam, x0=None, seed=0):
    """(b5) Spoke-pair heat-bath: each spoke pair {i, i+12}, i=1..12, carries
    a rate-1 clock; at a ring the PAIR is resampled from its conditional law
    given the rest.  The pair is an edge (spoke), so at most one endpoint is
    active; singleton {v} is feasible iff v's neighbors OUTSIDE the pair are
    idle.  Two-site moves: {i} -> {i+12} flips both endpoints.
    Total exit rate: 12 (one clock per pair)."""
    rng = RNG(seed)

    def total_rate(x):
        return 12.0  # one rate-1 clock per spoke pair

    def jump(x, rng):
        i = 1 + int(rng.random() * 12)
        pair = (i, i + 12)
        # Conditional law of the pair given the rest: spoke is an edge, so the
        # feasible patterns are {}, {i}, {i+12}; singleton {v} feasible iff
        # v's neighbors outside the pair are all idle.
        choices = [()]
        for v in pair:
            outside = NEIGHB[v] - set(pair)
            if not (outside & x):
                choices.append((v,))
        w = np.array([1.0 if not c else lam for c in choices])
        w /= w.sum()
        pick = choices[int(rng.choice(len(choices), p=w))]
        y = set(x) - set(pair)
        y |= set(pick)
        return y

    return _ctmc_run(n_events, x0, rng, total_rate, jump)


# ----------------------------------------------------------------------------
# (c) simulated annealing
# ----------------------------------------------------------------------------

def simulated_annealing(n_steps, lam0, lam1, schedule="geo", x0=None, seed=0):
    rng = RNG(seed)
    x = set(x0) if x0 is not None else random_start(rng)
    best, best_x = len(x), frozenset(x)
    trace = np.empty(n_steps + 1, dtype=np.int16)
    trace[0] = len(x)
    for t in range(n_steps):
        u = (t + 1) / n_steps
        if schedule == "geo":
            beta = np.log(lam0) + u * (np.log(lam1) - np.log(lam0))
            lam_t = float(np.exp(beta))
        elif schedule == "linear":
            lam_t = lam0 + u * (lam1 - lam0)
        elif schedule == "slow":
            beta = np.log(lam0) + np.sqrt(u) * (np.log(lam1) - np.log(lam0))
            lam_t = float(np.exp(beta))
        else:
            raise ValueError(schedule)
        i = int(rng.integers(1, N + 1))
        if i in x:
            x.discard(i)
            if rng.random() * lam_t < 1.0:
                pass
            else:
                x.add(i)
        elif not (NEIGHB[i] & x):
            x.add(i)
            if rng.random() < lam_t:
                pass
            else:
                x.discard(i)
        s = len(x)
        trace[t + 1] = s
        if s > best:
            best, best_x = s, frozenset(x)
    return trace, best, frozenset(best_x)


# ----------------------------------------------------------------------------
# validation: time-weighted |S| distribution vs exact pmf
# ----------------------------------------------------------------------------

def _validate():
    from exact import hard_core_stats
    lam = 5.0
    pmf, *_ = hard_core_stats(lam)
    n_events = 400_000
    burn = 50_000
    print(f"validation at lambda={lam}, {n_events} events (time-weighted):")
    for name, fn in [("glauber", ctmc_glauber), ("block", ctmc_block),
                     ("bd", ctmc_bd), ("swap", ctmc_swap),
                     ("spokepair", ctmc_spokepair)]:
        times, states, _, _ = fn(n_events, lam, seed=hash(name) % 2**31)
        dw = np.diff(times)
        sizes = np.array([len(s) for s in states[:-1]])
        emp = np.bincount(sizes, weights=dw, minlength=10)[:10]
        emp /= emp.sum()
        tv = 0.5 * np.abs(emp - np.array(pmf)).sum()
        print(f"  {name:8s} TV={tv:.4f}")
    # DTMC
    tr, best, _, _ = dtmc_mh(2_000_000, lam, seed=1)
    emp = np.bincount(tr[200_000:], minlength=10)[:10].astype(float)
    emp /= emp.sum()
    tv = 0.5 * np.abs(emp - np.array(pmf)).sum()
    print(f"  dtmc_mh  TV={tv:.4f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "val":
        _validate()
    else:
        _validate()
