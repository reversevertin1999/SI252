"""R1 research pilot: switching dynamics, RBPF vs naive PF vs bank of KFs.
z_t = a_{s_t} z_{t-1} + w_t (Q_{s_t}), x_t = z_t + v_t (R=1).
Modes: s in {1,2}; a1=0.99,Q1=0.01 (calm); a2=-0.99,Q2=0.5 (wild).
Also generates ALL figures for the report."""
import numpy as np, json, sys, os, time, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from hw6_lib import weighted_quantiles

MASTER = 2522026

# ---------------- R1 model ----------------
a = np.array([0.99, -0.99]); Q = np.array([0.01, 0.5]); R = 1.0
Ptrans = np.array([[0.95, 0.05], [0.05, 0.95]])
pi_s = np.array([0.7, 0.3])
m0, P0 = 0.0, 1.0

def gen_switch(T, rng):
    # s_1 ~ pi_s, then Markov transitions; z_t given mode as in the model
    s = np.zeros(T, int); z = np.zeros(T); x = np.zeros(T)
    zp = rng.normal(m0, np.sqrt(P0))
    for t in range(T):
        if t == 0:
            sp = rng.choice(2, p=pi_s)      # s_1 ~ pi_s (not via a hidden s_0)
        else:
            sp = rng.choice(2, p=Ptrans[sp])
        zp = a[sp] * zp + rng.normal(0, np.sqrt(Q[sp]))
        s[t] = sp; z[t] = zp
        x[t] = zp + rng.normal(0, np.sqrt(R))
    return s, z, x

def kf_step(m, P, xt, as_, Qs, R=R, miss=False):
    mp = as_ * m; Pp = as_ ** 2 * P + Qs
    if miss:
        return mp, Pp, 0.0
    S = Pp + R; K = Pp / S
    e = xt - mp
    logc = -0.5 * (np.log(2 * np.pi * S) + e * e / S)
    return mp + K * e, (1 - K) ** 2 * Pp + K ** 2, logc

def rbpf(x, N, rng):
    """Rao-Blackwellized PF: sample modes, Kalman-update the scalar state."""
    S = np.array([rng.choice(2, p=pi_s) for _ in range(N)]) if False else rng.choice(2, p=pi_s, size=N)
    m = np.full(N, m0); P = np.full(N, P0)
    logw = np.full(N, -np.log(N))
    T = len(x)
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)),
               logc=np.zeros(T), ess=np.zeros(T))
    for t in range(T):
        # s_1 ~ pi_s; s_t | s_{t-1} ~ Ptrans for t >= 2 (no extra t=0 transition)
        if t > 0:
            S = np.array([rng.choice(2, p=Ptrans[si]) for si in S])
        logc_i = np.zeros(N)
        for i in range(N):
            m[i], P[i], lc = kf_step(m[i], P[i], x[t], a[S[i]], Q[S[i]])
            logc_i[i] = lc
        lw = logw + logc_i
        mx = lw.max(); lse = mx + np.log(np.exp(lw - mx).sum())
        logw = lw - lse; w = np.exp(logw)
        out['logc'][t] = lse
        out['m'][t] = float(np.sum(w * m)); out['P'][t] = float(np.sum(w * (m - out['m'][t]) ** 2 + w * P))
        out['P'][t] = float(np.sum(w * (P + (m - out['m'][t]) ** 2)))
        out['mode_prob'][t] = [float(np.sum(w * (S == 0))), float(np.sum(w * (S == 1)))]
        out['ess'][t] = 1.0 / np.sum(w ** 2)
        if out['ess'][t] < N / 2:
            u0 = rng.random() / N
            cum = np.cumsum(w); cum[-1] = 1.0
            anc = np.searchsorted(cum, u0 + np.arange(N) / N, side='left').clip(0, N - 1)
            S, m, P = S[anc], m[anc], P[anc]
            logw = np.full(N, -np.log(N))
    return out

def naive_pf(x, N, rng):
    T = len(x)
    s = rng.choice(2, p=pi_s, size=N)
    z = rng.normal(m0, np.sqrt(P0), N)
    logw = np.full(N, -np.log(N))
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)),
               logc=np.zeros(T), ess=np.zeros(T))
    for t in range(T):
        if t > 0:
            s = np.array([rng.choice(2, p=Ptrans[si]) for si in s])
        z = a[s] * z + rng.normal(0, np.sqrt(Q[s]))
        lw = logw - 0.5 * np.log(2 * np.pi * R) - (x[t] - z) ** 2 / (2 * R)
        mx = lw.max(); lse = mx + np.log(np.exp(lw - mx).sum())
        logw = lw - lse; w = np.exp(logw)
        out['logc'][t] = lse
        out['m'][t] = float(np.sum(w * z))
        out['P'][t] = float(np.sum(w * (z - out['m'][t]) ** 2))
        out['mode_prob'][t] = [float(np.sum(w * (s == 0))), float(np.sum(w * (s == 1)))]
        out['ess'][t] = 1.0 / np.sum(w ** 2)
        if out['ess'][t] < N / 2:
            u0 = rng.random() / N
            cum = np.cumsum(w); cum[-1] = 1.0
            anc = np.searchsorted(cum, u0 + np.arange(N) / N, side='left').clip(0, N - 1)
            s, z = s[anc], z[anc]
            logw = np.full(N, -np.log(N))
    return out

def mixture_kf_bank(x, rng=None, collapse=True, n_comp=2):
    """Deterministic per-mode-history mixture, collapsed after every step to
    two components by moment-matching within each current mode: a GPB2-style
    approximation, not an exact filter (component histories are forgotten)."""
    T = len(x)
    # components: (w, m, P, s)
    comps = [(pi_s[i], m0, P0, i) for i in range(2)]
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)), logc=np.zeros(T))
    for t in range(T):
        new = []
        for (w_, m_, P_, s_) in comps:
            for j in range(2):
                mn, Pn, lc = kf_step(m_, P_, x[t], a[j], Q[j])
                wj = w_ * pi_s[j] * np.exp(lc) if t == 0 else w_ * Ptrans[s_, j] * np.exp(lc)
                new.append((wj, mn, Pn, j))
        tot = sum(c[0] for c in new)
        out['logc'][t] = np.log(tot)
        new = [(w_ / tot, m_, P_, s_) for (w_, m_, P_, s_) in new]
        # merge per current mode j
        merged = []
        for j in range(2):
            sel = [c for c in new if c[3] == j]
            wj = sum(c[0] for c in sel)
            mj = sum(c[0] * c[1] for c in sel) / wj
            Pj = sum(c[0] * (c[2] + (c[1] - mj) ** 2) for c in sel) / wj
            merged.append((wj, mj, Pj, j))
        comps = merged
        mtot = sum(c[0] * c[1] for c in comps)
        out['m'][t] = mtot
        out['P'][t] = sum(c[0] * (c[2] + (c[1] - mtot) ** 2) for c in comps)
        out['mode_prob'][t] = [comps[0][0], comps[1][0]]
    return out

def main():
    os.makedirs('../fig', exist_ok=True)
    T, J = 200, 50
    ss = np.random.SeedSequence(MASTER)
    data_key, rbpf_key, naive_key = ss.spawn(3)
    data_rng = np.random.default_rng(data_key)
    agg = {k: dict(mse=[], mode_acc=[], nll=[], time=[], ess_lt_N10=[],
                   ess_min=[]) for k in ['rbpf', 'naive', 'bank']}
    first = None
    for j in range(J):
        s, z, x = gen_switch(T, data_rng)
        t0 = time.perf_counter(); rr = rbpf(x, 500, np.random.default_rng(rbpf_key.spawn(1)[0])); tr = time.perf_counter() - t0
        t0 = time.perf_counter(); rn = naive_pf(x, 500, np.random.default_rng(naive_key.spawn(1)[0])); tn = time.perf_counter() - t0
        t0 = time.perf_counter(); rb = mixture_kf_bank(x); tb = time.perf_counter() - t0
        if j == 0:
            first = (s, z, x, rr, rn, rb)
        for name, r, tt in [('rbpf', rr, tr), ('naive', rn, tn), ('bank', rb, tb)]:
            agg[name]['mse'].append(float(np.mean((z - r['m']) ** 2)))
            agg[name]['mode_acc'].append(float(np.mean(r['mode_prob'].argmax(1) == s)))
            agg[name]['nll'].append(float(-np.mean(r['logc'])))
            agg[name]['time'].append(tt)
            if 'ess' in r:
                agg[name]['ess_lt_N10'].append(float(np.mean(r['ess'] < 500 / 10)))
                agg[name]['ess_min'].append(float(r['ess'].min()))
            else:
                agg[name]['ess_lt_N10'].append(0.0); agg[name]['ess_min'].append(float('nan'))
    # pooled RMSE (assignment definition) + trajectory bootstrap SE
    boot = np.random.default_rng(11)
    summary = {}
    mse = {k: np.array(agg[k]['mse']) for k in agg}
    for name in agg:
        idx = boot.integers(0, J, size=(2000, J))
        v = np.sqrt(mse[name][idx].mean(axis=1))
        summary[name] = dict(
            rmse=[float(np.sqrt(mse[name].mean())), float(v.std(ddof=1))],
            mode_acc=[float(np.mean(agg[name]['mode_acc'])),
                      float(np.std(agg[name]['mode_acc'], ddof=1) / np.sqrt(J))],
            nll=[float(np.mean(agg[name]['nll'])),
                 float(np.std(agg[name]['nll'], ddof=1) / np.sqrt(J))],
            time_s=[float(np.mean(agg[name]['time']))],
            frac_steps_ess_lt_N10=[float(np.mean(agg[name]['ess_lt_N10']))],
            min_ess=[float(np.nanmin(agg[name]['ess_min']))
                     if not np.all(np.isnan(agg[name]['ess_min'])) else None])
        print(name, {k: [round(y, 4) if y is not None else None for y in x]
                     if isinstance(x, list) else (round(x, 4) if x is not None else None)
                     for k, x in summary[name].items()})
    # paired differences (shared trajectories)
    for a_, b_ in [('naive', 'rbpf'), ('bank', 'rbpf'), ('naive', 'bank')]:
        d = mse[a_] - mse[b_]
        idx = boot.integers(0, J, size=(2000, J))
        db = np.sqrt(mse[a_][idx].mean(axis=1)) - np.sqrt(mse[b_][idx].mean(axis=1))
        summary[f'd_{a_}_minus_{b_}'] = dict(
            d_rmse=[float(np.sqrt(mse[a_].mean()) - np.sqrt(mse[b_].mean())),
                    float(db.std(ddof=1))],
            d_nll=[float(np.mean(np.array(agg[a_]['nll']) - np.array(agg[b_]['nll']))),
                   float(np.std(np.array(agg[a_]['nll']) - np.array(agg[b_]['nll']), ddof=1) / math.sqrt(J))],
            d_mode_acc=[float(np.mean(np.array(agg[a_]['mode_acc']) - np.array(agg[b_]['mode_acc']))),
                        float(np.std(np.array(agg[a_]['mode_acc']) - np.array(agg[b_]['mode_acc']), ddof=1) / math.sqrt(J))])
        print(f'd({a_}-{b_})', summary[f'd_{a_}_minus_{b_}'])
    # exact small-T reference: unmerged component tree, T=10, same pi_s init;
    # bank deviation = max over ALL steps t=1..Tex (not just the terminal one)
    s0, z0, x0 = first[0], first[1], first[2]
    Tex = 10
    comps = [(pi_s[i], m0, P0, i) for i in range(2)]
    mex_t = np.zeros(Tex); Pex_t = np.zeros(Tex)
    for t in range(Tex):
        newc = []
        for (w_, m_, P_, s_) in comps:
            for j in range(2):
                mn, Pn, lc = kf_step(m_, P_, x0[t], a[j], Q[j])
                wj = w_ * pi_s[j] * np.exp(lc) if t == 0 else w_ * Ptrans[s_, j] * np.exp(lc)
                newc.append((wj, mn, Pn, j))
        tot = sum(c[0] for c in newc)
        comps = [(w_ / tot, m_, P_, s_) for (w_, m_, P_, s_) in newc]
        mex_t[t] = sum(c[0] * c[1] for c in comps)
        Pex_t[t] = sum(c[0] * (c[2] + (c[1] - mex_t[t]) ** 2) for c in comps)
    rb10 = mixture_kf_bank(x0[:Tex])
    summary['bank_vs_exact_T10'] = dict(
        max_dm=float(np.max(np.abs(rb10['m'][:Tex] - mex_t))),
        max_dP=float(np.max(np.abs(rb10['P'][:Tex] - Pex_t))),
        terminal_dm=float(abs(rb10['m'][Tex - 1] - mex_t[-1])),
        terminal_dP=float(abs(rb10['P'][Tex - 1] - Pex_t[-1])))
    print('bank vs unmerged exact (T=10, max over steps):', summary['bank_vs_exact_T10'])
    json.dump(summary, open('../results/r1_results.json', 'w'), indent=1)
    s, z, x, rr, rn, rb = first
    np.savez('../fig_src/r1.npz', s=s, z=z, x=x,
             m_rbpf=rr['m'], P_rbpf=rr['P'], m_naive=rn['m'],
             m_bank=rb['m'], P_bank=rb['P'],
             mp_rbpf=rr['mode_prob'], mp_bank=rb['mode_prob'])
    print("R1 done")

if __name__ == '__main__':
    main()
