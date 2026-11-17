"""R1 research pilot: switching dynamics, RBPF vs naive PF vs bank of KFs.
z_t = a_{s_t} z_{t-1} + w_t (Q_{s_t}), x_t = z_t + v_t (R=1).
Modes: s in {1,2}; a1=0.99,Q1=0.01 (calm); a2=-0.99,Q2=0.5 (wild).
Also generates ALL figures for the report."""
import numpy as np, json, sys, os, time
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
    s = np.zeros(T, int); z = np.zeros(T); x = np.zeros(T)
    sp = rng.choice(2, p=pi_s)
    zp = rng.normal(m0, np.sqrt(P0))
    for t in range(T):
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
        # sample s_t | s_{t-1}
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
    """Exact per-mode-history mixture collapsed to 2 components by merging
    same-mode components (mode-wise GPB2-style approximation)."""
    T = len(x)
    # components: (w, m, P, s)
    comps = [(pi_s[i], m0, P0, i) for i in range(2)]
    out = dict(m=np.zeros(T), P=np.zeros(T), mode_prob=np.zeros((T, 2)), logc=np.zeros(T))
    for t in range(T):
        new = []
        for (w_, m_, P_, s_) in comps:
            for j in range(2):
                mn, Pn, lc = kf_step(m_, P_, x[t], a[j], Q[j])
                wj = w_ * Ptrans[s_, j] * np.exp(lc)
                new.append((wj, mn, Pn, j))
        tot = sum(c[0] for c in new)
        out['logc'][t] = np.log(tot)
        for c in new:
            c[0] / tot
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
    rng = np.random.default_rng(MASTER)
    agg = {k: dict(z_rmse=[], mode_acc=[], nll=[]) for k in ['rbpf', 'naive', 'bank']}
    first = None
    for j in range(J):
        s, z, x = gen_switch(T, rng)
        rr = rbpf(x, 500, np.random.default_rng(MASTER + j))
        rn = naive_pf(x, 500, np.random.default_rng(MASTER + 1000 + j))
        rb = mixture_kf_bank(x)
        if j == 0:
            first = (s, z, x, rr, rn, rb)
        for name, r in [('rbpf', rr), ('naive', rn), ('bank', rb)]:
            agg[name]['z_rmse'].append(float(np.sqrt(np.mean((z - r['m']) ** 2))))
            agg[name]['mode_acc'].append(float(np.mean(r['mode_prob'].argmax(1) == s)))
            agg[name]['nll'].append(float(-np.mean(r['logc'])))
    for name in agg:
        for k in agg[name]:
            v = np.array(agg[name][k])
            agg[name][k] = [float(v.mean()), float(v.std(ddof=1) / np.sqrt(J))]
        print(name, {k: (round(v[0], 4), round(v[1], 4)) for k, v in agg[name].items()})
    json.dump(agg, open('../results/r1_results.json', 'w'), indent=1)
    s, z, x, rr, rn, rb = first
    np.savez('../fig_src/r1.npz', s=s, z=z, x=x,
             m_rbpf=rr['m'], P_rbpf=rr['P'], m_naive=rn['m'],
             m_bank=rb['m'], P_bank=rb['P'],
             mp_rbpf=rr['mode_prob'], mp_bank=rb['mode_prob'])
    print("R1 done")

if __name__ == '__main__':
    main()
