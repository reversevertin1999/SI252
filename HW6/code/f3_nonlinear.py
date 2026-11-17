"""F3: EKF/UKF/PF on the shared nonlinear benchmark + E4 reproduction +
stress test R=0.1 + accuracy-vs-cost. Master seed 2522026."""
import numpy as np, json, math, sys, os, time
sys.path.insert(0, '.')
from hw6_lib import (ekf, ukf, bootstrap_pf, kf_run, f_t, fprime, hfun, hprime,
                     weighted_quantiles)

MASTER = 2522026
J, T = 30, 100

def gen(j, R=1.0, rng=None):
    """Generate one trajectory. Observation noise draws are standard normal
    scaled by sqrt(R) so the R=0.1 stress test shares draws."""
    z = np.zeros(T); x = np.zeros(T)
    zp = rng.normal(0, np.sqrt(5.0))
    for t in range(1, T + 1):
        zp = 0.5 * zp + 25 * zp / (1 + zp * zp) + 8 * np.cos(1.2 * t) \
            + rng.normal(0, np.sqrt(10.0))
        z[t - 1] = zp
        x[t - 1] = zp * zp / 20.0 + math.sqrt(R) * rng.normal(0, 1.0)
    return z, x

def run_all(z, x, Ns=(200, 1000, 5000), R=1.0, seed=None, want_particles=True):
    out = {}
    t0 = time.perf_counter()
    out['ekf'] = ekf(T, x, 0.0, 5.0, Q=10.0, R=R)
    out['ekf']['time'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out['ukf'] = ukf(T, x, 0.0, 5.0, Q=10.0, R=R)
    out['ukf']['time'] = time.perf_counter() - t0
    if want_particles:
        for N in Ns:
            t0 = time.perf_counter()
            pf = bootstrap_pf(x, N, 0.0, 5.0, 10.0, R, seed=seed)
            pf['time'] = time.perf_counter() - t0
            out[f'pf{N}'] = pf
    return out

def score(res, z, kind):
    err = z - res['m']
    d = dict(rmse=float(np.sqrt(np.mean(err ** 2))),
             nll=float(np.mean(res['logc'])))
    # (logc key present in all filter outputs)
    if kind == 'gauss':
        d['cover'] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(res['P'])))
        d['width'] = float(np.mean(2 * 1.96 * np.sqrt(res['P'])))
    else:
        lo = res['q025']; hi = res['q975']
        d['cover'] = float(np.mean((z >= lo) & (z <= hi)))
        d['width'] = float(np.mean(hi - lo))
        d['ess'] = float(np.mean(res['ess']))
        d['resamp_frac'] = float(np.mean(res['resampled']))
        sel = res['distinct'][res['resampled']]
        d['distinct_frac'] = float(sel.mean() / len(res['ess'])) if len(sel) else float('nan')
    d['time'] = res['time']
    return d

N = 5000  # for distinct_frac normalization inside score; set per call

def main():
    os.makedirs('../results', exist_ok=True); os.makedirs('../fig_src', exist_ok=True)
    rng = np.random.default_rng(MASTER)
    methods = ['ekf', 'ukf', 'pf200', 'pf1000', 'pf5000']
    agg = {m: dict(rmse=[], nll=[], cover=[], width=[], time=[]) for m in methods}
    first = None
    for j in range(J):
        z, x = gen(j, rng=rng)
        res = run_all(z, x, seed=MASTER + j)
        if j == 0:
            first = (z, x, res)
        for m in methods:
            kind = 'gauss' if m in ('ekf', 'ukf') else 'part'
            s = score(res[m], z, kind)
            for k in agg[m]:
                agg[m][k].append(s[k])
    summary = {}
    for m in methods:
        summary[m] = {k: [float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(J))]
                      for k, v in agg[m].items()}
        print(m, {k: (round(v[0], 4), round(v[1], 4)) for k, v in summary[m].items()})
    json.dump(summary, open('../results/f3_main.json', 'w'), indent=1)

    # ---- consistency: EKF/UKF reduce to KF for affine functions
    z, x = first[0], first[1]
    lin_f = lambda z, t: 0.7 * z          # purely linear: kf_run has no offset
    lin_fp = lambda z, t: 0.7
    lin_h = lambda z: 2.0 * z
    lin_hp = lambda z: 2.0
    re = ekf(50, x[:50], 0.2, 1.5, Q=0.3, R=0.8, f=lin_f, fp=lin_fp, hf=lin_h, hp=lin_hp)
    ru = ukf(50, x[:50], 0.2, 1.5, Q=0.3, R=0.8, f=lin_f, hf=lin_h)
    rk = kf_run(0.7, 2.0, 0.3, 0.8, 0.2, 1.5, x[:50])
    print("affine-limit max|EKF-KF| m:", np.max(np.abs(re['m'] - rk['m'])),
          "P:", np.max(np.abs(re['P'] - rk['P'])))
    print("affine-limit max|UKF-KF| m:", np.max(np.abs(ru['m'] - rk['m'])),
          "P:", np.max(np.abs(ru['P'] - rk['P'])))

    # ---- posterior shape data: E4 reproduction + dynamic t=10,25,50
    z0, x0, res0 = first
    # E4 quadrature density already computed in e4_static; regenerate quickly
    def logp(zz):
        return -0.5 * zz ** 2 - 2.0 * (1.0 - 0.5 * zz ** 2) ** 2
    zg = np.linspace(-4, 4, 1601)
    lw = logp(zg); lw -= lw.max()
    Zq = np.trapezoid(np.exp(lw), zg)
    pd = np.exp(lw) / Zq
    # PF reproduction of E4 with N=5000
    rngp = np.random.default_rng(12345)
    zp = rngp.normal(0, 1, 5000)
    logw = -0.5 * np.log(2 * np.pi * 0.25) - (1.0 - zp ** 2 / 2) ** 2 / (2 * 0.25)
    logw -= logw.max()
    wp = np.exp(logw); wp /= wp.sum()
    # dynamic: particle clouds at t=10,25,50 for the figure (re-run PF storing clouds)
    def pf_with_clouds(x, N, seed, times):
        rng = np.random.default_rng(seed)
        z = rng.normal(0, np.sqrt(5.0), N)
        logw = np.full(N, -np.log(N))
        clouds = {}
        for t in range(T):
            z = f_t(z, t + 1) + rng.normal(0, np.sqrt(10.0), N)
            lw = logw - 0.5 * np.log(2 * np.pi) - (x[t] - z ** 2 / 20) ** 2 / 2
            m_ = lw.max(); lse = m_ + np.log(np.exp(lw - m_).sum())
            logw = lw - lse; w = np.exp(logw)
            if (t + 1) in times:
                clouds[t + 1] = (z.copy(), w.copy())
            ess = 1.0 / np.sum(w ** 2)
            if ess < N / 2:
                u0 = rng.random() / N
                cum = np.cumsum(w); cum[-1] = 1.0
                anc = np.searchsorted(cum, u0 + np.arange(N) / N, side='left').clip(0, N - 1)
                z = z[anc]
                logw = np.full(N, -np.log(N))
        return clouds
    clouds = pf_with_clouds(x0, 5000, MASTER, [10, 25, 50])
    np.savez('../fig_src/f3_post.npz', zg=zg, pd=pd, zp=zp, wp=wp,
             ztrue=z0, x0=x0,
             **{f'cloud{t}': np.stack(clouds[t]) for t in [10, 25, 50]},
             m_ekf=res0['ekf']['m'], P_ekf=res0['ekf']['P'],
             m_ukf=res0['ukf']['m'], P_ukf=res0['ukf']['P'],
             m_pf=res0['pf5000']['m'], P_pf=res0['pf5000']['P'],
             q025=res0['pf5000']['q025'], q975=res0['pf5000']['q975'])
    # independent large-particle run on same data
    pf_ind = bootstrap_pf(x0, 5000, 0.0, 5.0, 10.0, 1.0, seed=999999)
    print("independent PF5000 RMSE same data:",
          float(np.sqrt(np.mean((z0 - pf_ind['m']) ** 2))),
          "vs first run:", float(np.sqrt(np.mean((z0 - res0['pf5000']['m']) ** 2))))

    # ---- (d) degeneracy stats and ESS series for pf5000 across all runs
    rng = np.random.default_rng(MASTER)
    ess_series, resamp_frac, distinct_frac, ess_lt2 = [], [], [], []
    for j in range(J):
        z, x = gen(j, rng=rng)
        pf = bootstrap_pf(x, 5000, 0.0, 5.0, 10.0, 1.0, seed=MASTER + j)
        ess_series.append(pf['ess'])
        resamp_frac.append(pf['resampled'].mean())
        sel = pf['distinct'][pf['resampled']]
        distinct_frac.append(sel.mean() / 5000 if len(sel) else np.nan)
        ess_lt2.append((pf['ess'] < 2).sum())
    np.savez('../fig_src/f3_ess.npz', ess=np.array(ess_series),
             resamp_frac=np.array(resamp_frac), distinct_frac=np.array(distinct_frac),
             ess_lt2=np.array(ess_lt2))
    print("mean resample frac:", np.mean(resamp_frac),
          "mean distinct ancestor frac:", np.nanmean(distinct_frac),
          "steps with ESS<2 per run:", np.mean(ess_lt2))

    # ---- (e) stress test R=0.1 (same trajectories and standard-normal draws)
    rng = np.random.default_rng(MASTER)
    agg2 = {m: dict(rmse=[], nll=[], cover=[], width=[], time=[]) for m in methods}
    for j in range(J):
        z, x = gen(j, R=0.1, rng=rng)
        res = run_all(z, x, R=0.1, seed=MASTER + 1000 + j)
        for m in methods:
            kind = 'gauss' if m in ('ekf', 'ukf') else 'part'
            s = score(res[m], z, kind)
            for k in agg2[m]:
                agg2[m][k].append(s[k])
    stress = {m: {k: [float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(J))]
                  for k, v in agg2[m].items()} for m in methods}
    json.dump(stress, open('../results/f3_stress.json', 'w'), indent=1)
    print("stress R=0.1:")
    for m in methods:
        print(m, {k: round(v[0], 4) for k, v in stress[m].items()})
    print("F3 done")

if __name__ == '__main__':
    main()
