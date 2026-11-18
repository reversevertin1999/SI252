"""F3: EKF/UKF/PF on the shared nonlinear benchmark + E4 reproduction +
stress test R=0.1 + accuracy-vs-cost. Master seed 2522026.

Protocol (per assignment Part F):
- separate recorded streams: data from SeedSequence(MASTER).spawn, particle
  sampling via per-run spawned seeds, never reusing the data stream;
- RMSE = sqrt((1/JT) sum sum (z - m)^2) pooled over trajectories and time,
  with trajectory-bootstrap standard errors and paired method differences;
- predictive NLL = -(1/T) sum_t log c_t (positive numbers: EKF/UKF logc are
  Gaussian log densities, PF logc is the log-sum-exp incremental evidence);
- numerical failures are counted and reported.
"""
import numpy as np, json, math, sys, os, time
sys.path.insert(0, '.')
from hw6_lib import (ekf, ukf, bootstrap_pf, kf_run, f_t, fprime, hfun, hprime,
                     weighted_quantiles)

MASTER = 2522026
J, T = 30, 100
METHODS = ['ekf', 'ukf', 'pf200', 'pf1000', 'pf5000']


def h(z):
    return z * z / 20.0


def gen_std(T, rng, R=1.0):
    """One trajectory from a dedicated data stream. Observation noise is a
    standard-normal draw scaled by sqrt(R), so the R=0.1 stress test shares
    trajectories and draws with R=1."""
    z = np.zeros(T); x = np.zeros(T); vstd = np.zeros(T)
    zp = rng.normal(0, math.sqrt(5.0))
    for t in range(1, T + 1):
        zp = 0.5 * zp + 25 * zp / (1 + zp * zp) + 8 * np.cos(1.2 * t) \
            + rng.normal(0, math.sqrt(10.0))
        z[t - 1] = zp
        vstd[t - 1] = rng.normal(0, 1.0)
        x[t - 1] = zp * zp / 20.0 + math.sqrt(R) * vstd[t - 1]
    return z, x, vstd


def gen_datasets(J, T, R, data_seed):
    """All J trajectories from one spawned data stream. Returns (z, x, eps)
    where eps are the standard-normal observation-noise draws: x = h(z) +
    sqrt(R)*eps, so any R reuses the same z and eps (controlled comparison)."""
    rng = np.random.default_rng(data_seed)
    zs = np.zeros((J, T)); xs = np.zeros((J, T)); eps = np.zeros((J, T))
    for j in range(J):
        zs[j], xs[j], eps[j] = gen_std(T, rng, R)
    return zs, xs, eps


def particle_seed(rep, N):
    """Spawned particle-stream seed for repetition `rep`, particle count N.
    Disjoint from every data seed by construction (spawn key differs)."""
    return np.random.SeedSequence(entropy=MASTER, spawn_key=(2, rep, N))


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
            pf = bootstrap_pf(x, N, 0.0, 5.0, 10.0, R, seed=seed(N)
                              if callable(seed) else seed)
            pf['time'] = time.perf_counter() - t0
            out[f'pf{N}'] = pf
    return out


def failures(res, kind, N=None):
    """Count numerical failures: non-finite estimates, nonpositive variances
    (Gaussian filters), or degenerate weights (PF)."""
    nf = 0
    if not np.all(np.isfinite(res['m'])):
        nf += int(np.sum(~np.isfinite(res['m'])))
    if kind == 'gauss':
        nf += int(np.sum(~(res['P'] > 0)) if np.all(np.isfinite(res['P']))
                  else T)
    else:
        nf += int(np.sum(~np.isfinite(res['ess'])))
    return nf


def pooled(zs, est):
    """Assignment RMSE: sqrt(mean over J,T of squared error) + bootstrap SE."""
    se = np.mean((zs - est) ** 2)
    rmse = math.sqrt(se)
    return rmse, se


def boot_se(per_traj, stat=np.sqrt, B=2000, rng=None):
    rng = rng or np.random.default_rng(0)
    J = len(per_traj)
    idx = rng.integers(0, J, size=(B, J))
    vals = stat(per_traj[idx].mean(axis=1))
    return float(vals.std(ddof=1))


def main():
    os.makedirs('../results', exist_ok=True); os.makedirs('../fig_src', exist_ok=True)
    ss = np.random.SeedSequence(MASTER)
    # spawn keys: 0 = data stream (z and standard-normal noise, reused for
    # both R settings), 2 = particle streams
    data_seed_R1 = np.random.SeedSequence(entropy=MASTER, spawn_key=(0, 0))
    pseed = particle_seed

    # ---- main experiment R=1 ----
    zs, xs, eps_std = gen_datasets(J, T, 1.0, data_seed_R1)
    agg = {m: dict(mse=[], nll=[], cover=[], width=[], time=[], fails=[])
           for m in METHODS}
    first = None
    for j in range(J):
        res = run_all(zs[j], xs[j], seed=lambda N: particle_seed(j, N))
        if j == 0:
            first = (zs[j], xs[j], res)
        for m in METHODS:
            kind = 'gauss' if m in ('ekf', 'ukf') else 'part'
            r = res[m]
            err = zs[j] - r['m']
            d = dict(mse=float(np.mean(err ** 2)),
                     nll=float(-np.mean(r['logc'])),
                     fails=failures(r, kind))
            if kind == 'gauss':
                d['cover'] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(r['P'])))
                d['width'] = float(np.mean(2 * 1.96 * np.sqrt(r['P'])))
            else:
                lo, hi = r['q025'], r['q975']
                d['cover'] = float(np.mean((zs[j] >= lo) & (zs[j] <= hi)))
                d['width'] = float(np.mean(hi - lo))
            d['time'] = r['time']
            for k in agg[m]:
                agg[m][k].append(d[k])

    summary = {}
    boot_rng = np.random.default_rng(7)
    for m in METHODS:
        mse = np.array(agg[m]['mse'])
        rmse = math.sqrt(mse.mean())
        summary[m] = dict(
            rmse=[rmse, boot_se(mse, rng=boot_rng)],
            nll=[float(np.mean(agg[m]['nll'])),
                 float(np.std(agg[m]['nll'], ddof=1) / math.sqrt(J))],
            cover=[float(np.mean(agg[m]['cover'])), float(np.std(agg[m]['cover'], ddof=1) / math.sqrt(J))],
            width=[float(np.mean(agg[m]['width'])), float(np.std(agg[m]['width'], ddof=1) / math.sqrt(J))],
            time=[float(np.mean(agg[m]['time']))],
            fails=int(sum(agg[m]['fails'])))
        print(m, {k: [round(x, 4) for x in v] if isinstance(v, list) else v
                  for k, v in summary[m].items()})

    # paired differences vs PF-5000 (the strongest method): same trajectories,
    # per-trajectory MSE and NLL differences with bootstrap / MC standard errors
    paired = {}
    a_pf = np.array(agg['pf5000']['mse'])
    for m in METHODS:
        if m == 'pf5000':
            continue
        a_m = np.array(agg[m]['mse'])
        idx = boot_rng.integers(0, J, size=(2000, J))
        d_rmse_boot = np.sqrt(a_m[idx].mean(axis=1)) - np.sqrt(a_pf[idx].mean(axis=1))
        dm = a_m - a_pf
        dn = np.array(agg[m]['nll']) - np.array(agg['pf5000']['nll'])
        paired[m] = dict(
            d_rmse=[float(math.sqrt(a_m.mean()) - math.sqrt(a_pf.mean())),
                    float(d_rmse_boot.std(ddof=1))],
            d_mse=[float(dm.mean()), float(dm.std(ddof=1) / math.sqrt(J))],
            d_nll=[float(dn.mean()), float(dn.std(ddof=1) / math.sqrt(J))])
    summary['paired_vs_pf5000'] = paired
    json.dump(summary, open('../results/f3_main.json', 'w'), indent=1)

    # ---- consistency: EKF/UKF reduce to KF for affine functions ----
    x0 = xs[0]
    lin_f = lambda z, t: 0.7 * z
    lin_fp = lambda z, t: 0.7
    lin_h = lambda z: 2.0 * z
    lin_hp = lambda z: 2.0
    re = ekf(50, x0[:50], 0.2, 1.5, Q=0.3, R=0.8, f=lin_f, fp=lin_fp, hf=lin_h, hp=lin_hp)
    ru = ukf(50, x0[:50], 0.2, 1.5, Q=0.3, R=0.8, f=lin_f, hf=lin_h)
    rk = kf_run(0.7, 2.0, 0.3, 0.8, 0.2, 1.5, x0[:50])
    print("affine-limit max|EKF-KF| m:", np.max(np.abs(re['m'] - rk['m'])),
          "P:", np.max(np.abs(re['P'] - rk['P'])))
    print("affine-limit max|UKF-KF| m:", np.max(np.abs(ru['m'] - rk['m'])),
          "P:", np.max(np.abs(ru['P'] - rk['P'])))

    # ---- posterior shape data: E4 reproduction + dynamic t=10,25,50 ----
    z0 = zs[0]
    def logp(zz):
        return -0.5 * zz ** 2 - 2.0 * (1.0 - 0.5 * zz ** 2) ** 2
    zg = np.linspace(-4, 4, 1601)
    lw = logp(zg); lw -= lw.max()
    Zq = np.trapezoid(np.exp(lw), zg)
    pd = np.exp(lw) / Zq
    # PF reproduction of E4 with N=5000 (own stream)
    rngp = np.random.default_rng(np.random.SeedSequence(entropy=MASTER, spawn_key=(2, 999, 5000)))
    zp = rngp.normal(0, 1, 5000)
    logw = -0.5 * np.log(2 * np.pi * 0.25) - (1.0 - zp ** 2 / 2) ** 2 / (2 * 0.25)
    logw -= logw.max()
    wp = np.exp(logw); wp /= wp.sum()
    # dynamic: particle clouds at t=10,25,50 (spawned stream)
    def pf_with_clouds(x, N, seed_seq, times):
        rng = np.random.default_rng(seed_seq)
        z = rng.normal(0, math.sqrt(5.0), N)
        logw = np.full(N, -math.log(N))
        clouds = {}
        for t in range(T):
            z = f_t(z, t + 1) + rng.normal(0, math.sqrt(10.0), N)
            lw = logw - 0.5 * np.log(2 * math.pi) - (x[t] - z ** 2 / 20) ** 2 / 2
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
                logw = np.full(N, -math.log(N))
        return clouds
    clouds = pf_with_clouds(x0, 5000, np.random.SeedSequence(entropy=MASTER, spawn_key=(2, 1000, 5000)), [10, 25, 50])
    np.savez('../fig_src/f3_post.npz', zg=zg, pd=pd, zp=zp, wp=wp,
             ztrue=z0, x0=x0,
             **{f'cloud{t}': np.stack(clouds[t]) for t in [10, 25, 50]},
             m_ekf=first[2]['ekf']['m'], P_ekf=first[2]['ekf']['P'],
             m_ukf=first[2]['ukf']['m'], P_ukf=first[2]['ukf']['P'],
             m_pf=first[2]['pf5000']['m'], P_pf=first[2]['pf5000']['P'],
             q025=first[2]['pf5000']['q025'], q975=first[2]['pf5000']['q975'])
    # independent large-particle run on same data (different spawned stream)
    pf_ind = bootstrap_pf(x0, 5000, 0.0, 5.0, 10.0, 1.0,
                          seed=particle_seed(9999, 5000))
    r1_ = float(np.sqrt(np.mean((z0 - first[2]['pf5000']['m']) ** 2)))
    r2_ = float(np.sqrt(np.mean((z0 - pf_ind['m']) ** 2)))
    print("independent PF5000 RMSE same data:", r2_, "vs first run:", r1_)
    summary['indep_pf5000_traj0'] = [r1_, r2_]
    json.dump(summary, open('../results/f3_main.json', 'w'), indent=1)

    # ---- (d) degeneracy stats and ESS series for pf5000 across all runs ----
    ess_series, resamp_frac, distinct_frac, ess_lt2 = [], [], [], []
    for j in range(J):
        pf = bootstrap_pf(xs[j], 5000, 0.0, 5.0, 10.0, 1.0,
                          seed=particle_seed(j, 5000))
        ess_series.append(pf['ess'])
        resamp_frac.append(pf['resampled'].mean())
        sel = pf['distinct'][pf['resampled']]
        distinct_frac.append(sel.mean() / 5000 if len(sel) else np.nan)
        ess_lt2.append((pf['ess'] < 2).sum())
    np.savez('../fig_src/f3_ess.npz', ess=np.array(ess_series),
             resamp_frac=np.array(resamp_frac), distinct_frac=np.array(distinct_frac),
             ess_lt2=np.array(ess_lt2))
    print("mean ESS:", np.mean(ess_series), f"({np.mean(ess_series)/5000:.1%} of N)",
          "mean resample frac:", np.mean(resamp_frac),
          "mean distinct ancestor frac (per resampled step):", np.nanmean(distinct_frac),
          "steps with ESS<2 per run:", np.mean(ess_lt2))

    # ---- (e) stress test R=0.1: controlled -- same latent z and same
    # standard-normal noise draws as R=1; only R changes (x = h(z) + sqrt(R)*eps)
    zs2 = zs.copy()
    xs2 = h(zs) + math.sqrt(0.1) * eps_std
    agg2 = {m: dict(mse=[], nll=[], cover=[], width=[], time=[], fails=[]) for m in METHODS}
    for j in range(J):
        res = run_all(zs2[j], xs2[j], R=0.1,
                      seed=lambda N: particle_seed(5000 + j, N))
        for m in METHODS:
            kind = 'gauss' if m in ('ekf', 'ukf') else 'part'
            r = res[m]
            err = zs2[j] - r['m']
            d = dict(mse=float(np.mean(err ** 2)),
                     nll=float(-np.mean(r['logc'])),
                     fails=failures(r, kind))
            if kind == 'gauss':
                d['cover'] = float(np.mean(np.abs(err) <= 1.96 * np.sqrt(r['P'])))
                d['width'] = float(np.mean(2 * 1.96 * np.sqrt(r['P'])))
            else:
                lo, hi = r['q025'], r['q975']
                d['cover'] = float(np.mean((zs2[j] >= lo) & (zs2[j] <= hi)))
                d['width'] = float(np.mean(hi - lo))
            d['time'] = r['time']
            for k in agg2[m]:
                agg2[m][k].append(d[k])
    stress = {}
    for m in METHODS:
        mse = np.array(agg2[m]['mse'])
        stress[m] = dict(
            rmse=[math.sqrt(mse.mean()), boot_se(mse, rng=boot_rng)],
            nll=[float(np.mean(agg2[m]['nll'])),
                 float(np.std(agg2[m]['nll'], ddof=1) / math.sqrt(J))],
            cover=[float(np.mean(agg2[m]['cover'])),
                   float(np.std(agg2[m]['cover'], ddof=1) / math.sqrt(J))],
            width=[float(np.mean(agg2[m]['width'])),
                   float(np.std(agg2[m]['width'], ddof=1) / math.sqrt(J))],
            time=[float(np.mean(agg2[m]['time']))],
            fails=int(sum(agg2[m]['fails'])))
        print("stress", m, {k: [round(x, 4) for x in v] if isinstance(v, list) else v
                           for k, v in stress[m].items()})
    # cross-R paired differences (same latent z and noise draws, only R changes):
    # d = metric(R=0.1) - metric(R=1), per trajectory
    cross_R = {}
    xseed = np.random.default_rng(20261118)   # fixed seed for reproducible bootstrap SEs
    for m in METHODS:
        a_hi = np.array(agg2[m]['mse'])
        a_lo = np.array(agg[m]['mse'])
        dm = a_hi - a_lo                       # per-trajectory MSE diff
        dn = np.array(agg2[m]['nll']) - np.array(agg[m]['nll'])
        # paired bootstrap over trajectories: resample indices jointly, RMSE diff per resample
        idx = xseed.integers(0, J, size=(20000, J))
        d_rmse_boot = np.sqrt(a_hi[idx].mean(axis=1)) - np.sqrt(a_lo[idx].mean(axis=1))
        cross_R[m] = dict(
            d_rmse=[float(math.sqrt(a_hi.mean()) - math.sqrt(a_lo.mean())),
                    float(d_rmse_boot.std(ddof=1))],
            d_mse=[float(dm.mean()), float(dm.std(ddof=1) / math.sqrt(J))],
            d_nll=[float(dn.mean()), float(dn.std(ddof=1) / math.sqrt(J))])
    stress['cross_R_paired'] = cross_R
    print("cross-R paired (stress - main):",
          {m: {k: [round(x, 4) for x in v] for k, v in d.items()} for m, d in cross_R.items()})
    # stress degeneracy stats for pf200/pf5000
    for NN in (200, 5000):
        esss, rf, dfr, lt2 = [], [], [], []
        for j in range(J):
            pf = bootstrap_pf(xs2[j], NN, 0.0, 5.0, 10.0, 0.1,
                              seed=particle_seed(7000 + j, NN))
            esss.append(pf['ess']); rf.append(pf['resampled'].mean())
            sel = pf['distinct'][pf['resampled']]
            dfr.append(sel.mean() / NN if len(sel) else np.nan)
            lt2.append((pf['ess'] < 2).sum())
        stress[f'pf{NN}_degen'] = dict(mean_ess=[float(np.mean(esss)), float(np.mean(esss) / NN)],
                                       resamp_frac=float(np.mean(rf)),
                                       distinct_frac=float(np.nanmean(dfr)),
                                       ess_lt2_per_run=float(np.mean(lt2)))
        print(f"stress pf{NN} degeneracy:", stress[f'pf{NN}_degen'])
    json.dump(stress, open('../results/f3_stress.json', 'w'), indent=1)
    print("F3 done")


if __name__ == '__main__':
    main()
