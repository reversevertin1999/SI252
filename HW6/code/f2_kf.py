"""F2: scalar KF vs Q=0-misspecified KF vs measurement-only baseline,
VI optimization checks (spot updates + full VI filter), missing observations,
C3 exact enumeration. Master seed 2522026.

Protocol (per assignment Part F):
- one data stream per Q; the NIS, missing-data and figure computations reuse
  the stored trajectories of the main experiment (no regeneration);
- RMSE = sqrt((1/JT) sum sum (z - m)^2) pooled over trajectories and time,
  uncertainty by trajectory bootstrap; paired method differences share
  trajectories and are bootstrapped the same way;
- the missing-data measurement baseline is scored only on the commonly
  observed times (never on the hidden block);
- NEES band for the run-averaged curve uses the chi2(J)/J quantiles.
"""
import numpy as np, json, math, sys, os
sys.path.insert(0, '.')
from hw6_lib import kf_run, elbo_gauss, vi_update
from scipy.optimize import minimize, fsolve
from scipy import stats

MASTER = 2522026
J, T = 500, 100
BOOT_B = 2000
T_COMPARE = [1, 5, 20, 100]


def gen(Q, rng):
    z = np.zeros(T); x = np.zeros(T)
    zp = rng.normal(0, 1)
    for t in range(T):
        if Q > 0:
            zp = zp + rng.normal(0, np.sqrt(Q))
        x[t] = zp + rng.normal(0, 1)
        z[t] = zp
    return z, x


def pooled_rmse(mse_runs, boot_rng):
    """sqrt(mean over J,T) + trajectory-bootstrap SE."""
    mse_runs = np.asarray(mse_runs)
    rmse = float(np.sqrt(mse_runs.mean()))
    idx = boot_rng.integers(0, mse_runs.shape[0], size=(BOOT_B, mse_runs.shape[0]))
    vals = np.sqrt(mse_runs[idx].mean(axis=(1, 2)))
    return [rmse, float(vals.std(ddof=1))]


def paired_rmse(mse_a, mse_b, boot_rng):
    """Pooled RMSE difference a-b with trajectory-bootstrap SE (paired)."""
    mse_a, mse_b = np.asarray(mse_a), np.asarray(mse_b)
    point = float(np.sqrt(mse_a.mean()) - np.sqrt(mse_b.mean()))
    idx = boot_rng.integers(0, mse_a.shape[0], size=(BOOT_B, mse_a.shape[0]))
    vals = np.sqrt(mse_a[idx].mean(axis=(1, 2))) - np.sqrt(mse_b[idx].mean(axis=(1, 2)))
    return [point, float(vals.std(ddof=1))]


def scalar_stats(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))]


def vi_filter(x, Q, m0=0.0, P0=1.0, R=1.0):
    """Full filter whose measurement update solves the VI stationary equations
    E_q[grad_z (log p(x|z) + log p(z))] = 0 and dELBO/ds^2 = 0 numerically
    (fsolve), independent of the innovation-form KF update. Returns m, P."""
    m, P = m0, P0
    ms, Ps = [], []
    for t in range(len(x)):
        mp, Pp = m, P + Q
        mu0 = mp + Pp / (Pp + R) * (x[t] - mp)     # warm start only
        s20 = Pp * R / (Pp + R)

        def F(p):
            mu, s2 = p
            # d/dmu: (x - mu)/R - (mu - mp)/Pp ; d/ds2: 1/(2 s2) - 1/(2R) - 1/(2Pp)
            return [(x[t] - mu) / R - (mu - mp) / Pp,
                    1.0 / s2 - 1.0 / R - 1.0 / Pp]

        sol, info, ier, _ = fsolve(F, [mu0, s20], full_output=True, xtol=1e-14)
        assert ier == 1, f"VI stationary solve failed at t={t}: {info}"
        m, P = float(sol[0]), float(sol[1])
        ms.append(m); Ps.append(P)
    return np.array(ms), np.array(Ps)


def main():
    os.makedirs('../results', exist_ok=True); os.makedirs('../fig_src', exist_ok=True)
    boot_rng = np.random.default_rng(2026)
    # separate recorded data streams for the two Q values
    ss0, ss25 = np.random.SeedSequence(MASTER).spawn(2)
    results, first_traj = {}, {}
    stored = {}      # per-Q trajectory banks for downstream reuse
    for Q, seed in [(0.0, ss0), (0.25, ss25)]:
        rng = np.random.default_rng(seed)
        Z = np.zeros((J, T)); X = np.zeros((J, T))
        mse = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T)), 'meas': np.zeros((J, T))}
        nees = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T))}
        nis = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T))}
        cover, width, nll = {k: [] for k in mse}, {k: [] for k in mse}, {k: [] for k in mse}
        for j in range(J):
            z, x = gen(Q, rng)
            Z[j], X[j] = z, x
            if j == 0:
                first_traj[Q] = (z.copy(), x.copy())
            rk = kf_run(1, 1, Q, 1, 0, 1, x)
            r0 = kf_run(1, 1, 0.0, 1, 0, 1, x)
            for tag, r in [('kf', rk), ('kfQ0', r0)]:
                err = z - r['m']
                mse[tag][j] = err ** 2
                nees[tag][j] = err ** 2 / r['P']
                nis[tag][j] = r['e'] ** 2 / r['S']
                cover[tag].append(float(np.mean(np.abs(err) <= 1.96 * np.sqrt(r['P']))))
                width[tag].append(float(np.mean(2 * 1.96 * np.sqrt(r['P']))))
                nll[tag].append(float(-np.mean(r['logc'])))
            mse['meas'][j] = (z - x) ** 2
            cover['meas'].append(float(np.mean(np.abs(z - x) <= 1.96)))
            width['meas'].append(3.92)
            nll['meas'].append(float(-np.mean(-0.5 * np.log(2 * np.pi) - 0.5 * (z - x) ** 2)))
        stored[Q] = (Z, X, mse, nees)
        agg = {}
        for meth in mse:
            agg[meth] = dict(rmse=pooled_rmse(mse[meth], boot_rng),
                             cover=scalar_stats(cover[meth]),
                             width=scalar_stats(width[meth]),
                             nll=scalar_stats(nll[meth]))
        # paired differences (shared trajectories)
        agg['kf']['d_rmse_vs_meas'] = paired_rmse(mse['kf'], mse['meas'], boot_rng)
        agg['kfQ0']['d_rmse_vs_meas'] = paired_rmse(mse['kfQ0'], mse['meas'], boot_rng)
        agg['kfQ0']['d_rmse_vs_kf'] = paired_rmse(mse['kfQ0'], mse['kf'], boot_rng)
        # NEES/NIS run means (mean over time of per-run mean) + averaged curves
        for meth in nees:
            agg[meth]['nees_run'] = scalar_stats(nees[meth].mean(axis=1))
            agg[meth]['nis_run'] = scalar_stats(nis[meth].mean(axis=1))
            agg[meth]['nees_t'] = nees[meth].mean(axis=0).tolist()
            agg[meth]['mse_t'] = mse[meth].mean(axis=0).tolist()
        # chi2(J)/J band for the run-averaged NEES curve
        agg['nees_band_chi2_over_J'] = [float(v / J) for v in stats.chi2.ppf([0.025, 0.975], J)]
        # assignment comparison points: empirical MSE vs reported P_t
        z1, x1 = first_traj[Q]
        r_pts = kf_run(1, 1, Q, 1, 0, 1, x1)
        agg['mse_vs_P_at_t'] = {str(t): dict(mse=float(mse['kf'][:, t - 1].mean()),
                                             P=float(r_pts['P'][t - 1]),
                                             mse_kfQ0=float(mse['kfQ0'][:, t - 1].mean()))
                                for t in T_COMPARE}
        results[f'Q{Q}'] = agg
        print(f"Q={Q}: kf RMSE={agg['kf']['rmse']} kfQ0={agg['kfQ0']['rmse']} meas={agg['meas']['rmse']}")
        print(f"      kf NLL={agg['kf']['nll']} kfQ0 NLL={agg['kfQ0']['nll']}")
        print(f"      kf NEES={agg['kf']['nees_run']} NIS={agg['kf']['nis_run']}")
        print(f"      kfQ0 NEES={agg['kfQ0']['nees_run']} NIS={agg['kfQ0']['nis_run']}")
        print(f"      d(kfQ0-kf) RMSE={agg['kfQ0']['d_rmse_vs_kf']} d(kf-meas)={agg['kf']['d_rmse_vs_meas']}")
        print(f"      NEES band chi2({J})/{J}: {agg['nees_band_chi2_over_J']}")
        print(f"      MSE vs P at t: {agg['mse_vs_P_at_t']}")
    json.dump(results, open('../results/f2_main.json', 'w'), indent=1)

    # ---- (a) VI spot checks on the first trajectory of each Q
    vi_out = {}
    for Q in [0.0, 0.25]:
        z, x = first_traj[Q]
        ms, Ps, mps, Pps = [0.0], [1.0], [], []
        m, P = 0.0, 1.0
        for t in range(T):
            mp, Pp = m, P + Q
            mps.append(mp); Pps.append(Pp)
            S = Pp + 1; K = Pp / S
            m = mp + K * (x[t] - mp); P = (1 - K) ** 2 * Pp + K ** 2
            ms.append(m); Ps.append(P)
        rows = []
        for t in [1, 2, 5, 20, 60, 100]:
            mp, Pp, xt = mps[t - 1], Pps[t - 1], x[t - 1]
            mk, Pk = ms[t], Ps[t]

            def neg(p):
                return -elbo_gauss(p[0], math.exp(p[1]), mp, Pp, 1, 1, xt)

            def neg_grad(p):
                m_, s2 = p[0], math.exp(p[1])
                dm = (xt - m_) - (m_ - mp) / Pp              # h=1, R=1
                deta = 0.5 - 0.5 * s2 * (1.0 + 1.0 / Pp)      # d/d(log s^2)
                return [-dm, -deta]

            opt = minimize(neg, [mp, math.log(Pp)], jac=neg_grad, method='BFGS',
                           options=dict(gtol=1e-12))
            mv, sv2 = vi_update(mp, Pp, 1, 1, xt)
            rows.append(dict(t=t, opt_m=float(opt.x[0]), opt_s2=float(math.exp(opt.x[1])),
                             kf_m=mk, kf_P=Pk, vi_m=mv, vi_s2=sv2,
                             param_err=float(abs(opt.x[0] - mk) + abs(math.exp(opt.x[1]) - Pk)),
                             obj_err=float(abs(-opt.fun - elbo_gauss(mk, Pk, mp, Pp, 1, 1, xt))),
                             grad_res=float(np.max(np.abs(neg_grad(opt.x))))))
        vi_out[f'Q{Q}'] = rows
        worst = max(max(r['param_err'], r['obj_err'], r['grad_res']) for r in rows)
        print(f"Q={Q} VI-vs-KF worst error: {worst:.3e}")

        # full VI filter (stationary equations solved numerically) vs KF
        mv_, Pv_ = vi_filter(x, Q)
        mk_, Pk_ = kf_run(1, 1, Q, 1, 0, 1, x)['m'], kf_run(1, 1, Q, 1, 0, 1, x)['P']
        dev = dict(max_dm=float(np.max(np.abs(mv_ - mk_))),
                   max_dP=float(np.max(np.abs(Pv_ - Pk_))))
        vi_out[f'Q{Q}_full_filter'] = dev
        print(f"Q={Q} full VI filter vs KF: {dev}")

    # deliberate nonoptimal q: local evidence-ELBO-KL identity (Q=0.25, t=2)
    z, x = first_traj[0.25]
    r1 = kf_run(1, 1, 0.25, 1, 0, 1, x[:1])
    mp, Pp = r1['m'][0], r1['P'][0] + 0.25
    xt = x[1]
    q = (0.37, 0.61)
    Lq = elbo_gauss(q[0], q[1], mp, Pp, 1, 1, xt)
    S = Pp + 1
    logpx = -0.5 * (math.log(2 * math.pi * S) + (xt - mp) ** 2 / S)
    pm, pP = vi_update(mp, Pp, 1, 1, xt)
    kl = 0.5 * (math.log(pP / q[1]) + (q[1] + (q[0] - pm) ** 2) / pP - 1)
    gap = logpx - Lq - kl
    print(f"identity logp-ELBO-KL = {gap:.3e} (must be ~0)")
    json.dump(dict(vi=vi_out, identity_gap=gap), open('../results/f2_vi.json', 'w'), indent=1)

    # ---- (b) static averaging + Riccati limit checks
    z, x = first_traj[0.0]
    r0 = kf_run(1, 1, 0.0, 1, 0, 1, x)
    for t in [1, 5, 20, 100]:
        m_static = x[:t].sum() / (1.0 + t)          # m0=0,P0=1 precision weighting
        P_static = 1.0 / (1.0 + t)
        print(f"static t={t}: KF m={r0['m'][t-1]:.10f} closed-form={m_static:.10f} "
              f"dP={abs(r0['P'][t-1]-P_static):.2e}")
    z, x = first_traj[0.25]
    rq = kf_run(1, 1, 0.25, 1, 0, 1, x)
    Pstar = (math.sqrt(17) - 1) / 8
    print(f"Riccati: P_100={rq['P'][-1]:.8f} vs P*={Pstar:.8f} "
          f"K_100={rq['K'][-1]:.8f} vs K*={Pstar:.8f}")

    # ---- (c) missing observations, Q=0.25, hide 41..60 — REUSES the stored
    # positive-Q trajectories of the main experiment
    miss = np.zeros(T, bool); miss[40:60] = True
    obs = ~miss
    Z25, X25, _, _ = stored[0.25]
    mse_miss = {'kf': np.zeros((J, T)), 'kfQ0': np.zeros((J, T)),
                'meas': np.full((J, T), np.nan)}
    cover_obs = {'kf': [], 'kfQ0': [], 'meas': []}
    for j in range(J):
        z, x = Z25[j], X25[j]
        xm = np.where(miss, 0.0, x)
        rk = kf_run(1, 1, 0.25, 1, 0, 1, xm, missing=miss)
        r0 = kf_run(1, 1, 0.0, 1, 0, 1, xm, missing=miss)
        for tag, r in [('kf', rk), ('kfQ0', r0)]:
            err = z - r['m']
            mse_miss[tag][j] = err ** 2
            cover_obs[tag].append(float(np.mean(np.abs(err[obs]) <= 1.96 * np.sqrt(r['P'][obs]))))
        # measurement baseline exists only at observed times
        mse_miss['meas'][j, obs] = (z[obs] - x[obs]) ** 2
        cover_obs['meas'].append(float(np.mean(np.abs(z[obs] - x[obs]) <= 1.96)))
    agg_missing = {}
    for meth in mse_miss:
        if meth == 'meas':
            rmse_obs = pooled_rmse(mse_miss[meth][:, obs], boot_rng)
            agg_missing[meth] = dict(rmse_obs=rmse_obs, cover_obs=scalar_stats(cover_obs[meth]))
        else:
            agg_missing[meth] = dict(
                rmse_full=pooled_rmse(mse_miss[meth], boot_rng),
                rmse_block=pooled_rmse(mse_miss[meth][:, ~obs], boot_rng),
                rmse_obs=pooled_rmse(mse_miss[meth][:, obs], boot_rng),
                cover_obs=scalar_stats(cover_obs[meth]))
    print("missing-block:", json.dumps(agg_missing))
    # paired pooled differences on the observed times (all three defined there)
    agg_missing['d_kf_minus_meas_obs'] = paired_rmse(mse_miss['kf'][:, obs],
                                                     mse_miss['meas'][:, obs], boot_rng)
    agg_missing['d_kfQ0_minus_meas_obs'] = paired_rmse(mse_miss['kfQ0'][:, obs],
                                                       mse_miss['meas'][:, obs], boot_rng)
    # figure data: first positive-Q trajectory with the same mask
    z, x = first_traj[0.25]
    xm = np.where(miss, 0.0, x)
    rk = kf_run(1, 1, 0.25, 1, 0, 1, xm, missing=miss)
    r0 = kf_run(1, 1, 0.0, 1, 0, 1, xm, missing=miss)
    np.savez('../fig_src/f2_missing.npz', z=z, x=np.where(miss, np.nan, x), miss=miss,
             mk=rk['m'], Pk=rk['P'], mq=r0['m'], Pq=r0['P'])
    json.dump(agg_missing, open('../results/f2_missing.json', 'w'), indent=1)

    # ---- (d) C3 exact enumeration
    outcomes = [(-1, -2, -3), (-1, 2, 1), (1, -2, -1), (1, 2, 3)]
    Ezx = np.mean([o[0] * o[2] for o in outcomes])
    Varx = np.mean([o[2] ** 2 for o in outcomes])
    beta = float(Ezx / Varx)
    cond = {xt: float(np.mean([o[0] for o in outcomes if o[2] == xt]))
            for xt in [-3, -1, 1, 3]}
    R_L = float(np.mean([(zt - beta * xt) ** 2 for zt, _, xt in outcomes]))
    R_M = float(np.mean([(zt - cond[xt]) ** 2 for zt, _, xt in outcomes]))
    c3 = dict(beta=beta, R_L=R_L, R_M=R_M, cond_means=cond,
              orth1=float(np.mean([zt - beta * xt for zt, _, xt in outcomes])),
              orthx=float(np.mean([(zt - beta * xt) * xt for zt, _, xt in outcomes])),
              orthx2=float(np.mean([(zt - beta * xt) * xt ** 2 for zt, _, xt in outcomes])),
              orthx3=float(np.mean([(zt - beta * xt) * xt ** 3 for zt, _, xt in outcomes])))
    print("C3:", c3)
    json.dump(c3, open('../results/f2_c3.json', 'w'), indent=1)

    # ---- figure data: from the stored main-experiment arrays (no regeneration)
    _, _, mse_main, nees_main = stored[0.25]
    _, _, mse0_main, nees0_main = stored[0.0]
    P25 = kf_run(1, 1, 0.25, 1, 0, 1, first_traj[0.25][1])['P']
    P0 = kf_run(1, 1, 0.0, 1, 0, 1, first_traj[0.0][1])['P']
    np.savez('../fig_src/f2_mse.npz',
             t=np.arange(1, T + 1),
             mse25=mse_main['kf'].mean(axis=0), P25=P25,
             mse25_kfQ0=mse_main['kfQ0'].mean(axis=0), mse25_meas=mse_main['meas'].mean(axis=0),
             nees25=nees_main['kf'].mean(axis=0), nees25_kfQ0=nees_main['kfQ0'].mean(axis=0),
             mse0=mse0_main['kf'].mean(axis=0), P0=P0,
             nees0=nees0_main['kf'].mean(axis=0),
             nees_lo=stats.chi2.ppf(0.025, J) / J, nees_hi=stats.chi2.ppf(0.975, J) / J)
    print(f"chi2({J})/{J} NEES band: [{stats.chi2.ppf(0.025, J) / J:.6f}, "
          f"{stats.chi2.ppf(0.975, J) / J:.6f}]")
    print("F2 done")


if __name__ == '__main__':
    main()
