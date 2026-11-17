"""F2: scalar KF vs Q=0-misspecified KF vs measurement-only baseline,
VI optimization checks, missing observations, C3 exact enumeration."""
import numpy as np, json, math, sys, os
sys.path.insert(0, '.')
from hw6_lib import kf_run, elbo_gauss, vi_update
from scipy.optimize import minimize
from scipy import stats

MASTER = 2522026
J, T = 500, 100

def gen(Q, rng):
    z = np.zeros(T); x = np.zeros(T)
    zp = rng.normal(0, 1)
    for t in range(T):
        if Q > 0:
            zp = zp + rng.normal(0, np.sqrt(Q))
        x[t] = zp + rng.normal(0, 1)
        z[t] = zp
    return z, x

def summarize(m, P, z, logc=None, missing=None):
    err = z - m
    obs = ~missing if missing is not None else np.ones(T, bool)
    out = dict(mse_t=(err ** 2),
               nees=(err ** 2 / P),
               cover=float(np.mean(np.abs(err[obs]) <= 1.96 * np.sqrt(P[obs]))),
               width=float(np.mean(2 * 1.96 * np.sqrt(P[obs]))))
    out['rmse'] = float(np.sqrt(np.nanmean(err ** 2)))
    out['rmse_obs'] = float(np.sqrt(np.mean(err[obs] ** 2)))
    if missing is not None:
        out['rmse_block'] = float(np.sqrt(np.mean(err[~obs] ** 2))) if (~obs).any() else np.nan
    out['nll'] = float(-np.mean(logc[obs])) if logc is not None else np.nan
    return out

def msea(runs, key):
    v = np.array([r[key] for r in runs])
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]

def main():
    os.makedirs('../results', exist_ok=True); os.makedirs('../fig_src', exist_ok=True)
    rng = np.random.default_rng(MASTER)
    results, first_traj = {}, {}
    for Q in [0.0, 0.25]:
        runs = {'kf': [], 'kfQ0': [], 'meas': []}
        for j in range(J):
            z, x = gen(Q, rng)
            if j == 0:
                first_traj[Q] = (z.copy(), x.copy())
            rk = kf_run(1, 1, Q, 1, 0, 1, x)
            r0 = kf_run(1, 1, 0.0, 1, 0, 1, x)
            runs['kf'].append(summarize(rk['m'], rk['P'], z, rk['logc']))
            runs['kfQ0'].append(summarize(r0['m'], r0['P'], z, r0['logc']))
            assert not np.isnan(rk['e']).any()
            runs['meas'].append(summarize(x, np.ones(T), z))
        agg = {}
        for meth in runs:
            agg[meth] = {}
            for key in ['rmse', 'cover', 'width', 'nll']:
                vals = [r[key] for r in runs[meth]]
                agg[meth][key] = [float(np.mean(vals)),
                                  float(np.std(vals, ddof=1) / np.sqrt(J))]
            # NEES summarized separately below (it is a vector per run)
            agg[meth]['nees_t'] = [float(np.mean([runs[meth][j]['nees'][t] for j in range(J)]))
                                   for t in range(T)]
            agg[meth]['mse_t'] = [float(np.mean([runs[meth][j]['mse_t'][t] for j in range(J)]))
                                  for t in range(T)]
            # paired vs measurement-only RMSE per run
            if meth != 'meas':
                d = np.array([runs[meth][j]['rmse'] - runs['meas'][j]['rmse'] for j in range(J)])
                agg[meth]['rmse_paired_vs_meas'] = [float(d.mean()),
                                                    float(d.std(ddof=1) / np.sqrt(J))]
        # NEES mean and MC se across runs (mean over time of per-run mean)
        for meth in runs:
            nm = [float(np.mean(runs[meth][j]['nees'])) for j in range(J)]
            agg[meth]['nees_run'] = [float(np.mean(nm)), float(np.std(nm, ddof=1) / np.sqrt(J))]
        # NIS from innovation form (identical e,S streams as filters above)
        rng_nis = np.random.default_rng(MASTER)
        for meth, Qf in [('kf', Q), ('kfQ0', 0.0)]:
            nis_runs = []
            for j in range(J):
                zz, xx = gen(Q, rng_nis)
                rr = kf_run(1, 1, Qf, 1, 0, 1, xx)
                nis_runs.append(np.nanmean(rr['e'] ** 2 / rr['S']))
            agg[meth]['nis_run'] = [float(np.mean(nis_runs)),
                                    float(np.std(nis_runs, ddof=1) / np.sqrt(J))]
        results[f'Q{Q}'] = agg
        print(f"Q={Q}: kf RMSE={agg['kf']['rmse']} kfQ0={agg['kfQ0']['rmse']} meas={agg['meas']['rmse']}")
        print(f"      kf NLL={agg['kf']['nll']} kfQ0 NLL={agg['kfQ0']['nll']}")
        print(f"      kf cover={agg['kf']['cover']} kfQ0 cover={agg['kfQ0']['cover']} meas cover={agg['meas']['cover']}")
        print(f"      kf NEES={agg['kf']['nees_run']} kfQ0 NEES={agg['kfQ0']['nees_run']}")
    json.dump(results, open('../results/f2_main.json', 'w'), indent=1)

    # ---- (a) VI optimization checks on the first trajectory of each Q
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
    # deliberate nonoptimal q: local evidence-ELBO-KL identity (Q=0.25, t=2)
    z, x = first_traj[0.25]
    mp = 0.0 + 0.0 + 1.0 * 0.0            # m1 after x1? recompute honestly:
    r1 = kf_run(1, 1, 0.25, 1, 0, 1, x[:1])
    mp, Pp = r1['m'][0], 0.25 + 1.0       # predictive into t=2 uses P1
    mp = r1['m'][0]; Pp = r1['P'][0] + 0.25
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

    # ---- (c) missing observations, Q=0.25, hide 41..60
    miss = np.zeros(T, bool); miss[40:60] = True
    rng = np.random.default_rng(MASTER)
    missing_runs = {'kf': [], 'kfQ0': [], 'meas': []}
    for j in range(J):
        z, x = gen(0.25, rng)
        xm = np.where(miss, 0.0, x)
        rk = kf_run(1, 1, 0.25, 1, 0, 1, xm, missing=miss)
        r0 = kf_run(1, 1, 0.0, 1, 0, 1, xm, missing=miss)
        missing_runs['kf'].append(summarize(rk['m'], rk['P'], z, rk['logc'], miss))
        missing_runs['kfQ0'].append(summarize(r0['m'], r0['P'], z, r0['logc'], miss))
        mm = dict(mse_t=np.where(miss, np.nan, (z - x) ** 2),
                  nees=np.full(T, np.nan), cover=np.nan, width=np.nan,
                  rmse=np.nan, nll=np.nan)
        obs = ~miss
        mm['cover'] = float(np.mean(np.abs(z[obs] - x[obs]) <= 1.96))
        mm['rmse_obs'] = float(np.sqrt(np.mean((z - x)[obs] ** 2)))
        mm['rmse_block'] = float(np.sqrt(np.mean((z - x)[~obs] ** 2)))
        mm['rmse'] = float(np.sqrt(np.mean((z - x) ** 2)))
        missing_runs['meas'].append(mm)
    agg_missing = {}
    for meth in missing_runs:
        agg_missing[meth] = {k: msea(missing_runs[meth], k)
                             for k in ['rmse_obs', 'rmse_block', 'cover']}
    print("missing-block:", json.dumps(agg_missing))
    # figure data: first missing-data trajectory with uncertainty
    rng = np.random.default_rng(MASTER)
    z, x = gen(0.25, rng)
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

    # ---- figure data: MSE vs P, NEES bands, both Q
    fig = {}
    for Q in [0.0, 0.25]:
        rng2 = np.random.default_rng(MASTER)
        mses = np.zeros((J, T)); Ps = np.zeros((J, T)); nees = np.zeros((J, T))
        nlls = []
        for j in range(J):
            zz, xx = gen(Q, rng2)
            r = kf_run(1, 1, Q, 1, 0, 1, xx)
            mses[j] = (zz - r['m']) ** 2; Ps[j] = r['P']
            nees[j] = (zz - r['m']) ** 2 / r['P']
            nlls.append(-np.mean(r['logc']))
        fig[f'Q{Q}'] = dict(mse_t=mses.mean(axis=0).tolist(), P_t=Ps.mean(axis=0).tolist(),
                            nees_mean=nees.mean(axis=0).tolist(),
                            nees_lo=[float(np.quantile(nees[:, t], 0.025)) for t in range(T)],
                            nees_hi=[float(np.quantile(nees[:, t], 0.975)) for t in range(T)],
                            nll=[float(np.mean(nlls)), float(np.std(nlls, ddof=1) / np.sqrt(J))])
    np.savez('../fig_src/f2_mse.npz',
             **{f'Q{Q}': json.dumps(fig[f'Q{Q}']) for Q in [0.0, 0.25]})
    lo, hi = stats.chi2.ppf([0.025, 0.975], 1)
    se = stats.chi2.std(1) / math.sqrt(J)
    print(f"chi2_1 single-run 95% band [{lo:.4f},{hi:.4f}]; mean-over-J 95% halfwidth {1.96*se:.4f}")
    print("F2 done")

if __name__ == '__main__':
    main()
