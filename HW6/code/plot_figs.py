"""Produce all report figures from fig_src/*.npz into ../fig/."""
import numpy as np, json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

FIG = '../fig'
SRC = '../fig_src'
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'figure.dpi': 150, 'savefig.bbox': 'tight'})

# ---------- F1: EM learning curves ----------
d = np.load(f'{SRC}/f1_curves.npz', allow_pickle=True)
curves = d['curves']
fig, ax = plt.subplots(figsize=(6, 3.2))
for s in range(len(curves)):
    ax.plot(curves[s], lw=1, alpha=.8, label=f'start {s+1}')
ax.set(xlabel='EM iteration', ylabel='train log-likelihood',
       title='F1(b): EM on dataset 0, five random starts')
ax.legend(fontsize=7)
fig.savefig(f'{FIG}/f1_curves.png')
plt.close(fig)

# ---------- F2: MSE vs P, both Q; NEES band ----------
d = np.load(f'{SRC}/f2_mse.npz', allow_pickle=True)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for Q, c in [(0.0, 'C0'), (0.25, 'C1')]:
    v = json.loads(str(d[f'Q{Q}']))
    axes[0].plot(v['P_t'], v['mse_t'], color=c, label=f'Q={Q}: realized MSE')
    axes[0].plot(v['P_t'], v['P_t'], '--', color=c, lw=1, alpha=.7, label=f'Q={Q}: filter variance')
    axes[1].plot(v['nees_mean'], color=c, label=f'Q={Q}: mean NEES')
    lo, hi = np.array(v['nees_lo']), np.array(v['nees_hi'])
    axes[1].fill_between(range(len(lo)), lo, hi, color=c, alpha=.2)
ch = stats.chi2.ppf([.025, .975], 1)
axes[1].axhline(ch[0], color='k', lw=.8, ls=':'); axes[1].axhline(ch[1], color='k', lw=.8, ls=':')
axes[0].set(xlabel='t', ylabel='MSE / variance', title='F2: realized MSE vs reported variance')
axes[0].legend(fontsize=7)
axes[1].set(xlabel='t', ylabel='NEES', title='F2: NEES with MC 95% band and $\\chi^2_1$ limits')
axes[1].legend(fontsize=7)
fig.savefig(f'{FIG}/f2_mse.png')
plt.close(fig)

# ---------- F2: missing observations ----------
d = np.load(f'{SRC}/f2_missing.npz')
fig, ax = plt.subplots(figsize=(9, 3.0))
t = np.arange(len(d['z']))
ax.fill_between(t, d['mk'] - 1.96 * np.sqrt(d['Pk']), d['mk'] + 1.96 * np.sqrt(d['Pk']),
                color='C0', alpha=.25, label='KF 95% band')
ax.plot(t, d['z'], 'k.', ms=2, label='true $z_t$')
ax.plot(t, d['x'], 'C3.', ms=2, alpha=.6, label='observed $x_t$')
ax.plot(t, d['mk'], 'C0', lw=1, label='KF estimate')
ax.axvspan(40, 59, color='0.85', label='missing block 41-60')
ax.set(xlabel='t', ylabel='state', title='F2(c): Q=0.25 KF with a 20-step missing block')
ax.legend(fontsize=7, ncol=2)
fig.savefig(f'{FIG}/f2_missing.png')
plt.close(fig)

# ---------- E4: static posterior ----------
d = np.load(f'{SRC}/e4_static.npz')
fig, ax = plt.subplots(figsize=(5.5, 3.2))
zg = d['zg']; pd = d['pd']
ax.plot(zg, pd, 'k-', lw=1.5, label='exact (quadrature)')
ax.plot(zg, stats.norm.pdf(zg, d['mE'], np.sqrt(d['PE'])), '--', label='EKF Gaussian')
ax.plot(zg, stats.norm.pdf(zg, d['mU'], np.sqrt(d['PU'])), '-.', label='UKF Gaussian')
ax.scatter(d['zc'], d['w'] * 10, s=8, c='C2', label='4 particles (w $\\times$ 10)')
ax.set(xlabel='z', ylabel='density', title='E4: static posterior by quadrature, EKF/UKF, particles')
ax.legend(fontsize=7)
fig.savefig(f'{FIG}/e4_static.png')
plt.close(fig)

# ---------- F3: posterior snapshots ----------
d = np.load(f'{SRC}/f3_post.npz')
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
for ax, t in zip(axes, [10, 25, 50]):
    zc, wc = d[f'cloud{t}']
    ax.hist(zc, bins=40, weights=wc, density=True, alpha=.5, label='PF particles')
    mk, Pk = d['m_ekf'][t - 1], d['P_ekf'][t - 1]
    zg = np.linspace(min(zc.min(), mk - 4 * np.sqrt(Pk)), max(zc.max(), mk + 4 * np.sqrt(Pk)), 400)
    ax.plot(zg, stats.norm.pdf(zg, mk, np.sqrt(Pk)), 'r--', lw=1, label='EKF')
    mk, Pk = d['m_ukf'][t - 1], d['P_ukf'][t - 1]
    ax.plot(zg, stats.norm.pdf(zg, mk, np.sqrt(Pk)), 'g-.', lw=1, label='UKF')
    ax.axvline(d['ztrue'][t - 1], color='k', lw=.8)
    ax.set(title=f't={t}', xlabel='z', ylabel='density')
axes[0].legend(fontsize=7)
fig.suptitle('F3: filtering posteriors, first trajectory', y=1.02)
fig.savefig(f'{FIG}/f3_post.png')
plt.close(fig)

# ---------- F3: trajectory + ESS ----------
d = np.load(f'{SRC}/f3_post.npz')
fig, axes = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
t = np.arange(100)
axes[0].plot(t, d['ztrue'], 'k-', lw=1, label='true $z_t$')
axes[0].plot(t, d['m_pf'], 'C0-', lw=.9, label='PF-5000 mean')
axes[0].fill_between(t, d['q025'], d['q975'], color='C0', alpha=.25, label='PF 95% band')
axes[0].plot(t, d['m_ekf'], 'C3', lw=.8, alpha=.8, label='EKF')
axes[0].plot(t, d['m_ukf'], 'C2', lw=.8, alpha=.8, label='UKF')
axes[0].set(ylabel='state', title='F3: first trajectory, filters vs truth')
axes[0].legend(fontsize=7, ncol=2)
d2 = np.load(f'{SRC}/f3_ess.npz')
ess = d2['ess']
lines = axes[1].plot(ess.T, color='C0', alpha=.25, lw=.8)
lines[0].set_label('per-run ESS')
axes[1].axhline(2500, color='k', ls=':', lw=1, label='N/2 resampling threshold')
axes[1].set(xlabel='t', ylabel='ESS (PF-5000)', ylim=(0, 5000))
axes[1].legend(fontsize=7)
fig.savefig(f'{FIG}/f3_ess.png')
plt.close(fig)

# ---------- F3: accuracy vs cost ----------
main = json.load(open('../results/f3_main.json'))
stress = json.load(open('../results/f3_stress.json'))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for res, tag in [(main, 'R=1'), (stress, 'R=0.1')]:
    Ns = {'ekf': 1, 'ukf': 3, 'pf200': 200, 'pf1000': 1000, 'pf5000': 5000}
    mk = ['o', 's', '^', 'v', 'D']
    for meth, mkr in zip(Ns, mk):
        axes[0].errorbar(res[meth]['time'][0], res[meth]['rmse'][0],
                         yerr=res[meth]['rmse'][1], marker=mkr, ms=4, ls='none',
                         label=f"{meth} ({tag})" if tag == 'R=1' else None)
        axes[1].errorbar(res[meth]['time'][0], res[meth]['nll'][0],
                         yerr=res[meth]['nll'][1], marker=mkr, ms=4, ls='none',
                         label=f"{meth} ({tag})" if tag == 'R=1' else None)
        if tag == 'R=0.1':
            axes[0].plot(res[meth]['time'][0], res[meth]['rmse'][0], marker=mkr, ms=4,
                         ls='none', color=f'C{list(Ns).index(meth)}', mfc='none')
            axes[1].plot(res[meth]['time'][0], res[meth]['nll'][0], marker=mkr, ms=4,
                         ls='none', color=f'C{list(Ns).index(meth)}', mfc='none')
axes[0].set(xscale='log', xlabel='runtime per trajectory (s)', ylabel='RMSE',
            title='F3(e): accuracy vs cost')
axes[1].set(xscale='log', xlabel='runtime per trajectory (s)', ylabel='NLL/step',
            title='F3(e): log score vs cost')
axes[0].legend(fontsize=7)
fig.savefig(f'{FIG}/f3_cost.png')
plt.close(fig)

# ---------- R1 ----------
d = np.load(f'{SRC}/r1.npz')
T = len(d['z'])
fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
t = np.arange(T)
axes[0].plot(t, d['z'], 'k-', lw=1, label='true $z_t$')
axes[0].plot(t, d['m_rbpf'], 'C0-', lw=.9, label='RBPF-500')
axes[0].fill_between(t, d['m_rbpf'] - 1.96 * np.sqrt(d['P_rbpf']),
                     d['m_rbpf'] + 1.96 * np.sqrt(d['P_rbpf']), color='C0', alpha=.25)
axes[0].plot(t, d['m_naive'], 'C3-', lw=.9, alpha=.8, label='joint PF-500')
axes[0].plot(t, d['m_bank'], 'C2--', lw=.9, alpha=.9, label='2-comp. mixture')
axes[0].set(ylabel='state', title='R1 pilot: switching scalar KF, first trajectory')
axes[0].legend(fontsize=7, ncol=2)
axes[1].step(t, d['s'], 'k-', lw=1, where='post', label='true mode')
axes[1].plot(t, d['mp_rbpf'][:, 1], 'C0-', lw=.9, label='RBPF $P(s_t{=}2|x)$')
axes[1].plot(t, d['mp_bank'][:, 1], 'C2--', lw=.9, label='mixture $P(s_t{=}2|x)$')
axes[1].set(ylabel='mode 2 prob.', xlabel='t')
axes[1].legend(fontsize=7)
fig.savefig(f'{FIG}/r1_switch.png')
plt.close(fig)
print("figures written:", sorted(os.listdir(FIG)))
