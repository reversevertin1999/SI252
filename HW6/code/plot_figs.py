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
# per-start curves for ALL five datasets from the saved results json
import json
with open(f'{SRC}/../results/f1_results.json') as fh:
    f1 = json.load(fh)
ds_curves = [dd['curves'] for dd in f1['datasets']]  # 5 datasets x 5 starts
ds_niters = [dd['niters'] for dd in f1['datasets']]
fig, axes = plt.subplots(1, 5, figsize=(12, 2.5), sharey=False)
for j, ax in enumerate(axes):
    for s, cv in enumerate(ds_curves[j]):
        ax.plot(cv, lw=1, alpha=.8)
    ax.set_title(f'dataset {j}\n(iters {",".join(map(str, ds_niters[j]))})', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_xlabel('EM iter', fontsize=7)
axes[0].set_ylabel('train log-likelihood', fontsize=7)
fig.suptitle('F1(a): EM training curves, five random starts per dataset (cap 100)', fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f'{FIG}/f1_curves.png')
plt.close(fig)

# ---------- F2: MSE/P_t against time; NEES of run-averaged curve ----------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
d = np.load(f'{SRC}/f2_mse.npz')
t = d['t']
axes[0].plot(t, d['mse0'], color='C0', label='Q=0 MSE')
axes[0].plot(t, d['P0'], '--', color='C0', lw=1, alpha=.8, label='Q=0 $P_t$')
axes[0].plot(t, d['mse25'], color='C1', label='Q=0.25 MSE')
axes[0].plot(t, d['P25'], '-.', color='C1', lw=1, alpha=.8, label='Q=0.25 $P_t$')
axes[0].plot(t, d['mse25_kfQ0'], color='C3', lw=1, alpha=.8, label='Q0-filter MSE')
if 'mse25_meas' in d:
    axes[0].axhline(float(np.mean(d['mse25_meas'])), color='C4', lw=.9, ls=':',
                    alpha=.8, label='meas baseline')
axes[0].set(xlabel='t', ylabel='MSE / variance', title='F2(b): MSE vs reported $P_t$')
axes[0].set_ylim(0, 1.2)
# empty zone (verified against npz): t 15-100 x y 0.48-1.02 -- orange <=0.44, blue <=0.03,
# red kfQ0 >= 1.22 (off-axis), baseline ~1.03 above the box
axi = axes[0].inset_axes([0.62, 0.52, 0.36, 0.28])
axi.plot(t, d['mse25_kfQ0'], color='C3', lw=1)
axi.set_title('Q0-filter full range', fontsize=6)
axi.tick_params(labelsize=5)
axes[0].legend(fontsize=5.5, ncol=2, loc='lower left', bbox_to_anchor=(0.14, 0.40),
               framealpha=0.9, handlelength=1.2, columnspacing=0.8, labelspacing=0.25)
axes[1].plot(t, d['nees0'], color='C0', label='Q=0: mean NEES')
axes[1].plot(t, d['nees25'], color='C1', label='Q=0.25: mean NEES')
axes[1].plot(t, d['nees25_kfQ0'], color='C3', lw=1, alpha=.8, label='Q=0.25, Q0-filter NEES')
axes[1].axhline(d['nees_lo'], color='k', lw=.8, ls=':')
axes[1].axhline(d['nees_hi'], color='k', lw=.8, ls=':', label='$\\chi^2_{500}/500$ 95% band')
axes[1].set(xlabel='t', ylabel='mean NEES', ylim=(0, 4),
            title='F2(b): run-averaged NEES (Q0 peak 756 off-scale)')
# empty zone: t 6-100 x y 1.2-4 (above chi^2 band 1.13, kfQ0 clipped out of ylim)
axn = axes[1].inset_axes([0.28, 0.58, 0.38, 0.30])
axn.plot(t, np.maximum(d['nees25_kfQ0'], 1e-3), color='C3', lw=1)
axn.set_yscale('log')
axn.set_title('Q0 NEES, log scale', fontsize=6)
axn.tick_params(labelsize=5)
axes[1].legend(fontsize=6, loc='upper right', framealpha=0.9, handlelength=1.4, labelspacing=.3)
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
try:
    p = np.load(f'{SRC}/f3_post.npz')
    edges = np.linspace(-4.0, 4.0, 91)   # 90 bins, width 0.0889
    ax.hist(p['zp'], bins=edges, weights=p['wp'], density=True, alpha=.25,
            color='C2', label='PF-5000 cloud (static-IS, bins width 0.089)')
except FileNotFoundError:
    pass
ax.scatter(d['zc'], d['w'] * 10, s=8, c='C2', label='4 diagnostic particles (w $\\times$ 10)')
ax.set(xlabel='z', ylabel='density', title='E4: static posterior by quadrature, EKF/UKF, particles')
ax.legend(fontsize=7)
fig.savefig(f'{FIG}/e4_static.png')
plt.close(fig)

# ---------- F3: posterior snapshots ----------
d = np.load(f'{SRC}/f3_post.npz')
fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
for ax, t in zip(axes, [10, 25, 50]):
    zc, wc = d[f'cloud{t}']
    edges = np.linspace(-40, 40, 81)  # width 1.0
    ax.hist(zc, bins=edges, weights=wc, density=True, alpha=.5, label='PF particles (bin width 1.0)')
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
