"""E4: static nonlinear posterior z~N(0,1), x|z ~ N(z^2/2, 1/4), x=1.
Exact analysis + quadrature + EKF/UKF + four-particle diagnostics."""
import numpy as np
from hw6_lib import ekf, ukf

# ---------- exact analysis ----------
# unnormalized posterior  p~(z) = N(z;0,1) * N(x; z^2/2, 1/4), x = 1
# log p~(z) = -z^2/2 - (1 - z^2/2)^2/(2*(1/4)) + const
#           = -z^2/2 - 2(1 - z^2/2)^2 + const
def logp(z):
    return -0.5 * z**2 - 2.0 * (1.0 - 0.5 * z**2)**2

# expand: -2(z^4/4 - z^2 + 1) - z^2/2 = -z^4/2 + 2z^2 - 2 - z^2/2
#        = -z^4/2 + (3/2) z^2 - 2
# stationary: d/dz = -2z^3 + 3z = z(3 - 2z^2) = 0 -> z=0, z=+-sqrt(3/2)
# second derivative: -6z^2 + 3 -> z=0: +3 (local MIN of log-density? no: +3>0 => local min of logp => local min)
for z in [0.0, np.sqrt(1.5), -np.sqrt(1.5)]:
    print(f"stationary z={z:+.6f}  logp={logp(z):+.6f}  d2={3-6*z*z:+.3f}")
print("prior density value at 0 vs modes: unnormalized ratio exp(logp(mode)-logp(0)) =",
      np.exp(logp(np.sqrt(1.5)) - logp(0.0)))

# evidence by quadrature on grids
def quad(grid_lo, grid_hi, dx):
    z = np.arange(grid_lo + dx / 2, grid_hi, dx)  # midpoint rule
    lw = logp(z)
    m = lw.max()
    Z = np.sum(np.exp(lw - m)) * dx * np.exp(m)
    # moments under normalized posterior
    w = np.exp(lw - m)
    E1 = np.sum(w * z) * dx * np.exp(m) / Z
    E2 = np.sum(w * z**2) * dx * np.exp(m) / Z
    E3 = np.sum(w * z**3) * dx * np.exp(m) / Z
    E4m = np.sum(w * z**4) * dx * np.exp(m) / Z
    return Z, E1, E2, E3, E4m

for (lo, hi, dx) in [(-6, 6, 0.01), (-6, 6, 0.005), (-8, 8, 0.005)]:
    Zraw, E1, E2, E3, E4m = quad(lo, hi, dx); Z = Zraw/np.pi
    print(f"quad [{lo},{hi}] dx={dx}: Zraw={Z:.10f} Z={Z/np.pi:.10f} E[z]={E1:+.8f} E[z^2]={E2:.8f} "
          f"Var={E2-E1**2:.8f} E[z^3]={E3:+.6f} E[z^4]={E4m:.6f}")

Zraw, E1, E2, E3, E4m = quad(-6, 6, 0.005); Z = Zraw/np.pi
print(f"accepted reference: Zraw={Zraw:.10f} -> evidence Z={Zraw/np.pi:.10f}  mean={E1:.8f}  var={E2-E1**2:.8f}")
# posterior mode heights
print("posterior density at modes:", np.exp(logp(np.sqrt(1.5)))/Zraw, " at 0:", np.exp(logp(0))/Zraw)

# exact mode locations and density values
zmode = np.sqrt(1.5)
print("modes at +-sqrt(3/2) =", zmode)

# ---------- EKF one update ----------
m0, P0, R, xobs = 0.0, 1.0, 0.25, 1.0
H = 0.0            # h'(0) = 0/10 -> but here h(z)=z^2/2 => h'(z)=z => h'(0)=0
xhat = 0.0         # h(0) = 0
S = H*H*P0 + R
K = P0*H/S
mE = m0 + K*(xobs-xhat); PE = (1-K*H)**2*P0 + K*K*R
print(f"\nEKF: xhat={xhat} S={S} K={K} m={mE} P={PE}")

# ---------- UKF (3-point, alpha=1,beta=2,kappa=0) ----------
# lambda = 1^2*(1+0)-1 = 0, c=1, sqrt(c P)=sqrt(P)
Wm = np.array([0.0, 0.5, 0.5]); Wc = np.array([2.0, 0.5, 0.5])
chi = np.array([0.0, np.sqrt(P0), -np.sqrt(P0)])
chih = chi**2/2
mu = float(Wm @ chih); Su = float(Wc @ (chih-mu)**2) + R
Czx = float(Wc @ ((chi-0.0)*(chih-mu)))
Ku = Czx/Su
mU = 0.0 + Ku*(1.0-mu); PU = P0 - Ku*Ku*Su
print(f"UKF: mu={mu} Su={Su} Czx={Czx} K={Ku} m={mU} P={PU}")

# exact prior-predictive observation moments (law of total (non)central moments)
# x = z^2/2 + v, z~N(0,1), v~N(0,1/4)
Ex = 0.5*(1+0) + 0            # E[z^2]/2 = 1/2
# Var(x) = Var(z^2/2) + R = (E[z^4]-E[z^2]^2)/4 + 1/4 = (3-1)/4 + 1/4 = 0.75
print(f"exact predictive: E[x]={Ex}  Var(x)={0.25*(3-1)+0.25}")
Cov_zx = 0.5*0.0   # 0.5*E[z^3] = 0 by symmetry
print("exact Cov(z,x) =", 0.5*0.0)

# ---------- four-particle diagnostics ----------
zc = np.array([-2.0, -1.0, 1.0, 2.0])
lik = np.exp(-0.5*(1.0 - zc**2/2)**2/0.25)/np.sqrt(2*np.pi*0.25)
w = lik/lik.sum()
Zhat = lik.mean()
wm = float(np.sum(w*zc)); wv = float(np.sum(w*(zc-wm)**2))
ess = 1.0/np.sum(w**2)
print(f"\ncloud likelihoods={lik} weights={w} evidence={Zhat:.8f}")
print(f"weighted mean={wm:.8f} var={wv:.8f} ESS={ess:.6f} (N/2=2 -> resample? {ess<2})")

# forced systematic resampling u0 = 0.1/4
u0 = 0.1/4
pos = u0 + np.arange(4)/4
cum = np.cumsum(w); cum[-1] = 1.0
anc = np.searchsorted(cum, pos, side='left').clip(0,3)
print(f"u = {pos}, cumulative weights = {cum}, ancestors = {anc}")
znew = zc[anc]
print("post-resample cloud:", znew, "mean:", znew.mean())
print("weights before resampling:", w)

# quadrature density on a grid for plotting
zg = np.linspace(-6, 6, 2401)
pd = np.exp(logp(zg))/Zraw
np.savez('../fig_src/e4_static.npz', zg=zg, pd=pd, Z=Z, Zraw=Zraw, E1=E1, E2=E2,
         mE=mE, PE=PE, mU=mU, PU=PU, lik=lik, w=w, zc=zc, anc=anc)
import os; os.makedirs('../fig_src', exist_ok=True)
np.savez('../fig_src/e4_static.npz', zg=zg, pd=pd, Z=Z, Zraw=Zraw, E1=E1, E2=E2,
         mE=mE, PE=PE, mU=mU, PU=PU, lik=lik, w=w, zc=zc, anc=anc)
print("saved e4_static.npz")
