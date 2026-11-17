"""D4: three-step scalar KF with exact fractions + ELBO identity + D5 Riccati."""
import numpy as np
from fractions import Fraction as F
import math
from hw6_lib import kf_run, elbo_gauss, vi_update

a = h = 1
Q = F(1, 4); R = F(1); m0 = F(0); P0 = F(1)
xs = [F(1), F(1, 2), F(2)]

m, P = m0, P0
rows = []
for t, xt in enumerate(xs, 1):
    m_ = a * m; P_ = a * a * P + Q
    e = xt - h * m_; S = h * h * P_ + R; K = P_ * h / S
    m = m_ + K * e
    P = (1 - K * h) ** 2 * P_ + K * K * R
    logc = -F(1, 2) * (math.log(2 * math.pi) + math.log(float(S)) + float(e) ** 2 / float(S))
    rows.append((t, m_, P_, e, S, K, m, P))
    print(f"t={t}: m-={m_} ({float(m_):.6f}) P-={P_} ({float(P_):.6f}) "
          f"e={e} ({float(e):.6f}) S={S} ({float(S):.6f}) K={K} ({float(K):.6f}) "
          f"m={m} ({float(m):.6f}) P={P} ({float(P_):.6f}->{float(P):.6f})")
    print(f"     logc = {logc} = {float(logc):.6f}")

# exact P1 should be 5/9
print("P1 =", rows[0][7], "check 5/9:", rows[0][7] == F(5, 9))

# log-likelihood (exact numerics for the Gaussian parts)
ll = 0.0
m, P = float(m0), float(P0)
for xt in [1.0, 0.5, 2.0]:
    mp = m; Pp = P + 0.25
    S = Pp + 1.0; e = xt - mp
    ll += -0.5 * (math.log(2 * math.pi * S) + e * e / S)
    K = Pp / S; m = mp + K * e; P = (1 - K) ** 2 * Pp + K * K
print("sequence log-likelihood:", ll)

# ---- (b) t=2 three derivations
# state after t=1: m1, P1
m1 = F(5, 9); P1 = F(5, 9)   # from the exact recursion above
print("\nverify m1:", rows[0][6], "== 9/14?", rows[0][6] == m1)

# (i) LLSE normal equations at t=2: estimate z2 from x1,x2 (affine)
# Exact second moments: compute E[z2 x1], E[z2 x2], Var(x1), Var(x2), Cov(x1,x2), E[z2]
# z1=z0+w1, x1=z1+v1, z2=z1+w2, x2=z2+v2; z0~N(0,1),w~N(0,1/4),v~N(0,1)
Ez2 = 0.0
# joint moments by independence: z2=z0+w1+w2, x1=z0+w1+v1, x2=z0+w1+w2+v2
E_z2x1 = 1.0 + 0.25            # Var(z0)+Var(w1)
E_z2x2 = 1.0 + 0.25 + 0.25     # Var(z0)+Var(w1)+Var(w2)
Var_x1 = 1.0 + 0.25 + 1.0      # Var(z1)+R
Var_x2 = 1.5 + 1.0             # Var(z2)+R
Cov_x1x2 = 1.0 + 0.25          # Cov(z1,z2) = Var(z0)+Var(w1)
Ez2_, Ex_ = 0.0, 0.0
Sig = np.array([[Var_x1, Cov_x1x2], [Cov_x1x2, Var_x2]], float)
szx = np.array([E_z2x1, E_z2x2], float)
beta = np.linalg.solve(Sig, szx)
alpha = Ez2_ - beta @ np.array([Ex_, Ex_])
print("LLSE affine coefs (alpha, beta1, beta2):", alpha, beta)
xobs = np.array([1.0, 0.5])
m2_llse = alpha + beta @ xobs
# error variance of LLSE: Var(z2) - szx^T Sig^{-1} szx
Varz2 = 1.5
P2_llse = Varz2 - szx @ np.linalg.solve(Sig, szx)
print("m2 (LLSE) =", m2_llse, " P2 (LLSE) =", P2_llse)

# (ii) precision form
Pp2 = P1 + F(1, 4)
prec = 1 / Pp2 + 1
m2_bayes = (float(m1) / float(Pp2) + 0.5) / prec
print("m2 (Bayes precision) =", m2_bayes, " P2 =", 1 / prec)
print("fraction m2:", rows[1][6], float(rows[1][6]), " fraction P2:", rows[1][7], float(rows[1][7]))

# (iii) VI stationary
mv, sv2 = vi_update(float(m1), float(Pp2), 1, 1, 0.5)
print("m2 (VI stationary) =", mv, " s2 =", sv2)

# nonoptimal q: m=0.3, s2=0.4 ; predictive m-=m1, P-=Pp2
m_, P_ = float(m1), float(Pp2)
q = (0.3, 0.4)
Lq = elbo_gauss(q[0], q[1], m_, P_, 1, 1, 0.5)
S2 = P_ + 1.0
e2 = 0.5 - m_
logpx = -0.5 * (math.log(2 * math.pi * S2) + e2 * e2 / S2)
post_m, post_P = vi_update(m_, P_, 1, 1, 0.5)
kl = 0.5 * (math.log(post_P / q[1]) + (q[1] + (q[0] - post_m) ** 2) / post_P - 1)
print(f"log p(x2|x1) = {logpx:.10f}  ELBO = {Lq:.10f}  KL = {kl:.10f}  gap = {logpx - Lq - kl:.2e}")

# ---- D5: Riccati
# P- = P + 1/4, S = P-+1, K = P-/S, P' = (1-K)^2 P- + K^2
# fixed point: solve P = ((P+.25)/(P+1.25))^2 + ... directly numerically
Pv = 1.0
for _ in range(10000):
    Pm = Pv + 0.25
    K = Pm / (Pm + 1)
    Pn = (1 - K) ** 2 * Pm + K ** 2
    if abs(Pn - Pv) < 1e-15:
        break
    Pv = Pn
print("\nRiccati fixed point P* =", Pv, " iterations:", _)
# exact: P satisfies P = P-(P-)/(P-+1) with P- = P+1/4
# P(P-+1) = P-(... ) -> solve quadratic: P^2 + P/4 ... let's verify numerically
Pstar = (-0.25 + math.sqrt(0.25 ** 2 + 4 * 0.25)) / 2  # placeholder
# solve P = (P^2 + R*P- )/(P-+R)... use sympy-free algebra:
# P' = P-(1 - P-/(P-+1)) + ... expand: (1-K)^2 P- + K^2 = (P-^2 + ... )
import sympy as sp
Ps, Pms = sp.symbols('P Pm', positive=True)
expr = sp.expand((1 - Pms / (Pms + 1)) ** 2 * Pms + (Pms / (Pms + 1)) ** 2)
print("P' as function of P-:", expr)
sol = sp.solve(sp.Eq(sp.Symbol('P'), expr.subs(Pms, sp.Symbol('P') + sp.Rational(1, 4))), sp.Symbol('P'))
print("exact fixed points:", sol)
Ppos = [s for s in sol if s > 0][0]
Pm_star = float(Ppos) + 0.25
print("P-* =", Pm_star, " K* =", Pm_star / (Pm_star + 1))
