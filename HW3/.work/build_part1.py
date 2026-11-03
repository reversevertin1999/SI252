import json
from pathlib import Path

cells = []

def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip() + '\n'})

def code(s):
    cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.strip() + '\n'})

md(r'''
## 1. Uniform sampling inside an ellipse and a ball

**(a) Ellipse.** Let $U,V$ be independent $U(0,1)$ variables. Set
$$R=\sqrt U,\quad \Phi=2\pi V,\qquad (X,Y)=(aR\cos\Phi,bR\sin\Phi),\quad (a,b)=(2,1).$$
The polar area element is $r\,dr\,d\phi$, so $f_R(r)=2r$ makes the point uniform on the unit disk. The linear map $\operatorname{diag}(a,b)$ has constant determinant $ab$, hence the output density is $1/(\pi ab)$ on the ellipse. Taking $R$ uniform instead would overrepresent its center.

**(b) Solid ball.** Draw $G\sim N(0,I_3)$ and an independent $U\sim U(0,1)$, then set
$$P=rU^{1/3}\frac{G}{\|G\|},\qquad r=2.$$
The direction is uniform by rotational symmetry (proved in Problem 2), while $P(\|P\|\le t)=(t/r)^3$ for $0\le t\le r$. This matches the fraction of the ball's volume, so the density is $3/(4\pi r^3)$. The probability of $G=0$ is zero.

Checks: symmetry gives zero coordinate means; the ellipse has $E[X^2]=a^2/4$, $E[Y^2]=b^2/4$ and the ball has $E[X_j^2]=r^2/5$. Monte Carlo standard errors below use independent samples.
''')

code(r'''
p1_rng = np.random.default_rng(2520101)
p1_n = 100_000
p1_u, p1_phi = p1_rng.random(p1_n), 2*np.pi*p1_rng.random(p1_n)
p1_ellipse = np.column_stack((2*np.sqrt(p1_u)*np.cos(p1_phi),
                              np.sqrt(p1_u)*np.sin(p1_phi)))
p1_g = p1_rng.standard_normal((p1_n, 3))
p1_ball = 2*p1_rng.random(p1_n)[:, None]**(1/3) * p1_g/np.linalg.norm(p1_g, axis=1)[:, None]
assert np.max((p1_ellipse[:, 0]/2)**2+p1_ellipse[:, 1]**2) <= 1+1e-12
assert np.max(np.linalg.norm(p1_ball, axis=1)) <= 2+1e-12
p1_rows = []
for p1_name, p1_data, p1_truth in [('ellipse', p1_ellipse, [1, .25]),
                                  ('ball', p1_ball, [.8, .8, .8])]:
    for p1_j in range(p1_data.shape[1]):
        p1_values = p1_data[:, p1_j]
        p1_rows.append({'region': p1_name, 'coordinate': 'xyz'[p1_j],
                        'mean': p1_values.mean(), 'MCSE(mean)': p1_values.std(ddof=1)/np.sqrt(p1_n),
                        'second moment': np.mean(p1_values**2), 'exact second moment': p1_truth[p1_j]})
print(pd.DataFrame(p1_rows).to_string(index=False, float_format=lambda x: f'{x:.6f}'))
p1_fig = plt.figure(figsize=(12, 4))
p1_ax = p1_fig.add_subplot(131)
p1_ax.scatter(*p1_ellipse[:2500].T, s=2, alpha=.4)
p1_ax.set(title='Uniform ellipse: a=2, b=1', xlabel='x', ylabel='y', aspect='equal')
p1_ax = p1_fig.add_subplot(132, projection='3d')
p1_ax.scatter(*p1_ball[:1500].T, s=2, alpha=.25)
p1_ax.set(title='Uniform solid ball: r=2', xlabel='x', ylabel='y', zlabel='z')
p1_ax.set_box_aspect((1, 1, 1))
p1_ax = p1_fig.add_subplot(133)
p1_ax.hist((p1_ellipse[:, 0]/2)**2+p1_ellipse[:, 1]**2, bins=25, density=True,
           histtype='step', label='ellipse scaled radius squared')
p1_ax.hist((np.linalg.norm(p1_ball, axis=1)/2)**3, bins=25, density=True,
           histtype='step', label='ball scaled radius cubed')
p1_ax.axhline(1, color='black', linestyle='--')
p1_ax.set(title='Both transforms are Uniform(0,1)', xlabel='transformed radius', ylabel='density')
p1_ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
''')

md(r'''
## 2. Two exact samplers on the unit sphere

### (a) Jacobian derivation and two-uniform algorithm

The ordinary Jacobian (columns ordered as $r,\theta,\phi$) is
$$D=\begin{pmatrix}
\sin\theta\cos\phi&r\cos\theta\cos\phi&-r\sin\theta\sin\phi\\
\sin\theta\sin\phi&r\cos\theta\sin\phi&r\sin\theta\cos\phi\\
\cos\theta&-r\sin\theta&0
\end{pmatrix},\qquad \det D=r^2\sin\theta.$$
Thus $dV=r^2\sin\theta\,dr\,d\theta\,d\phi$. Dividing the volume of a thin spherical shell by its thickness (or taking the norm of the surface tangent cross product) gives $dA=\sin\theta\,d\theta\,d\phi$ at $r=1$.

Therefore
$$f_{\Theta,\Phi}(\theta,\phi)=\frac{\sin\theta}{4\pi},\quad
f_\Theta(\theta)=\frac12\sin\theta,\quad f_\Phi(\phi)=\frac1{2\pi}.$$
The two angles are independent; $F_\Theta(\theta)=(1-\cos\theta)/2$. Given **only two** independent uniforms $U,V$, compute
$$Z=1-2U,\quad\Phi=2\pi V,\quad X=\sqrt{1-Z^2}\cos\Phi,\quad
Y=\sqrt{1-Z^2}\sin\Phi.$$
This is inverse-transform sampling of the derived surface-area density. Sampling $\Theta$ uniformly would be incorrect.

### (b) Rotation-invariance proof

The Gaussian density is $f_G(g)=(2\pi)^{-3/2}\exp(-\|g\|^2/2)$. For every $Q\in SO(3)$, $\|Qg\|=\|g\|$ and $|\det Q|=1$, so change of variables gives $QG\overset d=G$. Moreover,
$$Q\frac{G}{\|G\|}=\frac{QG}{\|QG\|}\overset d=\frac{G}{\|G\|}.$$
Consequently the direction has a rotation-invariant probability distribution. By the stated uniqueness of normalized rotation-invariant surface measure, that distribution is uniform on $S^2$.

### (c) Gaussian algorithm

Draw three independent $N(0,1)$ variables and divide the vector by its Euclidean norm. Return $P=G/\sqrt{G_1^2+G_2^2+G_3^2}$. Since $P(G=0)=0$, the division is well-defined and $\|P\|=1$ almost surely.

### (d) Comparison

| Method | Random variates and operations | Advantage | Limitation |
|---|---|---|---|
| Two uniforms | 2 uniforms; 1 square root, sine and cosine | Direct, compact construction in dimension 3 | Does not extend to general dimension by simply adding uniform angles |
| Gaussian normalization | 3 normals; squares, sum, square root, divisions | Same algorithm works in dimension $d$ using $d$ normals | Normal generation adds cost, depending on the RNG |

Both are exactly uniform in exact arithmetic. Their practical speed depends on the random generator, vectorization and transcendental-function implementations. The Gaussian method extends immediately to $S^{d-1}$ by rotational invariance in $\mathbb R^d$. Floating-point rounding gives tiny radius errors for both methods.
''')

code(r'''
p2_rng = np.random.default_rng(2520202)
p2_n = 100_000
p2_z = 1-2*p2_rng.random(p2_n)
p2_angle = 2*np.pi*p2_rng.random(p2_n)
p2_direct = np.column_stack((np.sqrt(1-p2_z**2)*np.cos(p2_angle),
                            np.sqrt(1-p2_z**2)*np.sin(p2_angle), p2_z))
p2_g = p2_rng.standard_normal((p2_n, 3))
p2_gaussian = p2_g / np.linalg.norm(p2_g, axis=1)[:, None]
p2_rows = []
for p2_name, p2_data in [('two uniforms', p2_direct), ('Gaussian normalization', p2_gaussian)]:
    assert np.allclose(np.linalg.norm(p2_data, axis=1), 1)
    p2_rows.append({'method': p2_name, 'mean x': p2_data[:,0].mean(),
                    'mean y': p2_data[:,1].mean(), 'mean z': p2_data[:,2].mean(),
                    'E[z^2] (exact 1/3)': np.mean(p2_data[:,2]**2),
                    'MCSE E[z]': p2_data[:,2].std(ddof=1)/np.sqrt(p2_n),
                    'max radius error': np.max(np.abs(np.linalg.norm(p2_data, axis=1)-1))})
print(pd.DataFrame(p2_rows).to_string(index=False, float_format=lambda x: f'{x:.6g}'))
p2_fig, p2_ax = plt.subplots(figsize=(7, 3))
p2_ax.hist(p2_direct[:, 2], bins=35, density=True, histtype='step', label='two uniforms')
p2_ax.hist(p2_gaussian[:, 2], bins=35, density=True, histtype='step', label='Gaussian normalization')
p2_ax.axhline(.5, color='black', linestyle='--', label='exact z density')
p2_ax.set(xlabel='z', ylabel='density', title='Uniform sphere: each coordinate is Uniform(-1,1)')
p2_ax.legend(); plt.tight_layout(); plt.show()
''')

md(r'''
## 3. Monte Carlo integration and a rare Gaussian event

**(a)** For independent $U_i\sim U(0,1)$,
$$\widehat I_a=\frac1N\sum_i\frac4{1+U_i^2},\qquad
I_a=[4\arctan x]_0^1=\pi.$$

**(b)** Reading all four nested square roots in the question, define
$$f(x)=\sqrt{x+\sqrt{x+\sqrt{x+\sqrt{x}}}}.$$
With $X_i\sim U(0,4)$, use $\widehat I_b=4\overline{f(X)}$. Adaptive quadrature provides an independent numerical reference, not the Monte Carlo answer. For each independent-sample estimator, estimate MCSE by the standard deviation of its summands divided by $\sqrt N$; the displayed 95% intervals use the large-sample normal approximation.

**(c)** The reference probability is $c=\overline\Phi(8)\simeq6.220960574\times10^{-16}$. Crude Monte Carlo has relative standard error $\sqrt{(1-c)/(Nc)}$; even $10^6$ trials expect only $6.2\times10^{-10}$ successes. A zero count would provide no useful relative accuracy.

Use importance sampling $Y_i\sim q=N(\mu,1)$ with $\mu=8$. The exact density ratio is
$$w(y)=\frac{\phi(y)}{\phi(y-\mu)}=\exp(-\mu y+\mu^2/2),\qquad
\widehat c=\frac1N\sum_i W_i,\quad W_i=\mathbf1_{\{Y_i>8\}}w(Y_i).$$
It is unbiased because $q$ covers the entire event. Its second moment is
$$E_q[W^2]=e^{\mu^2}\overline\Phi(8+\mu),\qquad
\operatorname{Var}(\widehat c)=\frac{e^{\mu^2}\overline\Phi(8+\mu)-c^2}{N}.$$
The code computes the second moment using a log survival function and the weights only on $Y>8$. This avoids cancellation from $1-\Phi(8)$ and avoids unnecessary exponentiation outside the event. Its confidence interval describes Monte Carlo error, not uncertainty in the known Gaussian model.
''')

code(r'''
p3_rng = np.random.default_rng(2520303)
p3_n = 300_000
def p3_integrand(x):
    return np.sqrt(x + np.sqrt(x + np.sqrt(x + np.sqrt(x))))
p3_reference_b, p3_quad_error = integrate.quad(p3_integrand, 0, 4, epsabs=1e-11, epsrel=1e-11)
p3_rows = []
for p3_label, p3_values, p3_reference in [
    ('3(a)', 4/(1+p3_rng.random(p3_n)**2), np.pi),
    ('3(b)', 4*p3_integrand(4*p3_rng.random(p3_n)), p3_reference_b)]:
    p3_est = p3_values.mean()
    p3_se = p3_values.std(ddof=1)/np.sqrt(p3_n)
    p3_rows.append({'problem': p3_label, 'MC estimate': p3_est, 'reference': p3_reference,
                    'MCSE': p3_se, '95% lower': p3_est-1.96*p3_se, '95% upper': p3_est+1.96*p3_se})
print(pd.DataFrame(p3_rows).to_string(index=False, float_format=lambda x:f'{x:.9f}'))
print('Quadrature reference for 3(b):', p3_reference_b, '; reported absolute error:', p3_quad_error)
p3_rare_n, p3_mu, p3_threshold = 500_000, 8., 8.
p3_y = p3_rng.normal(p3_mu, 1, p3_rare_n)
p3_w = np.zeros(p3_rare_n)
p3_event = p3_y > p3_threshold
p3_w[p3_event] = np.exp(-p3_mu*p3_y[p3_event]+.5*p3_mu**2)
p3_c = np.exp(stats.norm.logsf(p3_threshold))
p3_second = np.exp(p3_mu**2 + stats.norm.logsf(p3_threshold+p3_mu))
p3_c_hat = p3_w.mean()
p3_se = p3_w.std(ddof=1)/np.sqrt(p3_rare_n)
p3_theory_se = np.sqrt((p3_second-p3_c**2)/p3_rare_n)
print(pd.DataFrame([{'MC estimate': p3_c_hat, 'exact c': p3_c, 'empirical MCSE': p3_se,
                     'theoretical MCSE': p3_theory_se, '95% lower': max(0, p3_c_hat-1.96*p3_se),
                     '95% upper': p3_c_hat+1.96*p3_se,
                     'relative MCSE': p3_se/p3_c_hat}]).to_string(index=False, float_format=lambda x:f'{x:.8e}'))
print(f'Crude MC would need approximately {(1-p3_c)/(.1**2*p3_c):.3e} draws for 10% relative MCSE.')
''')

md(r'''
## 4. Area of the Batman curve

Use the upper/lower boundary definition and exact area in [Wolfram MathWorld, “Batman Curve”](https://mathworld.wolfram.com/BatmanCurve.html), equations (1)–(7). With $t=|x|$, those boundaries simplify to
$$f(x)=\begin{cases}
9/4&0\le t\le1/2,\\
3t+3/4&1/2<t\le3/4,\\
9-8t&3/4<t\le1,\\
(3-t)/2-(3\sqrt{10}/7)\sqrt{4-(t-1)^2}+6\sqrt{10}/7&1<t\le3,\\
3\sqrt{1-(t/7)^2}&3<t\le7,
\end{cases}$$
$$g(x)=\begin{cases}
t/2+\sqrt{1-(|t-2|-1)^2}-\dfrac{3\sqrt{33}-7}{112}t^2-3&0\le t\le4,\\
-3\sqrt{1-(t/7)^2}&4<t\le7.
\end{cases}$$
Thus the filled region is $B=\{(x,y):-7\le x\le7,\ g(x)\le y\le f(x)\}$, inside $[-7,7]\times[-3,3]$. Its exact area is
$$A=\frac{955}{48}-\frac27\left[2\sqrt{33}+7\pi+3\sqrt{10}(\pi-1)\right]
+21\left[\arccos(3/7)+\arccos(4/7)\right]\simeq48.42435978.$$

For uniform rectangle points, $84\overline{\mathbf1_B}$ is unbiased. Conditioning on $X\sim U(-7,7)$ gives $14\overline{f(X)-g(X)}$, also unbiased, with no larger variance by the law of total variance. Both estimates, MCSEs and 95% Monte Carlo intervals are reported below.
''')

code(r'''
def p4_bounds(x):
    t = np.abs(np.asarray(x, dtype=float))
    if np.any(t > 7):
        raise ValueError('Batman boundaries are defined here only for |x| <= 7.')
    upper = 3*np.sqrt(np.maximum(0, 1-(t/7)**2))
    upper = np.where(t <= 3, (3-t)/2 - 3*np.sqrt(10)/7*np.sqrt(np.maximum(0, 4-(t-1)**2))
                     +6*np.sqrt(10)/7, upper)
    upper = np.where(t <= 1, 9-8*t, upper)
    upper = np.where(t <= .75, 3*t+.75, upper)
    upper = np.where(t <= .5, 2.25, upper)
    lower_inside = t/2 + np.sqrt(np.maximum(0, 1-(np.abs(t-2)-1)**2)) - (3*np.sqrt(33)-7)/112*t*t-3
    lower = np.where(t <= 4, lower_inside, -3*np.sqrt(np.maximum(0, 1-(t/7)**2)))
    return lower, upper

p4_rng = np.random.default_rng(2520404)
p4_n = 800_000
p4_x = p4_rng.uniform(-7, 7, p4_n)
p4_y = p4_rng.uniform(-3, 3, p4_n)
p4_lower, p4_upper = p4_bounds(p4_x)
p4_hit = (p4_y >= p4_lower) & (p4_y <= p4_upper)
p4_exact = (955/48 - 2/7*(2*np.sqrt(33)+7*np.pi+3*np.sqrt(10)*(np.pi-1))
             +21*(np.arccos(3/7)+np.arccos(4/7)))
p4_rows = []
for p4_method, p4_values in [('hit-or-miss', 84*p4_hit.astype(float)),
                            ('conditional height', 14*(p4_upper-p4_lower))]:
    p4_mean, p4_se = p4_values.mean(), p4_values.std(ddof=1)/np.sqrt(p4_n)
    p4_rows.append({'method': p4_method, 'area estimate': p4_mean, 'exact area': p4_exact,
                    'MCSE': p4_se, '95% lower': p4_mean-1.96*p4_se, '95% upper': p4_mean+1.96*p4_se})
p4_quad = 2*integrate.quad(lambda x: float(p4_bounds(x)[1]-p4_bounds(x)[0]),
                           0, 7, points=[.5, .75, 1, 2, 3, 4], epsabs=1e-8)[0]
assert abs(p4_quad-p4_exact) < 1e-6
print(pd.DataFrame(p4_rows).to_string(index=False, float_format=lambda x: f'{x:.7f}'))
print(f'Variance reduction factor: {np.var(84*p4_hit)/np.var(14*(p4_upper-p4_lower)):.2f}')
p4_grid = np.linspace(-7, 7, 2001)
p4_lo, p4_hi = p4_bounds(p4_grid)
p4_fig, p4_ax = plt.subplots(figsize=(10, 4))
p4_ax.fill_between(p4_grid, p4_lo, p4_hi, color='#1e2435', alpha=.85)
p4_ax.scatter(p4_x[:3000], p4_y[:3000], c=np.where(p4_hit[:3000], '#f5c542', '#b8c1d1'), s=2, alpha=.6)
p4_ax.set(xlabel='x', ylabel='y', title='Batman region and Monte Carlo rectangle points',
          xlim=(-7,7), ylim=(-3,3), aspect='equal')
plt.tight_layout(); plt.show()
''')

md(r'''
## 5. Uniform binary sequences with no adjacent ones ($m=150$)

### (a) Exact finite-length answer

Let $T_m$ count valid length-$m$ strings and let $S_m$ be the total number of ones across all of them. A string either starts with $0$, followed by a valid length-$m-1$ suffix, or starts with $10$, followed by a valid length-$m-2$ suffix. Therefore
$$T_m=T_{m-1}+T_{m-2},\quad T_0=1,\ T_1=2,$$
$$S_m=S_{m-1}+S_{m-2}+T_{m-2},\quad S_0=0,\ S_1=1.$$
The required answer is **exactly** $S_{150}/T_{150}$. Python integers evaluate these recurrences without overflow. An independent combinatorial formula is
$$T_m=\sum_{k=0}^{\lceil m/2\rceil}\binom{m-k+1}{k},\qquad
E[K]=\frac{\sum_k k\binom{m-k+1}{k}}{\sum_k\binom{m-k+1}{k}}.$$
Indeed, removing one compulsory separating zero after each of the first $k-1$ ones leaves $k$ positions chosen from $m-k+1$ slots. This also gives the complete exact distribution and variance of $K$.

### (b) Random-scan heat-bath DTMC

At each elementary step, choose a position $j$ uniformly from $\{1,\ldots,m\}$. If either neighbor is one, set $X_j=0$; otherwise draw $X_j\sim\operatorname{Bernoulli}(1/2)$. Absent endpoint neighbors are treated as zeros. This is the exact full conditional under the uniform target, so detailed balance holds without an MH rejection test.

Every valid string can reach the all-zero string by deleting its ones with positive probability, and the all-zero string can build any valid string one allowed one at a time. Thus the chain is irreducible. The all-zero string has positive probability of staying unchanged, so the finite irreducible chain is aperiodic and converges to the unique uniform target.

One recorded iteration below means **150 independently selected random-site updates**, with replacement. Four independent chains start from all zeros, the two alternating strings, and a sparse string. Each has 1,000 discarded iterations and 6,000 retained iterations. We retain every post-warm-up iteration; the reported mean MCSE uses autocorrelation-aware ESS. Split-$\widehat R$, running averages and the exact finite-length benchmark provide convergence evidence, not a proof that a finite simulation has equilibrated.
''')

code(r'''
p5_m = 150
p5_T, p5_S = [1, 2], [0, 1]
for p5_j in range(2, p5_m+1):
    p5_T.append(p5_T[-1]+p5_T[-2])
    p5_S.append(p5_S[-1]+p5_S[-2]+p5_T[p5_j-2])
p5_counts = [math.comb(p5_m-k+1, k) for k in range((p5_m+1)//2+1)]
assert sum(p5_counts) == p5_T[-1]
assert sum(k*c for k,c in enumerate(p5_counts)) == p5_S[-1]
p5_exact = p5_S[-1]/p5_T[-1]
p5_pmf = np.array([v/p5_T[-1] for v in p5_counts])
p5_kgrid = np.arange(len(p5_pmf))
p5_variance = np.sum((p5_kgrid-p5_exact)**2*p5_pmf)
print(f'Exact expectation = {p5_S[-1]}/{p5_T[-1]} = {p5_exact:.12f}')
print(f'Number of valid strings = {p5_T[-1]}; exact Var(K) = {p5_variance:.8f}')

def p5_heatbath(initial, seed, keep=6000, burn=1000):
    rng = np.random.default_rng(seed)
    x = [0] + list(map(int, initial)) + [0]  # zero padding handles both endpoints
    m = len(initial)
    count = sum(x)
    draws = np.empty(keep, dtype=float)
    sites = rng.integers(1, m+1, size=(burn+keep, m))
    coins = rng.integers(0, 2, size=(burn+keep, m), dtype=np.int8)
    changes = 0
    start = time.perf_counter()
    for sweep in range(burn+keep):
        for j, coin in zip(sites[sweep], coins[sweep]):
            j = int(j)
            new = int(coin) if x[j-1] == 0 and x[j+1] == 0 else 0
            count += new-x[j]
            changes += int(new != x[j])
            x[j] = new
        if sweep >= burn:
            draws[sweep-burn] = count
    assert not any(x[j]*x[j+1] for j in range(1,m))
    return draws, time.perf_counter()-start, changes/((burn+keep)*m)

p5_initials = [np.zeros(p5_m, dtype=int), np.arange(p5_m)%2,
               1-np.arange(p5_m)%2, (np.arange(p5_m)%7 == 0).astype(int)]
p5_chains, p5_rows = [], []
for p5_chain_id, p5_initial in enumerate(p5_initials):
    p5_draws, p5_elapsed, p5_change = p5_heatbath(p5_initial, 2520500+p5_chain_id)
    p5_chains.append(p5_draws)
    p5_summary = summarize_samples(p5_draws, elapsed=p5_elapsed)
    p5_rows.append({'chain': p5_chain_id+1, 'mean K': p5_summary['mean'], 'exact': p5_exact,
                    'variance K': p5_summary['variance'], 'ESS(K)': p5_summary['ess'],
                    'MCSE(mean)': p5_summary['mcse_mean'], 'state-change fraction': p5_change})
p5_chains = np.array(p5_chains)
p5_split = np.concatenate((p5_chains[:, :3000], p5_chains[:, 3000:]), axis=0)
p5_W = p5_split.var(axis=1, ddof=1).mean()
p5_B = p5_split.shape[1]*p5_split.mean(axis=1).var(ddof=1)
p5_rhat = np.sqrt(((p5_split.shape[1]-1)/p5_split.shape[1]*p5_W+p5_B/p5_split.shape[1])/p5_W)
p5_pooled_mean = p5_chains.mean()
p5_pooled_se = np.sqrt(sum(row['MCSE(mean)']**2 for row in p5_rows))/len(p5_rows)
print(pd.DataFrame(p5_rows).to_string(index=False, float_format=lambda x:f'{x:.6f}'))
print(f'Split R-hat = {p5_rhat:.5f}; combined mean = {p5_pooled_mean:.6f}, MCSE = {p5_pooled_se:.6f}, '
      f'95% interval = [{p5_pooled_mean-1.96*p5_pooled_se:.6f}, {p5_pooled_mean+1.96*p5_pooled_se:.6f}]')
p5_fig, p5_axes = plt.subplots(1, 2, figsize=(12, 3.5))
for p5_j, p5_draws in enumerate(p5_chains):
    p5_axes[0].plot(np.arange(1,len(p5_draws)+1), np.cumsum(p5_draws)/np.arange(1,len(p5_draws)+1),
                    label=f'chain {p5_j+1}', alpha=.8)
p5_axes[0].axhline(p5_exact, color='black', linestyle='--', label='exact')
p5_axes[0].set(xlabel='retained sweep', ylabel='running mean K', title='Different initial states')
p5_axes[0].legend(fontsize=8)
p5_empirical = np.bincount(p5_chains.astype(int).ravel(), minlength=len(p5_pmf))/p5_chains.size
p5_axes[1].plot(p5_kgrid, p5_pmf, 'o-', label='exact')
p5_axes[1].plot(p5_kgrid, p5_empirical, 'x', label='MCMC')
p5_axes[1].set(xlabel='number of ones K', ylabel='probability', title='Exact and empirical count distributions', xlim=(25,58))
p5_axes[1].legend(); plt.tight_layout(); plt.show()
''')

md(r'''
## 6. Metropolis–Hastings on the infinite power-law distribution

The normalized target is $\pi_k=k^{-3/2}/\zeta(3/2)$ for **all** positive integers. A nearest-neighbor random walk would move very slowly through its heavy tail. Instead use an independence proposal with the same tail order:
$$q_k=k^{-1/2}-(k+1)^{-1/2},\qquad K=\lfloor U^{-2}\rfloor,\quad U\sim U(0,1).$$
Indeed $P(K\ge k)=k^{-1/2}$ and $\sum q_k=1$ by telescoping. The proposal includes $k=1$ and has no imposed upper cutoff. Its unnormalized importance weight has the numerically stable algebraic form
$$w_k=\frac{k^{-3/2}}{q_k}=1+\frac1k+\sqrt{1+\frac1k}.$$
Propose $Y\sim q$ independently of the current $X$ and accept with
$$\alpha(X,Y)=\min\{1,w_Y/w_X\}.$$
This is the full asymmetric MH correction; simply accepting $(X/Y)^{3/2}$ would be wrong for this proposal. Detailed balance follows from the usual minimum of the two directed stationary flows. Every state can be proposed, and self-transitions have positive probability. Moreover $w_k\le2+\sqrt2$, so $q_k\ge\zeta(3/2)\pi_k/(2+\sqrt2)$, a uniform minorization which guarantees geometric convergence.

**Heavy-tail warning relevant to the analysis:** $E[K]=\infty$ because $\sum k^{-1/2}$ diverges. A finite target variance also does not exist. Thus a finite sample mean/variance of $K$ is not an estimator of finite target moments, and we do not report its conventional mean MCSE. Instead compare bounded functions $\mathbf1_{K\le10}$, $\mathbf1_{K\le100}$ and $1/K$, whose exact expectations are available from zeta sums. Their ESS and MCSE are valid convergence diagnostics. The plotted tail remains untruncated; the finite display range only limits the figure.

The implementation uses Python integer states and no maximum state cap. As with all simulations here, the continuous uniforms are represented at machine precision; an exactly zero RNG endpoint is redrawn before inverse transformation.
''')

code(r'''
def p6_independence_mh(seed=2520606, keep=100_000, burn=2000):
    rng = np.random.default_rng(seed)
    u = rng.random(keep+burn)
    while np.any(u == 0):
        u[u == 0] = rng.random(np.count_nonzero(u == 0))
    proposals = [int(math.floor(float(v)**-2)) for v in u]
    acceptance_uniforms = rng.random(keep+burn)
    x, wx = 1, 2+math.sqrt(2)
    out, accepted, changed = [], 0, 0
    start = time.perf_counter()
    for t, (y, v) in enumerate(zip(proposals, acceptance_uniforms)):
        wy = 1+1/y+math.sqrt(1+1/y)
        accept = v < min(1., wy/wx)
        if t >= burn:
            accepted += int(accept)
            changed += int(accept and y != x)
        if accept:
            x, wx = y, wy
        if t >= burn:
            out.append(x)
    return out, accepted/keep, changed/keep, time.perf_counter()-start

p6_draws, p6_accept, p6_change, p6_elapsed = p6_independence_mh()
p6_zeta = special.zeta(1.5, 1)
p6_functions = [('P(K<=10)', np.array([k <= 10 for k in p6_draws], dtype=float),
                 1-special.zeta(1.5, 11)/p6_zeta),
                ('P(K<=100)', np.array([k <= 100 for k in p6_draws], dtype=float),
                 1-special.zeta(1.5, 101)/p6_zeta),
                ('E[1/K]', np.array([1/k for k in p6_draws]), special.zeta(2.5,1)/p6_zeta)]
p6_rows = []
for p6_name, p6_values, p6_truth in p6_functions:
    p6_summary = summarize_samples(p6_values)
    p6_rows.append({'observable': p6_name, 'estimate': p6_summary['mean'], 'exact': p6_truth,
                    'ESS': p6_summary['ess'], 'MCSE': p6_summary['mcse_mean'],
                    '95% lower': p6_summary['mean']-1.96*p6_summary['mcse_mean'],
                    '95% upper': p6_summary['mean']+1.96*p6_summary['mcse_mean']})
print(f'MH acceptance={p6_accept:.4f}; state-change fraction={p6_change:.4f}; '
      f'largest sampled integer={max(p6_draws):,}; no upper cutoff was used.')
print(pd.DataFrame(p6_rows).to_string(index=False, float_format=lambda x:f'{x:.7g}'))
p6_fig, p6_axes = plt.subplots(1, 2, figsize=(12, 3.5))
p6_grid = np.arange(1,31)
p6_small = np.array([k for k in p6_draws if k <= 30], dtype=int)
p6_counts = np.bincount(p6_small, minlength=31)[1:]/len(p6_draws)
p6_axes[0].plot(p6_grid, p6_grid.astype(float)**-1.5/p6_zeta, 'o-', label='exact')
p6_axes[0].plot(p6_grid, p6_counts, 'x', label='MCMC')
p6_axes[0].set(xlabel='k', ylabel='probability', title='Power-law PMF (displaying k<=30)', yscale='log')
p6_axes[0].legend()
p6_tail_grid = np.array([1,2,5,10,20,50,100,200,500,1000,2000,5000,10000])
p6_tail_emp = np.array([sum(k > t for k in p6_draws)/len(p6_draws) for t in p6_tail_grid])
p6_axes[1].loglog(p6_tail_grid, special.zeta(1.5,p6_tail_grid+1)/p6_zeta, '-', label='exact')
p6_axes[1].loglog(p6_tail_grid, p6_tail_emp, 'o', label='MCMC')
p6_axes[1].set(xlabel='threshold t', ylabel='P(K>t)', title='Tail survival probability')
p6_axes[1].legend(); plt.tight_layout(); plt.show()
''')

md(r'''
## 7. Metropolis–Hastings for a finite Zipf distribution ($M=68$)

The exponent is not specified in the question. We use **$a=1.5$** for the numerical example; the implementation accepts any real $a$ because a finite positive support is always normalizable (the usual Zipf case has $a>0$).
$$\pi_k=\frac{k^{-a}}{H_{M,a}},\qquad H_{M,a}=\sum_{j=1}^M j^{-a}.$$
From the current state $x$, propose $y$ uniformly from $\{1,\ldots,M\}$. Since $q(y\mid x)=q(x\mid y)=1/M$, accept with
$$\alpha(x,y)=\min\{1,(x/y)^a\},\qquad
\log\alpha(x,y)=\min\{0,a(\log x-\log y)\}.$$
All states communicate in one proposed step with positive acceptance, and proposing $y=x$ gives a self-loop. Hence this finite irreducible, aperiodic, reversible chain converges to the Zipf target. Uniform proposals are simple but frequently propose low-probability large values when $a$ is large; acceptance, ESS and MCSE quantify that cost. A tail-matched independence proposal as in Problem 6 could improve efficiency.

We compare the empirical PMF, mean and variance against the normalized finite sum. Mean uncertainty uses autocorrelation-aware ESS. The PMF total-variation error is $\frac12\sum_{k=1}^{68}|\widehat p_k-\pi_k|$. The variance estimate is descriptive; its MCSE is not being inferred from the mean's ESS.
''')

code(r'''
def p7_zipf_mh(M=68, a=1.5, keep=100_000, burn=5000, seed=2520707):
    if int(M) != M or M < 2 or not np.isfinite(a):
        raise ValueError('Require an integer M>=2 and a finite exponent a.')
    rng = np.random.default_rng(seed)
    grid = np.arange(1, M+1)
    logw = -a*np.log(grid)
    proposals = rng.integers(0, M, keep+burn)
    log_uniforms = np.log1p(-rng.random(keep+burn))
    x, accepted, changed = M-1, 0, 0
    samples = np.empty(keep, dtype=int)
    start = time.perf_counter()
    for t, (y, logu) in enumerate(zip(proposals, log_uniforms)):
        accept = logu < min(0., logw[y]-logw[x])
        if t >= burn:
            accepted += int(accept)
            changed += int(accept and y != x)
        if accept:
            x = y
        if t >= burn:
            samples[t-burn] = x+1
    return samples, accepted/keep, changed/keep, time.perf_counter()-start

p7_M, p7_a = 68, 1.5
p7_draws, p7_accept, p7_change, p7_elapsed = p7_zipf_mh(M=p7_M, a=p7_a)
p7_grid = np.arange(1, p7_M+1)
p7_logw = -p7_a*np.log(p7_grid)
p7_pmf = np.exp(p7_logw-special.logsumexp(p7_logw))
p7_exact_mean = np.dot(p7_grid, p7_pmf)
p7_exact_var = np.dot((p7_grid-p7_exact_mean)**2, p7_pmf)
p7_empirical = np.bincount(p7_draws, minlength=p7_M+1)[1:]/len(p7_draws)
p7_summary = summarize_samples(p7_draws, elapsed=p7_elapsed)
print(pd.DataFrame([{'a': p7_a, 'M': p7_M, 'mean': p7_summary['mean'], 'exact mean': p7_exact_mean,
                     'variance': p7_summary['variance'], 'exact variance': p7_exact_var,
                     'MCSE mean': p7_summary['mcse_mean'], 'ESS': p7_summary['ess'],
                     'acceptance': p7_accept, 'state-change fraction': p7_change,
                     'TV distance': .5*np.abs(p7_empirical-p7_pmf).sum()}]).to_string(index=False,
                      float_format=lambda x:f'{x:.6f}'))
print(f'95% mean interval: [{p7_summary["mean"]-1.96*p7_summary["mcse_mean"]:.6f}, '
      f'{p7_summary["mean"]+1.96*p7_summary["mcse_mean"]:.6f}]')
p7_fig, p7_axes = plt.subplots(1,2,figsize=(12,3.5))
p7_axes[0].plot(p7_grid,p7_pmf,'-',label='exact')
p7_axes[0].plot(p7_grid,p7_empirical,'.',label='MCMC')
p7_axes[0].set(xlabel='k',ylabel='probability',yscale='log',title=f'Finite Zipf: M={p7_M}, a={p7_a}')
p7_axes[0].legend()
p7_axes[1].plot(np.arange(1,len(p7_draws)+1),np.cumsum(p7_draws)/np.arange(1,len(p7_draws)+1))
p7_axes[1].axhline(p7_exact_mean,color='black',linestyle='--',label='exact mean')
p7_axes[1].set(xlabel='retained iteration',ylabel='running mean',title='Running mean and exact benchmark')
p7_axes[1].legend(); plt.tight_layout(); plt.show()
''')

md(r'''
### Interpretation of the numerical results in Problems 1–7

The geometry checks in Problems 1–2 agree with the required radial laws and coordinate moments. Radius errors for the sphere are at floating-point roundoff scale. The two sphere algorithms sample the same target, so their small numerical differences are Monte Carlo fluctuations.

For Problem 3, the references are $\pi$, $7.6766100019$, and $6.220960574\times10^{-16}$. The fixed-seed importance estimate is about $6.2683\times10^{-16}$ with relative MCSE $0.43\%$; it gives useful accuracy with 500,000 draws even though crude sampling would require about $1.6\times10^{17}$ draws for just 10% relative MCSE. Each reported interval covers its corresponding reference in this run; this is an empirical check, not a guarantee of simultaneous 95% coverage across all reported quantities.

The Batman estimates are approximately $48.4412$ (rectangle hits) and $48.4161$ (conditional heights), compared with the exact $48.4244$. Conditioning reduces the per-draw variance by a factor of about 9.2, illustrating the benefit of integrating out the vertical uniform variable.

For the constrained strings, the exact expectation is $41.61177$, while the four-chain average is $41.60192$ with MCSE about $0.030$. Split-$\widehat R$ is approximately $1.0001$, and chains started from different count extremes agree. The infinite-support sampler accepts about 88.5% of proposals, reaches integers above $2\times10^{10}$, and reproduces the bounded observables and heavy tail without requiring nonexistent moments. In contrast, the uniform-proposal finite Zipf sampler accepts only about 17.3%; its effective sample size is much smaller than the 100,000 retained draws. Its mean still agrees with the exact $6.36624$ within the reported Monte Carlo interval. This comparison illustrates that choosing a proposal with suitable target mass and tail behavior strongly affects efficiency, even when both MH chains are correct.
''')

Path('/home/jiangye/courses/SI252/HW3/.work/part1_cells.json').write_text(json.dumps(cells, indent=1), encoding='utf-8')
print(f'Wrote {len(cells)} notebook cells')
