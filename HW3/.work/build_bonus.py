import json
from pathlib import Path

OUT = Path(__file__).parent
cells = []
def md(s):
    cells.append({'cell_type':'markdown', 'metadata':{}, 'source':s.strip()})
def code(s):
    cells.append({'cell_type':'code', 'metadata':{}, 'execution_count':None, 'outputs':[], 'source':s.strip()})

md(r'''
### 16E. Exact enumeration, reproducible implementation, and diagnostics

The sites are indexed row by row. Edges join each site to its right and lower neighbor modulo 4; this gives **32 distinct undirected edges**. We enumerate all $2^{16}$ states and normalize with log-sum-exp. Our eight independent chains start at four all-positive and four all-negative states. Every run uses 5,000 warm-up and 20,000 retained iterations per chain. One random-scan Gibbs iteration consists of 16 coordinate draws **with replacement**; each MH iteration consists of one proposal. Retained states include every rejection.

For a transparent cost comparison, exact Locally Balanced MH evaluates all 16 neighboring energies, while GwG obtains all scores from the analytic gradient of the natural extension. Neither uses the enumeration as a sampling shortcut. Both methods use identical random numbers to check their mathematical equivalence; the eight chains **within** each method have independent seeded generators. The extra sensitivity and nonlinear-target experiments use the same chain lengths.

Timing separates setup, warm-up, and retained sampling. Chains are vectorized across eight rows on the same CPU. ESS/s divides the combined eight-chain ESS by the wall time for generating the retained samples (excluding diagnostics, plotting, and warm-up). The reported RNG setup time is already allocated proportionally to warm-up and retained sampling; it must not be added again. Gibbs and MH iterations have different costs, so ESS/recorded iteration and ESS/s are both reported. Here ESS/iteration means ESS divided by the number of individual chain records, $8\times20{,}000$.

We use FFT autocovariances and Geyer's initial-positive paired sequence, made monotone before summing. For multiple chains the variance estimate includes the between-chain term, $\widehat V^+=(n-1)W/n+B/n$, and $\widehat\rho_t=1-(W-\overline{\widehat\gamma_t})/\widehat V^+$. We also report the maximum of rank-normalized split-$\widehat R$ and its folded counterpart. A run is flagged when $\widehat R>1.01$ or any chain has fewer than five positive/negative mode switches. A switch ignores intervening zero magnetization. This conservative screening rule is diagnostic, not a proof of convergence. ESS values for flagged runs must not be interpreted as reliable effective sample counts.
''')
code(r'''
import os
p16_setup_start = time.perf_counter()
p16_L, p16_d = 4, 16
p16_edges = np.array([(r*4+c, r*4+(c+1)%4) for r in range(4) for c in range(4)]
                     + [(r*4+c, ((r+1)%4)*4+c) for r in range(4) for c in range(4)])
assert len({tuple(sorted(e)) for e in p16_edges}) == 32
p16_adjacency = np.zeros((16,16), dtype=float)
for a, b in p16_edges:
    p16_adjacency[a,b] = p16_adjacency[b,a] = 1
assert np.all(p16_adjacency.sum(axis=1) == 4)
p16_subset = np.array([0,1,4,5])
p16_states = (2*((np.arange(2**16, dtype=np.uint32)[:,None]
                     >> np.arange(16)) & 1).astype(np.int8)-1)
p16_bonds = (p16_states[:,p16_edges[:,0]] * p16_states[:,p16_edges[:,1]]).sum(axis=1)
p16_m_all = p16_states.mean(axis=1)
p16_m_grid = np.arange(-16,17,2)/16
p16_bins = ((p16_states.sum(axis=1)+16)//2).astype(int)
p16_warm, p16_keep, p16_nchains = 5000, 20000, 8
p16_initial = np.vstack([np.ones((4,16), dtype=np.int8), -np.ones((4,16), dtype=np.int8)])
p16_seeds = [16101 + 101*c for c in range(8)]

def p16_reference(J, kappa=0.0):
    score = J*p16_bonds + kappa*np.tanh(0.5*p16_states[:,p16_subset].sum(axis=1))
    logZ = special.logsumexp(score)
    prob = np.exp(score-logZ)
    pmf = np.bincount(p16_bins, weights=prob, minlength=17)
    return {'J': J, 'kappa': kappa, 'logZ': logZ, 'Z': np.exp(logZ),
            'pmf': pmf, 'prob': prob, 'E[m]': prob@p16_m_all,
            'E[|m|]': prob@np.abs(p16_m_all), 'E[m^2]': prob@(p16_m_all**2)}

def p16_energy(x, J, kappa=0.0):
    return (J*(x[...,p16_edges[:,0]]*x[...,p16_edges[:,1]]).sum(axis=-1)
            + kappa*np.tanh(0.5*x[...,p16_subset].sum(axis=-1)))

def p16_exact_scores(x, J, kappa=0.0):
    # Explicit neighboring energy evaluations, for the exact-ratio baseline.
    neighbors = np.repeat(x[:,None,:], 16, axis=1)
    ii = np.arange(16)
    neighbors[:,ii,ii] *= -1
    return p16_energy(neighbors,J,kappa)-p16_energy(x,J,kappa)[:,None]

def p16_gradient_scores(x, J, kappa=0.0, lam=0.0):
    grad = J*(x@p16_adjacency)
    h = 0.5*x[:,p16_subset].sum(axis=1)
    grad[:,p16_subset] += (0.5*kappa*(1-np.tanh(h)**2))[:,None]
    grad[:,0] += 2*lam*x[:,0]
    return -2*x*grad

def p16_logq(scores):
    logits = scores/2
    return logits-special.logsumexp(logits,axis=1,keepdims=True)

def p16_run(method, J, kappa=0.0, lam=0.0, seeds=p16_seeds):
    t_setup = time.perf_counter()
    generators = [np.random.default_rng(seed) for seed in seeds]
    # Pre-generation time is accounted for separately; sampling time below includes it
    # proportionally in the retained-time denominator and the warm-up-time denominator.
    steps = p16_warm+p16_keep
    n_updates = 16 if method == 'Gibbs' else 1
    u = np.stack([g.random((steps,n_updates,2)) for g in generators],axis=1)
    rng_seconds = time.perf_counter()-t_setup
    x = p16_initial.copy()
    row = np.arange(8)
    mags = np.empty((8,p16_keep)); spin1 = np.empty_like(mags)
    accepted = np.zeros(8,dtype=int); proposals1 = np.zeros(8,dtype=int)
    changes = np.zeros(8,dtype=int); endpoints = np.zeros(8,dtype=int)
    start = time.perf_counter()
    for t in range(steps):
        if t == p16_warm:
            warm_seconds = time.perf_counter()-start + rng_seconds*p16_warm/steps
            start = time.perf_counter()
        old = x.copy()
        if method == 'Gibbs':
            for sub in range(16):
                i = np.minimum((16*u[t,:,sub,0]).astype(int),15)
                # Exact difference for the selected flip; valid for nonlinear target too.
                y = x.copy(); y[row,i] *= -1
                delta = p16_energy(y,J,kappa)-p16_energy(x,J,kappa)
                flip = u[t,:,sub,1] < special.expit(delta)
                x[flip] = y[flip]
                if t >= p16_warm:
                    changes += flip
        else:
            if method == 'Uniform-Flip MH':
                i = np.minimum((16*u[t,:,0,0]).astype(int),15)
                lq = None
            else:
                score = (p16_exact_scores(x,J,kappa) if method == 'Locally Balanced MH'
                         else p16_gradient_scores(x,J,kappa,lam))
                lq = p16_logq(score)
                cdf = np.cumsum(np.exp(lq),axis=1)
                cdf[:,-1] = 1.0
                i = np.sum(u[t,:,0,0,None] > cdf,axis=1)
            y = x.copy(); y[row,i] *= -1
            log_alpha = p16_energy(y,J,kappa)-p16_energy(x,J,kappa)
            if lq is not None:
                reverse_score = (p16_exact_scores(y,J,kappa) if method == 'Locally Balanced MH'
                                 else p16_gradient_scores(y,J,kappa,lam))
                log_alpha += p16_logq(reverse_score)[row,i]-lq[row,i]
            accept = np.log(np.maximum(u[t,:,0,1],np.finfo(float).tiny)) < np.minimum(0,log_alpha)
            x[accept] = y[accept]
            if t >= p16_warm:
                accepted += accept; changes += accept; proposals1 += (i == 0)
        if t >= p16_warm:
            k = t-p16_warm
            mags[:,k] = x.mean(axis=1); spin1[:,k] = x[:,0]
            endpoints += np.any(x != old,axis=1)
    sample_seconds = time.perf_counter()-start + rng_seconds*p16_keep/steps
    return {'method':method,'J':J,'kappa':kappa,'lambda':lam,'m':mags,'x1':spin1,
            'warm_seconds':warm_seconds,'sample_seconds':sample_seconds,
            'rng_setup_seconds':rng_seconds,'acceptance':accepted/(p16_keep),
            'change_fraction':changes/(p16_keep*n_updates),
            'endpoint_change':endpoints/p16_keep,'proposal1':proposals1/p16_keep}

def p16_basic_rhat(a):
    n = a.shape[1]
    W = np.var(a,axis=1,ddof=1).mean()
    B = n*np.var(a.mean(axis=1),ddof=1)
    if W == 0:
        return 1.0 if B == 0 else np.inf
    return max(1.0, np.sqrt(((n-1)*W/n+B/n)/W))

def p16_split_rhat(a):
    h = a.shape[1]//2
    split = np.concatenate([a[:,:h],a[:,-h:]],axis=0)
    def rank_normalize(v):
        rank = stats.rankdata(v.ravel(),method='average')
        return stats.norm.ppf((rank-0.375)/(len(rank)+0.25)).reshape(v.shape)
    return max(p16_basic_rhat(rank_normalize(split)),
               p16_basic_rhat(rank_normalize(np.abs(split-np.median(split)))))

def p16_multichain_ess(a):
    c,n = a.shape
    W = np.var(a,axis=1,ddof=1).mean()
    B = n*np.var(a.mean(axis=1),ddof=1)
    varplus = (n-1)*W/n+B/n
    if varplus == 0:
        return np.nan, np.inf, np.ones(n)
    z = a-a.mean(axis=1,keepdims=True)
    nfft = 1 << (2*n-1).bit_length()
    f = np.fft.rfft(z,n=nfft,axis=1)
    autocov = np.fft.irfft(f*f.conjugate(),n=nfft,axis=1)[:,:n]/n
    rho = 1-(W-autocov.mean(axis=0))/varplus
    rho[0] = 1
    tau = tau_from_acf(rho)
    return min(c*n,c*n/tau), tau, rho

def p16_switches(a):
    result = []
    for chain in a:
        signs = np.sign(chain[chain != 0])
        result.append(np.count_nonzero(signs[1:] != signs[:-1]))
    return np.array(result)

def p16_diagnose(result, reference):
    m = result['m']; n = m.size
    empirical = np.bincount(np.rint((m.ravel()+1)*8).astype(int),minlength=17)/n
    ess_m,tau,rho = p16_multichain_ess(m)
    ess_abs,_,_ = p16_multichain_ess(abs(m)); ess_x1,_,_ = p16_multichain_ess(result['x1'])
    rhat = max(p16_split_rhat(m),p16_split_rhat(result['x1']))
    switches = p16_switches(m)
    flag = rhat>1.01 or switches.min()<5
    result.update({'pmf':empirical,'acf':rho,'switches':switches,'flag':flag})
    return {'Sampler':result['method'], 'MH accept.':np.nan if result['method']=='Gibbs' else result['acceptance'].mean(),
            'TV(m)':0.5*abs(empirical-reference['pmf']).sum(), 'ESS(m)':ess_m,
            'ESS(|m|)':ess_abs,'ESS(x1)':ess_x1,'ESS/s':ess_m/result['sample_seconds'],
            'ESS/iteration':ess_m/n,'tau(m)':tau,'Rhat max':rhat,
            'switches min':switches.min(),'switches total':switches.sum(),
            'change/update':result['change_fraction'].mean(),
            'change/record':result['endpoint_change'].mean(),
            'sample seconds':result['sample_seconds'],'warm seconds':result['warm_seconds'],
            'rng setup seconds':result['rng_setup_seconds'],
            'status':'FLAG: limited convergence evidence' if flag else 'screen passed'}

p16_refs = {J:p16_reference(J) for J in (0.2,0.8)}
print('CPU:',platform.processor() or platform.machine(),'| logical CPUs:',os.cpu_count())
try:
    cpu_lines = [line.strip() for line in open('/proc/cpuinfo') if line.startswith('model name')]
    if cpu_lines: print(cpu_lines[0])
except OSError:
    pass
print('Independent chain seeds:',p16_seeds)
print('Warm-up / retained per chain:',p16_warm,p16_keep,'| chains:',p16_nchains)
print('Enumeration + function-definition setup seconds:',time.perf_counter()-p16_setup_start)
display(pd.DataFrame([{k:v for k,v in r.items() if k not in ('pmf','prob')} for r in p16_refs.values()]))
display(pd.DataFrame({'m':p16_m_grid, **{f'exact PMF J={J}':r['pmf'] for J,r in p16_refs.items()}}))

# Independently verify all 65,536 exact single-flip scores, not only visited states.
for start in range(0,len(p16_states),4096):
    batch = p16_states[start:start+4096]
    np.testing.assert_allclose(p16_exact_scores(batch,0.2),p16_gradient_scores(batch,0.2),atol=2e-14)
print('All-state exact-score / gradient-score equality verified.')
''')
code(r'''
p16_methods = ['Gibbs','Uniform-Flip MH','Locally Balanced MH','GwG']
p16_runs = {}; p16_tables = {}
for J in (0.2,0.8):
    rows = []
    for method in p16_methods:
        run = p16_run(method,J)
        p16_runs[J,method] = run
        rows.append(p16_diagnose(run,p16_refs[J]))
        print(f'J={J:.2f}, {method}: retained sampling {run["sample_seconds"]:.2f}s')
    p16_tables[J] = pd.DataFrame(rows)
    print(f'\nJ={J:.2f}; MH accept. NaN means N/A for Gibbs')
    display(p16_tables[J][['Sampler','MH accept.','TV(m)','ESS(m)','ESS(|m|)','ESS/s']])
    display(p16_tables[J][['Sampler','ESS(x1)','ESS/iteration','tau(m)','Rhat max','switches min','switches total']])
    display(p16_tables[J][['Sampler','change/update','change/record','sample seconds','warm seconds','rng setup seconds','status']])
    # Same random streams plus equivalent transition rules must give the same paths.
    for observable in ('m','x1'):
        np.testing.assert_array_equal(p16_runs[J,'Locally Balanced MH'][observable],p16_runs[J,'GwG'][observable])
print('LB and GwG retained trajectories match exactly at both interaction strengths.')
''')
code(r'''
# Four required figure types for each interaction strength.
for J in (0.2,0.8):
    fig,axs = plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for ax,method in zip(axs.flat,p16_methods):
        run = p16_runs[J,method]
        ax.plot(p16_m_grid,p16_refs[J]['pmf'],'ko-',ms=3,label='exact')
        ax.plot(p16_m_grid,run['pmf'],'s--',ms=3,label='empirical')
        ax.set_title(method); ax.set_xlabel('magnetization m'); ax.set_ylabel('probability'); ax.legend()
    fig.suptitle(f'16E: magnetization PMFs, J={J}'); fig.tight_layout(); plt.show()
    fig,axs = plt.subplots(4,1,figsize=(11,9),sharex=True)
    for ax,method in zip(axs,p16_methods):
        run = p16_runs[J,method]
        # Display every 10th value; switching diagnostics use all 20,000 values.
        for c in (0,4):
            ax.plot(np.arange(0,p16_keep,10),run['m'][c,::10],lw=.6,alpha=.8,
                    label=f'chain {c+1}, switches={run["switches"][c]}')
        ax.set_ylim(-1.05,1.05); ax.set_ylabel('m'); ax.set_title(method); ax.legend(loc='upper right')
    axs[-1].set_xlabel('retained iteration'); fig.suptitle(f'16E: representative traces, J={J}')
    fig.tight_layout(); plt.show()
    fig,ax = plt.subplots(figsize=(9,4))
    for method in p16_methods:
        ax.plot(np.arange(1001),p16_runs[J,method]['acf'][:1001],label=method)
    ax.set(xlabel='lag (recorded iterations)',ylabel='multichain autocorrelation',
           title=f'16E: magnetization autocorrelation, J={J}'); ax.legend(); plt.show()
    fig,ax = plt.subplots(figsize=(10,4))
    tab = p16_tables[J]
    bars = ax.bar(tab['Sampler'],tab['ESS/s'],color=['C0','C1','C2','C3'])
    for bar,run_method in zip(bars,p16_methods):
        if p16_runs[J,run_method]['flag']: bar.set_hatch('//')
    ax.set(ylabel='estimated ESS(m) / sampling second',
           title=f'16E: efficiency, J={J}; hatching = convergence flag')
    plt.show()
    print(f'All-chain mode diagnostics, J={J}:')
    display(pd.DataFrame([{'Sampler':method,'chain':c+1,'initial sign':int(p16_initial[c,0]),
                          'mean m':p16_runs[J,method]['m'][c].mean(),
                          'mode switches':int(p16_runs[J,method]['switches'][c])}
                         for method in p16_methods for c in range(8)]))
    display(pd.DataFrame({'m':p16_m_grid,'exact':p16_refs[J]['pmf'],
                         **{method:p16_runs[J,method]['pmf'] for method in p16_methods}}))
''')
md(r'''
**Interpretation of 16E.** Spin-flip symmetry makes $E[m]=0$ for both targets. At $J=0.20$, disordered states have substantial mass and the chains can cross between signs frequently. At $J=0.80$, aligned states dominate, and every local method must cross low-probability intermediate magnetizations to change modes. A pooled histogram from four positive and four negative starts can look accurate even when the individual chains have not mixed: inspect the chain means, switch counts, and $\widehat R$ together with TV distance. The printed diagnostics, rather than a visually attractive pooled PMF, determine the reported convergence status.

LB and GwG have equal acceptances, PMFs, ESS, and paths here because the exact and gradient scores coincide, and we intentionally coupled their random streams. Runtime differs because this exact-ratio baseline evaluates all neighboring energies. On an Ising graph, an optimized exact-difference implementation can reuse local fields and has the same computational complexity as the gradient implementation; the timing here is **not** an intrinsic GwG advantage. For a neural energy function, a single backward pass can be much cheaper than 16 (or $d$) separate neighboring forward evaluations. Gibbs performs 16 updates per recorded iteration, which must be kept in mind when interpreting iteration-based efficiency.
''')

md(r'''
### 16F(c). Sensitivity to the continuous extension

The discrete energy and exact MH target ratio below remain unchanged. Only the gradient-informed proposal depends on $\lambda$. We reuse the $\lambda=0$ run and repeat the full eight-chain protocol for $\lambda=0.5,1.5$ at $J=0.20$. Proposal frequencies count **attempted** flips of spin 1, including rejected proposals. The extra $-4\lambda$ in its score multiplies its proposal weight by $e^{-2\lambda}$, so the expected effect is a slower spin-1 trajectory, even when the overall acceptance remains high.
''')
code(r'''
p16_sensitivity = {0.0:p16_runs[0.2,'GwG']}
p16_sensitivity_rows = []
for lam in (0.0,0.5,1.5):
    run = p16_sensitivity.get(lam)
    if run is None:
        run = p16_run('GwG',0.2,lam=lam)
        p16_sensitivity[lam] = run
    row = p16_diagnose(run,p16_refs[0.2])
    row = {'lambda':lam,'Pr(propose spin 1)':run['proposal1'].mean(),**row}
    row['ESS(x1)/s'] = row['ESS(x1)']/run['sample_seconds']
    p16_sensitivity_rows.append(row)
p16_sensitivity_table = pd.DataFrame(p16_sensitivity_rows)
display(p16_sensitivity_table[['lambda','Pr(propose spin 1)','MH accept.','ESS(x1)','ESS(m)',
                               'ESS/s','ESS(x1)/s','TV(m)','Rhat max','status']])
fig,axs = plt.subplots(1,2,figsize=(11,4))
axs[0].plot(p16_sensitivity_table['lambda'],p16_sensitivity_table['Pr(propose spin 1)'],'o-')
axs[0].set(xlabel='lambda',ylabel='attempted spin-1 proposal fraction')
axs[1].plot(p16_sensitivity_table['lambda'],p16_sensitivity_table['ESS(x1)'],'o-',label='ESS(x1)')
axs[1].plot(p16_sensitivity_table['lambda'],p16_sensitivity_table['ESS(m)'],'s-',label='ESS(m)')
axs[1].set(xlabel='lambda',ylabel='estimated ESS'); axs[1].legend()
fig.suptitle('16F: identical discrete target, different continuous extensions'); fig.tight_layout(); plt.show()
''')
md(r'''
Different extensions of the same discrete PMF can have substantially different mixing: suppressing spin 1 produces persistent dependence in $x_1$ and may reduce magnetization ESS as well. A high acceptance rate alone does not imply efficient exploration. Exact MH correction includes both proposal normalizers and the **unchanged discrete** energy difference, so detailed balance still holds for every finite $\lambda$. It restores the target measure; it does not restore the mixing speed of the original proposal.
''')

# Theory for the nonlinear extension is inserted by the assembly script before this part.
md(r'''
### Research extension: experiment and separation of target/proposal effects

We set $J=0.20$ and $S=\{0,1,4,5\}$, the top-left $2\times2$ block. For each $\kappa\in\{0,0.5,1\}$ we compute a **new** exact 65,536-state PMF. We compare exact-ratio LB with GwG under the same target at that $\kappa$. In addition to acceptance, TV, ESS and runtime, proposal quality is quantified by the target-averaged total variation between the two 16-way proposal distributions and the target-averaged root-mean-square score error. Thus a change in the stationary target is not confused with a change in the proposal approximation. This experiment repeats the 8-chain, 5,000/20,000 protocol; $\kappa=0$ reuses 16E.
''')
code(r'''
p16_research_rows = []; p16_research_refs = {}; p16_research_runs = {}
for kappa in (0.0,0.5,1.0):
    ref = p16_reference(0.2,kappa); p16_research_refs[kappa] = ref
    tv_q = 0.0; score_mse = 0.0
    for start in range(0,len(p16_states),2048):
        batch = p16_states[start:start+2048]; weights = ref['prob'][start:start+2048]
        exact = p16_exact_scores(batch,0.2,kappa)
        approx = p16_gradient_scores(batch,0.2,kappa)
        q_exact = np.exp(p16_logq(exact)); q_approx = np.exp(p16_logq(approx))
        tv_q += weights@(0.5*np.abs(q_exact-q_approx).sum(axis=1))
        score_mse += weights@np.mean((exact-approx)**2,axis=1)
    for method in ('Locally Balanced MH','GwG'):
        run = p16_runs[0.2,method] if kappa==0 else p16_run(method,0.2,kappa=kappa)
        p16_research_runs[kappa,method] = run
        row = p16_diagnose(run,ref)
        p16_research_rows.append({'kappa':kappa,'E_target[m]':ref['E[m]'],
                                 'proposal TV':tv_q if method=='GwG' else 0.0,
                                 'score RMSE':np.sqrt(score_mse) if method=='GwG' else 0.0,**row})
p16_research_table = pd.DataFrame(p16_research_rows)
display(p16_research_table[['kappa','Sampler','E_target[m]','proposal TV','score RMSE',
                            'MH accept.','TV(m)','ESS(m)','ESS(x1)','ESS/s','sample seconds','Rhat max','status']])
fig,axs = plt.subplots(1,3,figsize=(14,4),sharey=True)
for ax,kappa in zip(axs,(0.0,0.5,1.0)):
    ax.plot(p16_m_grid,p16_research_refs[kappa]['pmf'],'ko-',ms=3,label='exact')
    for method in ('Locally Balanced MH','GwG'):
        ax.plot(p16_m_grid,p16_research_runs[kappa,method]['pmf'],'--',label=method)
    ax.set(title=f'kappa={kappa}',xlabel='magnetization'); ax.legend(fontsize=8)
axs[0].set_ylabel('probability'); fig.suptitle('Research extension: each panel has its own target')
fig.tight_layout(); plt.show()
display(pd.DataFrame({'m':p16_m_grid,**{f'exact kappa={k}':r['pmf'] for k,r in p16_research_refs.items()}}))
''')
md(r'''
At $\kappa=0$ the scores and transition kernels agree exactly. At positive $\kappa$, the target changes (its exact mean is printed), and the smooth nonlinear term causes a nonzero gradient score error, so LB and GwG need not have equal acceptance, trajectories or ESS. The within-$\kappa$ comparison isolates this approximation effect. Our proposal-TV and score-RMSE calculations average over the exact target, not only over visited states. MH uses exact energies in both methods and therefore retains the correct stationary PMF even when their proposal quality and speed differ. Any observed accuracy difference at finite simulation length is a Monte Carlo/mixing effect, rather than a change to the invariant target.
''')

OUT.joinpath('bonus_experiment_cells.json').write_text(json.dumps(cells,ensure_ascii=False,indent=1))
print('Wrote',len(cells),'bonus experiment cells')
