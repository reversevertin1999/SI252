import os
os.environ['MPLBACKEND']='Agg'
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt, math, time
from scipy import special, stats, integrate

def integrated_autocorr_time(x):
    x=np.asarray(x,dtype=float); n=len(x); z=x-x.mean()
    f=np.fft.rfft(z,n=1<<(2*n-1).bit_length())
    ac=np.fft.irfft(f*f.conj())[:n]
    if ac[0] <= 0: return float(n)
    ac=ac/ac[0]; tau=1.
    last=np.inf
    for i in range(1,n-1,2):
        pair=ac[i]+ac[i+1]
        if pair<=0: break
        pair=min(pair,last); tau+=2*pair; last=pair
    return max(1.,tau)
def effective_sample_size(x):return len(x)/integrated_autocorr_time(x)
def summarize_samples(samples,elapsed=None):
    x=np.asarray(samples); ess=effective_sample_size(x); v=x.var(ddof=1)
    r=dict(mean=x.mean(),variance=v,ess=ess,mcse_mean=np.sqrt(v/ess))
    if elapsed is not None:r['ess_per_second']=ess/elapsed
    return r

def display(x): print(x.to_string() if hasattr(x,'to_string') else x)

start=time.perf_counter()
for i,cell in enumerate(json.load(open('HW3/.work/part2_cells.json'))):
    if cell['cell_type']=='code':
        t=time.perf_counter(); exec(compile(cell['source'],f'cell-{i}','exec'))
        print('CELL',i,'elapsed',time.perf_counter()-t,flush=True)
        plt.close('all')
print('TOTAL SECONDS',time.perf_counter()-start)
# Additional lightweight quantitative checks with generous stochastic tolerance.
assert abs(p11_mean - special.gammainc(9,10) / special.gammainc(8,10) * .8) < 1e-10
for results, m, v in [(p8_results,0,1),(p9_results,.5,1/44),(p11_results,p11_mean,p11_var),(p14_results,0,5/3),(p15_results,-.4,4.84)]:
    for name,r in results.items():
        x=r['samples']; se=summarize_samples(x)['mcse_mean']
        assert abs(x.mean()-m)<max(6*se,.02), (name,x.mean(),m,se)
        assert len(x)==20000
print('PASS: all code cells execute and sample means are within six MCSEs.')
