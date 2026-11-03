import json, math, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import special, stats, integrate

def integrated_autocorr_time(x):
    x=np.asarray(x,dtype=float)
    n=len(x)
    y=x-x.mean()
    if np.dot(y,y)==0:
        return float(n)
    ft=np.fft.rfft(y,n=1 << (2*n-1).bit_length())
    acf=np.fft.irfft(ft*ft.conj())[:n]
    acf/=acf[0]
    pair=acf[1:len(acf)//2*2-1].reshape(-1,2).sum(axis=1)
    positive=np.flatnonzero(pair<=0)
    if len(positive):pair=pair[:positive[0]]
    return max(1.,1+2*np.minimum.accumulate(pair).sum()) if len(pair) else 1.

def effective_sample_size(x):return len(x)/integrated_autocorr_time(x)
def summarize_samples(samples,elapsed=None):
    samples=np.asarray(samples,dtype=float)
    ess=effective_sample_size(samples)
    return {'mean':samples.mean(),'variance':samples.var(ddof=1),'ess':ess,
            'mcse_mean':np.sqrt(samples.var(ddof=1)/ess)}

cells=json.load(open('HW3/.work/part1_cells.json'))
start=time.perf_counter()
for i,c in enumerate(cells):
    if c['cell_type']=='code':
        t=time.perf_counter()
        print(f'CELL {i}', flush=True)
        exec(compile(c['source'],f'part1-cell-{i}','exec'),globals())
        print(f'CELL TIME {time.perf_counter()-t:.3f}',flush=True)
        plt.close('all')
print(f'TOTAL TIME {time.perf_counter()-start:.3f}')
