import sys
import math
import time
import platform
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import scipy
from scipy import special, stats, integrate
try:
    from IPython.display import display, Markdown
except ImportError:
    def display(obj):
        print(obj.to_string(index=False) if isinstance(obj, pd.DataFrame) else obj)
    def Markdown(text):
        return text

plt.rcParams.update({'figure.figsize': (9, 4), 'figure.dpi': 110,
                     'axes.grid': True, 'grid.alpha': 0.2,
                     'font.size': 10})
pd.set_option('display.max_columns', 24)
pd.set_option('display.width', 180)

def autocorrelation_fft(x):
    """Biased autocovariance / lag-zero covariance, calculated with an FFT."""
    x = np.asarray(x, dtype=float)
    y = x - x.mean()
    if np.dot(y, y) == 0:
        return np.ones(len(x))
    nfft = 1 << (2 * len(x) - 1).bit_length()
    f = np.fft.rfft(y, n=nfft)
    ac = np.fft.irfft(f * f.conjugate(), n=nfft)[:len(x)]
    return ac / ac[0]

def tau_from_acf(rho):
    """Geyer's initial-positive, monotone paired sums; conservative ESS <= N."""
    n = 2 * (len(rho) // 2)
    pairs = np.asarray(rho[:n]).reshape(-1, 2).sum(axis=1)
    bad = np.flatnonzero(pairs <= 0)
    if len(bad):
        pairs = pairs[:bad[0]]
    if not len(pairs):
        return 1.0
    pairs = np.minimum.accumulate(pairs)
    return max(1.0, -1.0 + 2.0 * float(pairs.sum()))

def integrated_autocorr_time(x):
    return tau_from_acf(autocorrelation_fft(x))

def effective_sample_size(x):
    return len(x) / integrated_autocorr_time(x)

def summarize_samples(samples, elapsed=None):
    x = np.asarray(samples, dtype=float)
    ess = effective_sample_size(x)
    out = {'mean': x.mean(), 'variance': x.var(ddof=1),
           'ess': ess, 'mcse_mean': np.sqrt(x.var(ddof=1) / ess)}
    if elapsed is not None:
        out['ess_per_second'] = ess / elapsed
    return out

print('Python:', sys.version.split()[0], '| NumPy:', np.__version__,
      '| SciPy:', scipy.__version__, '| Matplotlib:', matplotlib.__version__)
print('Platform:', platform.platform(), '| machine:', platform.machine())
print('Fixed seeds are specified beside each experiment. All reported outputs are executed.')
