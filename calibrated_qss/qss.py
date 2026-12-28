"""Null-calibrated quasi-steady-state (QSS) stability of the aperiodic exponent.

Raw index:   QSS = 1 - sd(b) / mean(b), with b the exponent in successive windows.
Problem:     even a perfectly stationary signal gives sd(b) > 0, because each window
             is a finite sample; and dividing by mean(b) ties the index to the slope.
Calibration: excess = log2(sd(b) / sd expected from a stationary signal with the
             same power spectrum). 0 = as steady as estimation allows, >0 = less steady.
"""
import numpy as np
from scipy.signal import welch

WIN_S = 10                       # non-overlapping, so neighbours share no samples
FIT, PEAKS = (2, 30), (7, 16)    # leave out alpha and spindle peaks


def exponents(x, fs, win_s=WIN_S):
    n = int(win_s * fs)
    w = x[:len(x) // n * n].reshape(-1, n)
    f, p = welch(w, fs, nperseg=int(2 * fs), axis=-1)
    m = (f >= FIT[0]) & (f <= FIT[1]) & ~((f >= PEAKS[0]) & (f <= PEAKS[1]))
    return -np.polyfit(np.log10(f[m]), np.log10(p[:, m]).T, 1)[0]


def raw_qss(b):
    return 1 - b.std(ddof=1) / abs(b.mean())


def lag1(b):
    d = b - b.mean()
    return float((d[1:] * d[:-1]).sum() / (d ** 2).sum())


def stationary_surrogate(x, rng):
    """Same spectrum over the whole segment, with all changes over time removed."""
    s = np.fft.rfft(x - x.mean())
    phase = np.exp(2j * np.pi * rng.random(len(s)))
    phase[0] = 1
    if len(x) % 2 == 0:
        phase[-1] = 1
    return np.fft.irfft(np.abs(s) * phase, n=len(x))


def calibrated(x, fs, rng, n_surr=100):
    b = exponents(x, fs)
    nulls = [exponents(stationary_surrogate(x, rng), fs) for _ in range(n_surr)]
    sd0 = np.array([n.std(ddof=1) for n in nulls])
    sd = b.std(ddof=1)
    return dict(windows=len(b), exponent=b.mean(), sd=sd, null_sd=sd0.mean(),
                raw_qss=raw_qss(b), null_qss=np.mean([raw_qss(n) for n in nulls]),
                excess=np.log2(sd / sd0.mean()), p_unsteady=(1 + (sd0 >= sd).sum()) / (1 + n_surr),
                lag1=lag1(b), lag1_excess=lag1(b) - np.mean([lag1(n) for n in nulls]))
