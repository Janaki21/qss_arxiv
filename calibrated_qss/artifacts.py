"""Reject 10-s windows with extreme amplitude or muscle power. Thresholds: PROTOCOL.md."""
import numpy as np
from scipy.signal import welch

PTP_RATIO = 3.0          # peak-to-peak above 3 x the segment's median window
PTP_ABS_UV = 500.0       # or above 500 microvolts
HF_BAND = (35, 45)       # muscle band: above the 2-30 Hz fit range, below 50/60 Hz mains
HF_RATIO = 1.5           # muscle power above 1.5 x the segment's median window
MIN_KEPT = 2 / 3         # a segment needs at least this share of clean windows


def clean_windows(x, fs, win_s=10, x_hf=None, absolute=True):
    """Boolean mask of windows to keep. x_hf: the same signal before any low-pass filter."""
    n = int(win_s * fs)
    w = x[:len(x) // n * n].reshape(-1, n)
    h = w if x_hf is None else x_hf[:len(w) * n].reshape(-1, n)
    ptp = np.ptp(w, axis=1)
    f, p = welch(h, fs, nperseg=int(2 * fs), axis=-1)
    hf = p[:, (f >= HF_BAND[0]) & (f <= HF_BAND[1])].mean(axis=1)
    bad = (ptp > PTP_RATIO * np.median(ptp)) | (hf > HF_RATIO * np.median(hf))
    if absolute:
        bad |= ptp > PTP_ABS_UV
    return ~bad


def enough(keep):
    return keep.mean() >= MIN_KEPT
