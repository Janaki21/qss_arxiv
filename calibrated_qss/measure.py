"""Run the main analysis and every robustness version on one 5-minute segment."""
import numpy as np
from artifacts import clean_windows, enough
from qss import calibrated, peaks

VERSIONS = {                     # window s, fit, surrogates, channel, reject artifacts
    "main": (10, "line", 100, 0, True),
    "no_rejection": (10, "line", 100, 0, False),
    "win_5s": (5, "line", 100, 0, True),
    "win_20s": (20, "line", 100, 0, True),
    "specparam": (10, "specparam", 20, 0, True),
    "channel_2": (10, "line", 100, 1, True),
}


def measure(signals, signals_hf, fs, seed):
    """signals: one segment from channel 1 and channel 2 (None if that channel is unusable)."""
    rows = []
    for k, (name, (win, fit, n_surr, ch, reject)) in enumerate(VERSIONS.items()):
        x = signals[ch]
        if x is None:
            rows.append(dict(version=name, usable=False, kept=np.nan)); continue
        rng = np.random.default_rng(list(seed) + ([] if name == "main" else [k]))
        keep = clean_windows(x, fs, win, signals_hf[ch]) if reject else np.ones(len(x) // int(win * fs), bool)
        row = dict(version=name, usable=bool(enough(keep)), kept=keep.mean())
        if row["usable"]:
            row |= calibrated(x, fs, rng, n_surr, keep, win, fit)
            if name == "main":
                row |= peaks(x, fs, keep, rng)
        rows.append(row)
    return rows
