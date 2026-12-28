"""Step 3: does artifact rejection keep false positives at 5% and block false unsteadiness?

Every signal here is truly steady (drift = 0), so any 'unsteady' result is false.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt
from artifacts import clean_windows, enough
from qss import calibrated
from simulate import FS, SECONDS, noise, signal

BETAS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
HP = butter(4, 15, "high", fs=FS, output="sos")


def add_movement(x, rng, muscle=(3, 10), n_events=(1, 4)):
    """Movements: a slow 5-20 sd swing plus a 2-8 s muscle burst (>15 Hz) at a random time.

    muscle = burst size as a multiple of the background's own rms above 15 Hz.
    """
    y = x.copy(); t = np.arange(len(x)) / FS; hf = sosfiltfilt(HP, x).std()
    for _ in range(rng.integers(n_events[0], n_events[1] + 1)):
        c = rng.uniform(5, SECONDS - 5); width = rng.uniform(.2, 1); dur = rng.uniform(2, 8)
        y += rng.choice([-1, 1]) * rng.uniform(5, 20) * x.std() * np.exp(-.5 * ((t - c) / width) ** 2)
        emg = sosfiltfilt(HP, rng.standard_normal(len(x))); emg /= emg.std()
        y += emg * hf * rng.uniform(*muscle) * (np.abs(t - c) < dur / 2)
    return y


def one(scenario, beta, r, seed, n_surr):
    rng = np.random.default_rng([seed, int(beta * 10), r, sum(map(ord, scenario))])
    x = signal(beta, .3 if scenario.startswith("drift") else 0, rng)
    if scenario in ("movement, no rejection", "movement, rejection", "drift 0.3 + movement, rejection"):
        x = add_movement(x, rng)
    if scenario == "weak muscle, rejection":
        x = add_movement(x, rng, muscle=(.5, 3))
    if scenario == "clean, 8 of 30 windows dropped":
        keep = np.ones(30, bool); keep[rng.choice(30, 8, replace=False)] = False
    elif scenario.endswith("no rejection"):
        keep = np.ones(30, bool)
    else:
        keep = clean_windows(x, FS, absolute=False)
    row = dict(scenario=scenario, true_beta=beta, rep=r, kept=keep.mean(), usable=bool(enough(keep)))
    return row | (calibrated(x, FS, rng, n_surr, keep) if enough(keep) else {})


SCENARIOS = ["clean, no rejection", "clean, rejection", "clean, 8 of 30 windows dropped",
             "movement, no rejection", "movement, rejection", "weak muscle, rejection",
             "drift 0.3, rejection", "drift 0.3 + movement, rejection"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=300); p.add_argument("--seed", type=int, default=3)
    p.add_argument("--surrogates", type=int, default=99); p.add_argument("--out", default="results/artifact_simulation")
    p.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    a = p.parse_args(); Path(a.out).parent.mkdir(exist_ok=True)
    d = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one)(s, b, r, a.seed, a.surrogates)
                                         for s in a.scenarios for b in BETAS for r in range(a.reps)))
    d.to_csv(a.out + ".csv", index=False)
    g = d.groupby("scenario", sort=False)
    u = d[d.usable].groupby("scenario", sort=False)
    t = pd.DataFrame(dict(signals=g.size(), usable=g.usable.mean(), kept_windows=g.kept.mean(),
                          mean_excess=u.excess.mean(),
                          share_unsteady=u.p_unsteady.apply(lambda v: (v <= .05).mean()),
                          exponent_bias_of_null=u.apply(lambda v: (v.null_exponent - v.exponent).mean())))
    t.to_csv(a.out + "_summary.csv"); print(t.round(3).to_string())
    u = d[d.usable & d.scenario.isin(["clean, rejection", "movement, rejection", "weak muscle, rejection"])]
    print(u.assign(fp=u.p_unsteady <= .05).pivot_table(index="scenario", columns="true_beta", values="fp").round(3).to_string())


if __name__ == "__main__":
    main()
