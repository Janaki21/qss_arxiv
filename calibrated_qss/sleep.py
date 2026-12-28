"""Step 2: real sleep EEG. Is any stage steadier than its spectrum alone predicts?"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare
from data import EPOCH_S, FS, NAMES, find_pairs, load_recording
from qss import calibrated

SEG_EPOCHS = 10                  # 5-minute segments, so every estimate has 30 windows
MIN_SUBJECTS = 10


def segments(y, idx):
    """Uninterrupted 5-minute stretches of a single stage."""
    start = 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[start] or idx[i] != idx[i - 1] + 1:
            for a in range(start, i - SEG_EPOCHS + 1, SEG_EPOCHS):
                yield a, a + SEG_EPOCHS
            start = i


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", default="results")
    p.add_argument("--surrogates", type=int, default=100); p.add_argument("--jobs", type=int, default=-1)
    a = p.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True); rows = []
    for psg, hyp in find_pairs(a.data):
        X, y, idx, subject, night = load_recording(psg, hyp)
        segs = list(segments(y, idx))
        res = Parallel(n_jobs=a.jobs)(delayed(calibrated)(
            X[i:j].ravel(), FS, np.random.default_rng([int(subject), int(night), int(i)]), a.surrogates) for i, j in segs)
        rows += [dict(subject=subject, night=night, stage=NAMES[y[i]], start_epoch=int(idx[i])) | r
                 for (i, _), r in zip(segs, res)]
        print(psg.name, len(segs), "segments", flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{a.out}/sleep_segments.csv", index=False)
    cols = ["exponent", "raw_qss", "null_qss", "excess", "lag1_excess"]
    per = d.groupby(["subject", "stage"])[cols].mean().reset_index()
    per.to_csv(f"{a.out}/sleep_per_subject.csv", index=False)
    n = d.subject.nunique()
    t = per.groupby("stage")[cols].mean().round(3)
    t["segments"] = d.groupby("stage").size()
    t["share_unsteady"] = d.groupby("stage").p_unsteady.apply(lambda v: (v < .05).mean()).round(2)
    t.to_csv(f"{a.out}/sleep_summary.csv"); print(t.to_string())
    print("correlation of raw QSS with exponent, across segments:", round(d.raw_qss.corr(d.exponent), 2))
    if n < MIN_SUBJECTS:
        print(f"PILOT ONLY: {n} subjects, so no significance tests are reported."); return
    for c in ("raw_qss", "excess"):
        w = per[per.stage.isin(["W", "N2", "N3", "REM"])].pivot(index="subject", columns="stage", values=c).dropna()
        print(c, "Friedman test, complete subjects =", len(w), friedmanchisquare(*w.T.to_numpy()))


if __name__ == "__main__":
    main()
