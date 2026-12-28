"""Step 4: sleep EEG, all versions. One csv per recording in cache/, then results/sleep/segments.csv."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from data import FS, NAMES, find_pairs, load_recording
from measure import measure

SEG_EPOCHS = 10                  # 5-minute segments
PILOT = {"00", "01", "02"}       # seen before the protocol was fixed


def segments(y, idx):
    """Uninterrupted 5-minute stretches of a single stage."""
    start = 0
    for i in range(1, len(y) + 1):
        if i == len(y) or y[i] != y[start] or idx[i] != idx[i - 1] + 1:
            for a in range(start, i - SEG_EPOCHS + 1, SEG_EPOCHS):
                yield a, a + SEG_EPOCHS
            start = i


def recording(psg, hyp, cache):
    out = Path(cache) / (psg.name[:6] + ".csv")
    if out.exists():
        return None
    try:
        X, y, idx, subject, night, H = load_recording(psg, hyp, "Fpz-Cz", with_hf=True)
        X2, _, idx2, _, _, H2 = load_recording(psg, hyp, "Pz-Oz", with_hf=True)
    except Exception as e:
        return f"{psg.name}: {type(e).__name__}: {e}"
    pos2 = {v: k for k, v in enumerate(idx2)}
    rows = []
    for i, j in segments(y, idx):
        k = [pos2.get(v) for v in idx[i:j]]
        ok2 = None not in k
        for r in measure([X[i:j].ravel(), X2[k].ravel() if ok2 else None],
                         [H[i:j].ravel(), H2[k].ravel() if ok2 else None], FS, [int(subject), int(night), int(i)]):
            rows.append(dict(subject=subject, night=night, state=NAMES[y[i]], start_epoch=int(idx[i])) | r)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(psg.name, len(rows) // 6, "segments", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sleep-edf"); p.add_argument("--cache", default="cache/sleep")
    p.add_argument("--out", default="results/sleep"); p.add_argument("--jobs", type=int, default=7)
    a = p.parse_args(); Path(a.cache).mkdir(parents=True, exist_ok=True); Path(a.out).mkdir(parents=True, exist_ok=True)
    pairs = [(q, h) for q, h in find_pairs(a.data) if q.name[3:5] not in PILOT]
    bad = [e for e in Parallel(n_jobs=a.jobs)(delayed(recording)(q, h, a.cache) for q, h in pairs) if e]
    d = pd.concat([pd.read_csv(f, dtype=dict(subject=str, night=str)) for f in sorted(Path(a.cache).glob("*.csv"))])
    d.to_csv(f"{a.out}/segments.csv.gz", index=False)
    Path(f"{a.out}/unreadable.txt").write_text("\n".join(bad) or "none\n")
    print(len(pairs), "recordings,", d.subject.nunique(), "people; unreadable:", bad or "none")


if __name__ == "__main__":
    main()
