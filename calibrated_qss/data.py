"""Load Sleep-EDF Cassette recordings as 30-s Fpz-Cz epochs, trimmed around sleep."""
import argparse, hashlib, re, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import mne

STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}
NAMES = ["W", "N1", "N2", "N3", "REM"]
EPOCH_S, FS, TRIM_EPOCHS = 30, 100, 60          # keep 30 min of wake either side of sleep
MIRROR = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/sleep-cassette/"
MISSING = {39, 68, 69, 78, 79}                  # subjects absent from the Cassette set


def find_pairs(folder):
    """Pair each PSG with its hypnogram. SC4ssN: ss = subject, N = night."""
    hyps = {p.name[:7]: p for p in Path(folder).rglob("SC4*-Hypnogram.edf")}
    return [(p, hyps[p.name[:7]]) for p in sorted(Path(folder).rglob("SC4*-PSG.edf"))
            if p.name[:7] in hyps]


def load_recording(psg, hyp, channel="Fpz-Cz", with_hf=False):
    """Return epochs in microvolts, labels, and epoch index, plus subject and night.

    with_hf adds the same epochs before the 35-Hz low-pass, for the muscle check.
    """
    raw = mne.io.read_raw_edf(psg, preload=False, verbose=False)
    ch = next(c for c in raw.ch_names if channel in c)
    raw.pick([ch]).load_data(verbose=False)
    assert raw.info["sfreq"] == FS, f"unexpected sampling rate {raw.info['sfreq']}"
    x_hf = raw.copy().filter(0.5, None, verbose=False).get_data()[0] * 1e6 if with_hf else None
    raw.filter(0.5, 35.0, verbose=False)
    x = raw.get_data()[0] * 1e6
    n = EPOCH_S * FS
    y = np.full(len(x) // n, -1)
    for onset, dur, desc in zip(*(getattr(mne.read_annotations(hyp), k)
                                  for k in ("onset", "duration", "description"))):
        if desc in STAGES:
            a = int(round(onset / EPOCH_S))
            y[a:a + int(round(dur / EPOCH_S))] = STAGES[desc]
    X = x[:len(y) * n].reshape(len(y), n)
    asleep = np.where(y > 0)[0]
    keep = np.zeros(len(y), bool)
    keep[max(0, asleep[0] - TRIM_EPOCHS):asleep[-1] + TRIM_EPOCHS + 1] = True
    keep &= (y >= 0) & (X.std(axis=1) > 1e-3)
    m = re.match(r"SC4(\d\d)(\d)", Path(psg).name)
    out = X[keep], y[keep], np.where(keep)[0], m.group(1), m.group(2)
    return out + (x_hf[:len(y) * n].reshape(len(y), n)[keep],) if with_hf else out


def download_mirror(n_subjects, folder):
    """Same files from PhysioNet's AWS mirror (faster); each is checked against MNE's SHA-1 list."""
    rec = pd.read_csv(Path(mne.__file__).parent / "datasets/sleep_physionet/age_records.csv")
    subjects = [s for s in range(83) if s not in MISSING][:n_subjects]
    rec = rec[rec.subject.isin(subjects)]

    def get(name, sha):
        out = Path(folder) / name
        for _ in range(5):
            if out.exists() and hashlib.sha1(out.read_bytes()).hexdigest() == sha:
                return True
            try:
                urllib.request.urlretrieve(MIRROR + name, out)
            except OSError as e:
                print(name, "retry:", e, flush=True)
        return out.exists() and hashlib.sha1(out.read_bytes()).hexdigest() == sha
    with ThreadPoolExecutor(4) as pool:
        ok = list(pool.map(get, rec.fname, rec.sha))
    print(sum(ok), "of", len(ok), "files downloaded with matching SHA-1")
    print("failed:", list(rec.fname[~np.array(ok)]))


def download(n_subjects, folder):
    subjects = [s for s in range(83) if s not in MISSING][:n_subjects]
    for s in subjects:
        mne.datasets.sleep_physionet.age.fetch_data(
            subjects=[s], recording=[1, 2], path=folder, on_missing="warn")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download Sleep-EDF Cassette from PhysioNet")
    p.add_argument("--subjects", type=int, default=20)
    p.add_argument("--folder", default="data/sleep-edf")
    p.add_argument("--mirror", action="store_true", help="use PhysioNet's AWS mirror")
    a = p.parse_args()
    Path(a.folder).mkdir(parents=True, exist_ok=True)
    (download_mirror if a.mirror else download)(a.subjects, a.folder)
    print(len(find_pairs(a.folder)), "recordings ready")
