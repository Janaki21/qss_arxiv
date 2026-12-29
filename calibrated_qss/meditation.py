"""Step 5: OpenNeuro ds003969. One person at a time: download, analyse, save, delete that person's raw files."""
import argparse, http.client, io, json, re, shutil, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from measure import measure

URL = "https://s3.amazonaws.com/openneuro.org/"
TASKS = ["med1breath", "med2", "think1", "think2"]
FS, SEG_S = 256, 300
PIECE = 2_000_000
CHANNELS = ("Cz", "Pz")


def fetch(url, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def fetch_file(key, size, folder, pool):
    """Download in 2 MB pieces with a timeout and retries; finished pieces survive an interruption."""
    out = folder / Path(key).name
    if out.exists() and out.stat().st_size == size:
        return out
    parts = folder / (out.name + ".parts"); parts.mkdir(exist_ok=True)

    def piece(k):
        a, b = k * PIECE, min(size, (k + 1) * PIECE) - 1; part = parts / f"{k:05d}"
        if part.exists() and part.stat().st_size == b - a + 1:
            return part
        for t in range(40):
            try:
                req = urllib.request.Request(URL + key, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                if len(data) == b - a + 1:
                    tmp = part.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(part)
                    return part
            except (OSError, http.client.HTTPException):
                time.sleep(min(30, 2 + 2 * t))
        raise OSError(f"could not download {key} in full")
    done = list(pool.map(piece, range(-(-size // PIECE))))
    with open(out, "wb") as f:
        for part in done:
            f.write(part.read_bytes()); part.unlink()
    parts.rmdir()
    assert out.stat().st_size == size
    return out


def load(bdf, tsv, meta):
    """Average-referenced Cz and Pz in microvolts at 256 Hz, plus a log of what was done."""
    names = pd.read_csv(tsv, sep="\t")
    eeg = list(names.name[names.type == "EEG"])
    raw = mne.io.read_raw_bdf(bdf, preload=False, verbose=False)
    missing = [c for c in eeg if c not in raw.ch_names]
    assert not missing, f"channels in tsv but not in file: {missing[:5]}"
    raw.pick(eeg).load_data(verbose=False)
    fs0 = raw.info["sfreq"]; dur = raw.n_times / fs0
    raw.resample(FS, verbose=False).filter(0.5, None, verbose=False)
    X = raw.get_data() * 1e6
    with np.errstate(divide="ignore"):
        s = np.log10(X.std(axis=1))
    med = np.median(s); bad = ~(np.abs(s - med) <= 5 * 1.4826 * np.median(np.abs(s - med)))
    ref = X[~bad].mean(axis=0)
    sig = [None if bad[eeg.index(c)] else (X[eeg.index(c)] - ref).astype(np.float32) for c in CHANNELS]
    return sig, dict(file_fs=fs0, json_fs=meta["SamplingFrequency"], duration_s=round(dur, 1), json_duration=meta["RecordingDuration"],
                     n_scalp=len(eeg), left_out=" ".join(np.array(eeg)[bad]))


def person(sub, group, files, tmp, cache):
    raw_dir = Path(tmp) / sub; raw_dir.mkdir(parents=True, exist_ok=True)
    rows, logs, jobs = [], [], []
    try:
        with ThreadPoolExecutor(32) as pool, ThreadPoolExecutor(4) as outer:
            got = {t: outer.submit(fetch_file, *files[t], raw_dir, pool) for t in TASKS if t in files}
        for ti, t in enumerate(TASKS):
            log = dict(subject=sub, group=group, task=t)
            try:
                bdf = got[t].result(); base = URL + files[t][0][:-len("eeg.bdf")]
                meta = json.loads(fetch(base + "eeg.json"))
                sig, info = load(bdf, io.BytesIO(fetch(base + "channels.tsv")), meta); log |= info
                np.savez(Path(cache) / f"{sub}_{t}.npz", **{c: s for c, s in zip(CHANNELS, sig) if s is not None})
                n = FS * SEG_S
                for k in range(int(log["duration_s"] * FS) // n):
                    seg = [None if s is None else s[k * n:(k + 1) * n].astype(float) for s in sig]
                    jobs.append((t, k, seg, [int(sub[4:]), ti, k]))
                log["status"] = "ok"
            except Exception as e:
                log["status"] = f"{type(e).__name__}: {e}"
            logs.append(log)
        for (t, k, _, _), res in zip(jobs, Parallel(n_jobs=4)(delayed(measure)(s, s, FS, seed) for _, _, s, seed in jobs)):
            rows += [dict(subject=sub, group=group, state=t, segment=k) | r for r in res]
        pd.DataFrame(rows).to_csv(Path(cache) / f"{sub}.csv", index=False)
        pd.DataFrame(logs).to_csv(Path(cache) / f"{sub}_log.csv", index=False)
    finally:                                            # also on failure, so disk never fills
        shutil.rmtree(raw_dir, ignore_errors=True)      # only this person's raw files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", default="data/ds003969"); p.add_argument("--cache", default="cache/meditation")
    p.add_argument("--out", default="results/meditation"); p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(); Path(a.cache).mkdir(parents=True, exist_ok=True); Path(a.out).mkdir(parents=True, exist_ok=True)
    who = pd.read_csv(io.BytesIO(fetch(URL + "ds003969/participants.tsv")), sep="\t")
    failed = []
    for sub, group in list(zip(who.participant_id, who.group))[:a.limit]:
        if (Path(a.cache) / f"{sub}.csv").exists():
            continue
        try:
            xml = fetch(f"{URL}?list-type=2&prefix=ds003969/{sub}/eeg/").decode()
            found = re.findall(r"<Key>([^<]*_eeg\.bdf)</Key>.*?<Size>(\d+)</Size>", xml)
            files = {t: (k, int(s)) for k, s in found for t in TASKS if f"task-{t}_" in k}
            person(sub, group, files, a.tmp, a.cache); print(sub, group, "done", flush=True)
        except Exception as e:
            failed.append(f"{sub}: {type(e).__name__}: {e}"); print("FAILED", failed[-1], flush=True)
    logs = sorted(Path(a.cache).glob("*_log.csv")); segs = [f for f in sorted(Path(a.cache).glob("sub-*.csv")) if "_log" not in f.name]
    pd.concat(map(pd.read_csv, logs)).to_csv(f"{a.out}/recordings.csv", index=False)
    pd.concat(map(pd.read_csv, segs)).to_csv(f"{a.out}/segments.csv.gz", index=False)
    print(len(segs), "people saved; failed:", failed or "none")


if __name__ == "__main__":
    main()
