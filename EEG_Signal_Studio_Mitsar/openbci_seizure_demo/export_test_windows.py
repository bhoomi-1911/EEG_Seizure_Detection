"""
export_test_windows.py - export HELD-OUT TEST windows (+ a training background) for xai_hybrid.py

It reproduces the split logic of your training code (cnn_model.py -> load_npz_dataset and load_bonn):
  * CHB-MIT / Siena: patient-wise split on the sorted subject folders, last round(n/6) subjects = test,
    the block before = validation, the rest = train; the majority channel count of the TRAIN subjects is
    used and files with another channel count are skipped; windows = int16 / scale_factor.
  * Bonn: the saved X_test.npy / y_test.npy (recording-level split), X_train.npy for the background.
Nothing is normalised here - xai_hybrid.py applies the checkpoint's own mean/std.

Output folder layout (what xai_hybrid.py --data_dir expects):
    <out>/chb-mit_seizure_000.npz, chb-mit_normal_000.npz, ...   (test windows, keys: eeg,label,channels,...)
    <out>/bg_chb-mit.npz                                         (random TRAIN windows, key: eeg)
    (same for siena_* and bonn_*)

Examples (Windows paths shown; use your own):
  python export_test_windows.py --chbmit_dir "D:\\data\\chbmit_processed" --siena_dir "D:\\data\\siena_processed" ^
         --bonn_dir "D:\\data\\bonn_splits" --out xai_test_windows --n_per_class 100
  python export_test_windows.py --chbmit_dir ... --all           # every test window (large!)
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np

FS = 256


# ------------------------------------------------------------------------------------------
# split logic (copied from load_npz_dataset so the held-out subjects are identical)
# ------------------------------------------------------------------------------------------
def split_subjects(data_dir, subject_prefix, val_frac=1 / 6, test_frac=1 / 6):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Processed dataset directory not found: {data_dir}")
    leaf_dirs = []
    for root, _, files in os.walk(data_dir):
        if any(f.lower().endswith(".npz") for f in files):
            leaf_dirs.append(os.path.relpath(root, data_dir))
    preferred = sorted(s for s in leaf_dirs if os.path.basename(s).upper().startswith(subject_prefix.upper()))
    subjects = preferred if len(preferred) >= 3 else sorted(leaf_dirs)
    if len(subjects) < 3:
        raise ValueError(f"Found only {len(subjects)} subject folders in {data_dir}: {subjects}")
    n = len(subjects)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    test_subj = subjects[-n_test:]
    val_subj = subjects[-(n_test + n_val):-n_test]
    train_subj = [s for s in subjects if s not in test_subj and s not in val_subj]
    return train_subj, val_subj, test_subj


def majority_channels(data_dir, train_subj):
    counts = {}
    for subj in train_subj:
        for f in glob.glob(os.path.join(data_dir, subj, "*.npz")):
            with np.load(f, allow_pickle=True) as d:
                k = len(d["selected_channels"])
            counts[k] = counts.get(k, 0) + 1
    if not counts:
        raise FileNotFoundError("No processed .npz files in the training subjects")
    return max(counts, key=lambda k: (counts[k], k))


def read_file(f, n_channels):
    """-> (seizure float32 (n,C,T), normal float32 (m,C,T), channel names) or None if skipped."""
    with np.load(f, allow_pickle=True) as d:
        if len(d["selected_channels"]) != n_channels:
            return None
        scale = float(d["scale_factor"])
        if scale == 0:
            raise ValueError(f"Invalid scale_factor=0 in {f}")
        s = d["seizure_windows"].astype(np.float32) / scale
        nrm = d["normal_windows"].astype(np.float32) / scale
        chans = [str(c) for c in d["selected_channels"]]
    return s, nrm, chans


def save_window(path, eeg, label, chans, source, split):
    np.savez_compressed(path, eeg=eeg.astype(np.float32), dataset=path.stem.split("_")[0],
                        label=label, channels=np.array(chans), source=source, source_split=split,
                        fs=FS, constructed=False)


# ------------------------------------------------------------------------------------------
# clinical datasets (CHB-MIT / Siena)
# ------------------------------------------------------------------------------------------
def export_clinical(data_dir, prefix, key, out, n_per_class, rng, n_bg):
    train_subj, val_subj, test_subj = split_subjects(data_dir, prefix)
    n_ch = majority_channels(data_dir, train_subj)
    print(f"[{key}] train {train_subj}\n[{key}] val   {val_subj}\n[{key}] test  {test_subj}\n[{key}] channels = {n_ch}")

    # pass 1: how many windows does every TEST file hold?  (nothing but counts is kept)
    index = []                                   # (file, class, position in that file's class array)
    chans = None
    for subj in test_subj:
        for f in sorted(glob.glob(os.path.join(data_dir, subj, "*.npz"))):
            r = read_file(f, n_ch)
            if r is None:
                continue
            s, nrm, chans = r
            index += [(f, 1, i) for i in range(len(s))] + [(f, 0, i) for i in range(len(nrm))]
    if not index:
        raise ValueError(f"[{key}] no usable test windows found")
    cls = np.array([c for _, c, _ in index])
    print(f"[{key}] test pool: {int((cls == 1).sum())} seizure / {int((cls == 0).sum())} normal windows")

    pick = []
    for c in (1, 0):
        ids = np.flatnonzero(cls == c)
        if n_per_class is not None and len(ids) > n_per_class:
            ids = rng.choice(ids, n_per_class, replace=False)
        pick += sorted(int(i) for i in ids)

    # pass 2: read each needed file once and write the chosen windows
    by_file = {}
    for i in pick:
        f, c, pos = index[i]
        by_file.setdefault(f, []).append((c, pos))
    counters = {0: 0, 1: 0}
    for f in sorted(by_file):
        s, nrm, _ = read_file(f, n_ch)
        for c, pos in by_file[f]:
            eeg = (s if c == 1 else nrm)[pos]
            lab = "seizure" if c == 1 else "normal"
            rel = os.path.relpath(f, data_dir).replace("\\", "/")
            save_window(out / f"{key}_{lab}_{counters[c]:03d}.npz", eeg, lab, chans, f"{rel}#{lab}{pos}", "test")
            counters[c] += 1
    print(f"[{key}] wrote {counters[1]} seizure + {counters[0]} normal test windows")

    # background: random TRAIN windows (one random window from each of n_bg randomly chosen train files)
    train_files = [f for subj in train_subj for f in sorted(glob.glob(os.path.join(data_dir, subj, "*.npz")))]
    bg = []
    for f in rng.choice(train_files, min(len(train_files), n_bg * 2), replace=False):
        r = read_file(f, n_ch)
        if r is None:
            continue
        s, nrm, _ = r
        allw = np.concatenate([s, nrm])
        if len(allw):
            bg.append(allw[rng.integers(len(allw))])
        if len(bg) >= n_bg:
            break
    np.savez_compressed(out / f"bg_{key}.npz", eeg=np.stack(bg).astype(np.float32))
    print(f"[{key}] wrote background of {len(bg)} train windows -> bg_{key}.npz")


# ------------------------------------------------------------------------------------------
# Bonn
# ------------------------------------------------------------------------------------------
def export_bonn(split_dir, out, n_per_class, rng, n_bg):
    X = np.load(os.path.join(split_dir, "X_test.npy")).astype(np.float32)
    y = np.load(os.path.join(split_dir, "y_test.npy")).astype(np.float32)
    if X.ndim != 2 or X.shape[1] != 1024:
        raise ValueError(f"Bonn X_test: expected (N,1024), got {X.shape}")
    print(f"[bonn] test pool: {int((y == 1).sum())} seizure / {int((y == 0).sum())} normal windows")
    counters = {0: 0, 1: 0}
    for c in (1, 0):
        ids = np.flatnonzero(y == c)
        if n_per_class is not None and len(ids) > n_per_class:
            ids = rng.choice(ids, n_per_class, replace=False)
        for i in sorted(int(i) for i in ids):
            lab = "seizure" if c == 1 else "normal"
            save_window(out / f"bonn_{lab}_{counters[c]:03d}.npz", X[i][None], lab, ["Bonn EEG"],
                        f"X_test.npy[{i}]", "test")
            counters[c] += 1
    print(f"[bonn] wrote {counters[1]} seizure + {counters[0]} normal test windows")
    Xtr = np.load(os.path.join(split_dir, "X_train.npy")).astype(np.float32)
    ids = rng.choice(len(Xtr), min(n_bg, len(Xtr)), replace=False)
    np.savez_compressed(out / "bg_bonn.npz", eeg=Xtr[ids][:, None, :])
    print(f"[bonn] wrote background of {len(ids)} train windows -> bg_bonn.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chbmit_dir", help="processed CHB-MIT folder (contains chb01/, chb02/, ... with .npz files)")
    ap.add_argument("--siena_dir", help="processed Siena folder (contains PN00/, PN01/, ... with .npz files)")
    ap.add_argument("--bonn_dir", help="folder with X_train.npy, X_test.npy, y_test.npy (bonn_splits)")
    ap.add_argument("--out", default="xai_test_windows")
    ap.add_argument("--n_per_class", type=int, default=100, help="max test windows per class per dataset")
    ap.add_argument("--all", action="store_true", help="export every test window (ignores --n_per_class)")
    ap.add_argument("--n_background", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not (args.chbmit_dir or args.siena_dir or args.bonn_dir):
        ap.error("give at least one of --chbmit_dir / --siena_dir / --bonn_dir")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n = None if args.all else args.n_per_class
    if args.chbmit_dir:
        export_clinical(args.chbmit_dir, "chb", "chb-mit", out, n, rng, args.n_background)
    if args.siena_dir:
        export_clinical(args.siena_dir, "PN", "siena", out, n, rng, args.n_background)
    if args.bonn_dir:
        export_bonn(args.bonn_dir, out, n, rng, args.n_background)
    print(f"\nDone. Next:  python xai_hybrid.py --data_dir {out} --out xai_out_full --shap_samples 1000")


if __name__ == "__main__":
    main()
