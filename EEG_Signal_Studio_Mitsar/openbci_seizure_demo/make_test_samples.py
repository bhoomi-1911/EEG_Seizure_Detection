"""Produce portable, labelled examples from original processed datasets.

Run only on files you are allowed to share. No class balancing or split changes.
"""
import argparse
from pathlib import Path
import numpy as np


def save_one(path, x, dataset, label, source, channels, source_split):
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != 1024 or not np.isfinite(x).all():
        raise ValueError(f"Invalid window in {source}: {x.shape}")
    np.savez_compressed(path, eeg=x.astype(np.float32), dataset=dataset,
                        label=label, fs=256, units="training_units",
                        preprocessing="dataset_preprocessed_unnormalized" if dataset != "Bonn" else "bonn_recording_normalized",
                        source=str(source), source_split=source_split,
                        channels=np.asarray(channels, dtype=str))


def from_multichannel(root, output, dataset, count, split):
    files = sorted(Path(root).rglob("*.npz"))
    if not files:
        raise FileNotFoundError("No processed NPZ recordings found")
    written = {"normal": 0, "seizure": 0}
    for source in files:
        with np.load(source, allow_pickle=False) as data:
            keys = set(data.files)
            required = {"seizure_windows", "normal_windows", "scale_factor", "selected_channels"}
            if not required <= keys:
                continue
            scale = float(data["scale_factor"])
            if not np.isfinite(scale) or scale == 0:
                raise ValueError(f"Invalid scale_factor in {source}")
            channels = data["selected_channels"].astype(str)
            for label, key in (("normal", "normal_windows"), ("seizure", "seizure_windows")):
                array = data[key]
                for i in range(min(len(array), count - written[label])):
                    x = array[i].astype(np.float32) / scale
                    save_one(output / f"{dataset.lower()}_{label}_{written[label]:03}.npz", x,
                             dataset, label, source, channels, split)
                    written[label] += 1
        if min(written.values()) >= count:
            break
    print(f"{dataset}: {written}; source_split={split} (user supplied; verify it)")


def transition_file(output, dataset, normal, seizure, channels, sources, split):
    """Construct 10 s normal + 8 s seizure; selected archived windows are not continuous."""
    if len(normal) < 3 or len(seizure) < 2:
        print(f"{dataset}: transition skipped (need three normal and two seizure windows)")
        return
    normal_part = np.concatenate(normal[:3], axis=-1)[:, :10*256]
    seizure_part = np.concatenate(seizure[:2], axis=-1)
    x = np.concatenate((normal_part, seizure_part), axis=-1)
    np.savez_compressed(output / f"{dataset.lower()}_constructed_transition.npz",
                        eeg=x.astype(np.float32), dataset=dataset,
                        label="constructed normal→seizure", fs=256,
                        units="training_units", source_split=split,
                        preprocessing="dataset_preprocessed_unnormalized" if dataset != "Bonn" else "bonn_recording_normalized",
                        channels=np.asarray(channels, dtype=str),
                        source=" | ".join(map(str, sources)),
                        constructed=np.bool_(True), boundary_sec=np.float32(10.0))
    print(f"{dataset}: wrote constructed 18-second transition; boundary at 10 s")


def transition_multichannel(root, output, dataset, split):
    # Favor both classes in the same processed recording and an identical montage.
    pools = {"normal": [], "seizure": []}
    selected_names, selected_sources = None, []
    for source in sorted(Path(root).rglob("*.npz")):
        with np.load(source, allow_pickle=False) as data:
            if not {"normal_windows", "seizure_windows", "selected_channels", "scale_factor"} <= set(data.files):
                continue
            names = data["selected_channels"].astype(str).tolist()
            if selected_names is not None and names != selected_names:
                continue
            scale = float(data["scale_factor"])
            if not np.isfinite(scale) or scale == 0:
                raise ValueError(f"Invalid scale_factor in {source}")
            normals = data["normal_windows"]
            seizures = data["seizure_windows"]
            if selected_names is None:
                # Begin with a montage that has both classes if one is available.
                if len(normals) == 0 or len(seizures) == 0:
                    continue
                selected_names = names
            for key, arr, needed in (("normal", normals, 3), ("seizure", seizures, 2)):
                missing = needed - len(pools[key])
                pools[key].extend([np.asarray(w, dtype=np.float32)/scale for w in arr[:max(0,missing)]])
            selected_sources.append(source)
        if len(pools["normal"]) >= 3 and len(pools["seizure"]) >= 2:
            break
    if selected_names is None:
        print(f"{dataset}: no source recording containing both classes; transition skipped")
        return
    transition_file(output, dataset, pools["normal"], pools["seizure"],
                    selected_names, selected_sources, split)


def transition_bonn(root, output, split):
    X = np.load(Path(root) / f"X_{split}.npy", mmap_mode="r")
    y = np.load(Path(root) / f"y_{split}.npy", mmap_mode="r")
    normal = [np.asarray(X[i], dtype=np.float32)[None, :] for i in np.flatnonzero(y==0)[:3]]
    seizure = [np.asarray(X[i], dtype=np.float32)[None, :] for i in np.flatnonzero(y==1)[:2]]
    transition_file(output, "Bonn", normal, seizure, ["Bonn EEG"],
                    [Path(root) / f"X_{split}.npy"], split)


def from_bonn(root, output, count, split):
    root = Path(root)
    X = np.load(root / f"X_{split}.npy", mmap_mode="r")
    y = np.load(root / f"y_{split}.npy", mmap_mode="r")
    if len(X) != len(y):
        raise ValueError("X/y length mismatch")
    for label, value in (("normal", 0), ("seizure", 1)):
        indices = np.flatnonzero(y == value)[:count]
        for j, idx in enumerate(indices):
            save_one(output / f"bonn_{label}_{j:03}.npz", X[idx], "Bonn", label,
                     root / f"X_{split}.npy", ["Bonn EEG"], split)
        print(f"Bonn {label}: {len(indices)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["CHB-MIT", "Siena", "Bonn"], required=True)
    p.add_argument("--input", required=True, help="Processed dataset folder or Bonn splits folder")
    p.add_argument("--output", default="samples")
    p.add_argument("--count-per-class", type=int, default=5)
    p.add_argument("--transition", action="store_true", help="Create one constructed 10s normal + 8s seizure demo")
    p.add_argument("--split", choices=["train", "val", "test", "unknown"], default="unknown",
                   help="Label only; for multichannel data point --input to your verified split directory")
    args = p.parse_args()
    if args.count_per_class < 1:
        p.error("--count-per-class must be positive")
    target = Path(args.output); target.mkdir(parents=True, exist_ok=True)
    if args.dataset == "Bonn":
        if args.split == "unknown":
            p.error("Bonn requires --split train, val or test")
        from_bonn(args.input, target, args.count_per_class, args.split)
        if args.transition:
            transition_bonn(args.input, target, args.split)
    else:
        from_multichannel(args.input, target, args.dataset, args.count_per_class, args.split)
        if args.transition:
            transition_multichannel(args.input, target, args.dataset, args.split)
