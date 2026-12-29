
# %%
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    precision_score, f1_score, confusion_matrix, roc_curve,
    classification_report, ConfusionMatrixDisplay,
)

# ============================================================
# CONFIG — identical across all 3 runs except the paths themselves
# ============================================================

CHBMIT_DIR = r"C:\Users\hsbho\Downloads\Major Project\Datasets\chbmit_processed"

SIENA_DIR = r"C:\Users\hsbho\Downloads\Major Project\Datasets\sienna_processed"

BONN_SPLIT_DIR = r"C:\Users\hsbho\Downloads\Major Project\Datasets\bonn_splits"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 60
PATIENCE = 8            # early stopping: stop if val AUROC doesn't improve for this many epochs
LR = 1e-3                # CNN-specific — same value used for CNN on every dataset
WEIGHT_DECAY = 1e-4
DROPOUT = 0.4
MODEL_OUTPUT_DIR = "cnn_checkpoints"

print(f"Using device: {DEVICE}")


# %%
# ============================================================
# SHARED MODEL — identical for Bonn, CHB-MIT, Siena (built once, reused 3x)
# ============================================================

class ChannelAgnosticEncoder(nn.Module):
    """Shared weights per channel, pools across CHANNELS only — time axis
    is preserved. Produces the same output shape regardless of channel
    count (1 for Bonn, 22/29 for CHB-MIT/Siena) because the channel-max
    pool has nothing special to do with a single channel — see the
    guide's 'Note on Bonn'. No dataset-specific branch exists here."""
    def __init__(self, feature_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(64, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim), nn.ReLU(),
        )

    def forward(self, x):
        b, c, t = x.shape
        x = x.reshape(b * c, 1, t)
        feat = self.net(x)
        _, fd, rt = feat.shape
        feat = feat.reshape(b, c, fd, rt)
        return feat.max(dim=1).values   # (batch, feature_dim, reduced_time)


class CNNClassifier(nn.Module):
    """CNN model: encoder + global average pool over time + classifier head.
    The encoder's own conv layers are the model's only temporal processing
    (no BiLSTM/Transformer here — that's the other two teammates' models)."""
    def __init__(self, feature_dim=64, dropout=DROPOUT):
        super().__init__()
        self.encoder = ChannelAgnosticEncoder(feature_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        seq = self.encoder(x)                # (batch, feature_dim, time)
        pooled = self.pool(seq).squeeze(-1)   # (batch, feature_dim)
        return self.classifier(pooled).squeeze(-1)


class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def normalize_from_training(X_train, X_val, X_test):
    """Fit a global scalar mean/std on training windows only.

    Used for CHB-MIT and Siena. Bonn is already z-score normalized per
    recording by bonn_preprocessing.py, so it must not pass through this
    function a second time.
    """
    mean, std = X_train.mean(), X_train.std() + 1e-8
    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std


# %%
# ============================================================
# LOADER 1/2 — CHB-MIT and Siena share an identical .npz schema, so one
# function handles both; only the directory and subject-folder prefix
# differ (subject_prefix="chb" vs "PN").
# ============================================================

def load_npz_dataset(data_dir, subject_prefix, val_frac=1 / 6, test_frac=1 / 6):
    """Patient-wise split: subjects sorted for determinism, last block held
    out for test, next block for validation, rest for train — same
    convention as the RF-baseline loader this project has used throughout.
    Same subject IDs are used for every model trained on this dataset."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Processed dataset directory not found: {data_dir}")

    # Discover leaf directories containing processed NPZ files recursively.
    # This supports PN00, pn00, siena_PN00, or an extra nested output folder.
    npz_subject_dirs = []
    for root, _, files in os.walk(data_dir):
        if any(filename.lower().endswith(".npz") for filename in files):
            npz_subject_dirs.append(os.path.relpath(root, data_dir))

    preferred = sorted(
        subject for subject in npz_subject_dirs
        if os.path.basename(subject).upper().startswith(subject_prefix.upper())
    )

    # Use prefix matches when available. Otherwise, Siena falls back to all
    # discovered NPZ-containing patient directories instead of returning zero.
    subjects = preferred if len(preferred) >= 3 else sorted(npz_subject_dirs)

    if len(subjects) < 3:
        raise ValueError(
            f"Found only {len(subjects)} processed subject directories in "
            f"{data_dir}: {subjects}. Expected at least 3 directories that "
            "directly contain .npz files. Check SIENA_DIR/CHBMIT_DIR."
        )

    n = len(subjects)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    test_subj = subjects[-n_test:]
    val_subj = subjects[-(n_test + n_val):-n_test]
    train_subj = [s for s in subjects if s not in test_subj and s not in val_subj]

    print(f"Detected {n} {subject_prefix} subjects: {subjects}")
    print(
        f"Patient-wise split: {len(train_subj)} train / "
        f"{len(val_subj)} validation / {len(test_subj)} test"
    )
    print(f"Train subjects: {train_subj}")
    print(f"Validation subjects: {val_subj}")
    print(f"Test subjects: {test_subj}")

    if not train_subj or not val_subj or not test_subj:
        raise ValueError(
            f"Not enough {subject_prefix} subjects for non-empty train/val/test splits"
        )

    # Detect the majority channel count from TRAINING subjects only. Files
    # with a different count are dropped rather than mixed in. Looking only
    # at training metadata avoids using held-out data to configure the run.
    counts = {}
    for subj in train_subj:
        for f in glob.glob(os.path.join(data_dir, subj, "*.npz")):
            with np.load(f, allow_pickle=True) as d:
                n_ch = len(d["selected_channels"])
            counts[n_ch] = counts.get(n_ch, 0) + 1
    if not counts:
        raise FileNotFoundError(f"No processed .npz files found in {data_dir}")
    n_channels = max(counts, key=lambda n_ch: (counts[n_ch], n_ch))

    def load(subj_list):
        X, y = [], []
        for subject in subj_list:
            for f in sorted(glob.glob(os.path.join(data_dir, subject, "*.npz"))):
                with np.load(f, allow_pickle=True) as d:
                    if len(d["selected_channels"]) != n_channels:
                        continue
                    scale = float(d["scale_factor"])
                    if scale == 0:
                        raise ValueError(f"Invalid scale_factor=0 in {f}")
                    s = d["seizure_windows"].astype(np.float32) / scale
                    nrm = d["normal_windows"].astype(np.float32) / scale
                if s.shape[0]:
                    X.append(s); y.append(np.ones(s.shape[0], dtype=np.float32))
                if nrm.shape[0]:
                    X.append(nrm); y.append(np.zeros(nrm.shape[0], dtype=np.float32))
        if not X:
            raise ValueError(
                f"No usable {n_channels}-channel files for subjects {subj_list}"
            )
        return np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.float32)

    (X_train, y_train) = load(train_subj)
    (X_val, y_val) = load(val_subj)
    (X_test, y_test) = load(test_subj)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), n_channels


def load_chbmit():
    return load_npz_dataset(CHBMIT_DIR, subject_prefix="chb")


def load_siena():
    return load_npz_dataset(SIENA_DIR, subject_prefix="PN")


# %%
# ============================================================
# LOADER 3 — Bonn reuses the pre-made recording-level split from
# bonn_split.py directly (X_train.npy / X_val.npy / X_test.npy). It is
# NOT re-derived here, per Step 4.5: everyone must reuse the exact same
# saved split files so no model sees a different held-out test set.
# Bonn is single-channel, so a channel axis of size 1 is added to match
# the encoder's (batch, channels, time) input shape.
# ============================================================

def load_bonn():
    X_train = np.load(os.path.join(BONN_SPLIT_DIR, "X_train.npy")).astype(np.float32)
    y_train = np.load(os.path.join(BONN_SPLIT_DIR, "y_train.npy")).astype(np.float32)
    X_val = np.load(os.path.join(BONN_SPLIT_DIR, "X_val.npy")).astype(np.float32)
    y_val = np.load(os.path.join(BONN_SPLIT_DIR, "y_val.npy")).astype(np.float32)
    X_test = np.load(os.path.join(BONN_SPLIT_DIR, "X_test.npy")).astype(np.float32)
    y_test = np.load(os.path.join(BONN_SPLIT_DIR, "y_test.npy")).astype(np.float32)

    for split_name, X, y in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        if X.ndim != 2 or X.shape[1] != 1024:
            raise ValueError(f"Bonn {split_name}: expected (N, 1024), got {X.shape}")
        if y.ndim != 1 or len(X) != len(y):
            raise ValueError(f"Bonn {split_name}: incompatible X/y shapes")
        if not np.isfinite(X).all():
            raise ValueError(f"Bonn {split_name}: NaN or Inf detected")

    # (N, 1024) -> (N, 1, 1024): 1 channel, so the shared encoder's
    # channel-max-pool step is a no-op, exactly as documented.
    X_train = X_train[:, None, :]
    X_val = X_val[:, None, :]
    X_test = X_test[:, None, :]

    n_channels = 1
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), n_channels


# %%
# ============================================================
# SHARED THRESHOLD-TUNING + METRICS — identical code for every dataset
# ============================================================

def youden_threshold(y_true, probs):
    """Youden's J threshold selected on validation data only.

    Maximizes sensitivity + specificity - 1. Precision is reported after
    selection but is not directly optimized by Youden's J.
    """
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    return float(thresholds[finite][np.argmax(tpr[finite] - fpr[finite])])


def metrics_at(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else float("nan"),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else float("nan"),
        "f1": f1_score(y_true, preds, zero_division=0),
        "confusion": (tn, fp, fn, tp),
    }


def get_probs(model, loader):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            p = torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy()
            probs.extend(p)
            labels.extend(yb.numpy())
    return np.array(probs), np.array(labels)


# %%
# ============================================================
# SHARED TRAIN + EVAL ROUTINE — called once per dataset, code is
# byte-for-byte identical each time; only the data passed in differs.
# ============================================================

def run_dataset(name, loader_fn):
    print("\n" + "#" * 60)
    print(f"# DATASET: {name}")
    print("#" * 60)

    # Reseed before every run so weight initialization starts from the
    # same state each time — differences across datasets reflect the
    # data, not initialization luck (Step 4.5, random seed).
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), n_channels = loader_fn()

    # Bonn preprocessing already standardizes every original recording
    # before windowing. Applying another global normalization here would be
    # redundant and would no longer match the stored-data definition.
    # CHB-MIT and Siena store scaled microvolt values, so their normalization
    # is fitted on X_train and reused unchanged for validation and test.
    if name.lower() == "bonn":
        print("Normalization: using Bonn preprocessing z-score values (no second normalization)")
    else:
        X_train, X_val, X_test = normalize_from_training(
            X_train, X_val, X_test
        )
        print("Normalization: global mean/std fitted on training split only")

    print(f"Channels: {n_channels}")
    print(f"Train: {X_train.shape[0]:,} windows ({int(y_train.sum())} seizure)")
    print(f"Val:   {X_val.shape[0]:,} windows ({int(y_val.sum())} seizure)")
    print(f"Test:  {X_test.shape[0]:,} windows ({int(y_test.sum())} seizure)")

    train_loader = DataLoader(EEGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(EEGDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(EEGDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = CNNClassifier().to(DEVICE)

    # pos_weight is the one thing that legitimately differs per dataset —
    # it's computed from each dataset's OWN training split, same formula
    # every time (Step 4.5: "class imbalance handling philosophy" is what
    # must match, not the resulting number).
    n_pos, n_neg = y_train.sum(), (y_train == 0).sum()
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_auroc = -np.inf
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(MAX_EPOCHS):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        val_probs, val_labels = get_probs(model, val_loader)
        val_auroc = roc_auc_score(val_labels, val_probs)

        print(f"[{name}] Epoch {epoch+1:>3} | train loss: {train_loss:.4f} | val AUROC: {val_auroc:.4f}")

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"[{name}] Early stopping at epoch {epoch+1} (no improvement for {PATIENCE} epochs)")
                break

    if best_state is None:
        raise RuntimeError(f"{name}: no valid checkpoint was produced")
    model.load_state_dict(best_state)
    print(f"[{name}] Best validation AUROC: {best_val_auroc:.4f}")

    train_probs, train_labels = get_probs(model, train_loader)
    val_probs, val_labels = get_probs(model, val_loader)
    test_probs, test_labels = get_probs(model, test_loader)

    threshold = youden_threshold(val_labels, val_probs)
    train_result = metrics_at(train_labels, train_probs, threshold)
    test_result = metrics_at(test_labels, test_probs, threshold)

    auroc = roc_auc_score(test_labels, test_probs)
    auprc = average_precision_score(test_labels, test_probs)

    print("=" * 55)
    print(f"RESULTS — CNN — {name}")
    print("=" * 55)
    print(f"AUROC:        {auroc:.3f}")
    print(f"AUPRC:        {auprc:.3f}")
    print(f"Threshold:    {threshold:.3f}  (Youden's J, validation only)")
    print()
    print(f"{'Metric':<15}{'Train':<12}{'Test':<12}")
    print(f"{'Accuracy':<15}{train_result['accuracy']:<12.3f}{test_result['accuracy']:.3f}")
    print(f"{'Precision':<15}{train_result['precision']:<12.3f}{test_result['precision']:.3f}")
    print(f"{'Sensitivity':<15}{train_result['sensitivity']:<12.3f}{test_result['sensitivity']:.3f}")
    print(f"{'Specificity':<15}{train_result['specificity']:<12.3f}{test_result['specificity']:.3f}")
    print(f"{'F1':<15}{train_result['f1']:<12.3f}{test_result['f1']:.3f}")
    print()
    if train_result["accuracy"] - test_result["accuracy"] > 0.15:
        print("Large train/test gap = still overfitting despite regularization.")

    print(f"\nClassification report — {name} (test set, tuned threshold):")
    test_preds = (test_probs >= threshold).astype(int)
    print(classification_report(
        test_labels, test_preds,
        target_names=["Normal", "Seizure"],
        zero_division=0,
    ))

    # Display and save the TEST confusion matrix for this dataset.
    test_cm = confusion_matrix(test_labels, test_preds, labels=[0, 1])
    print(f"Test confusion matrix - {name}:\n{test_cm}")
    display = ConfusionMatrixDisplay(
        confusion_matrix=test_cm,
        display_labels=["Normal", "Seizure"],
    )
    display.plot(cmap="Blues", values_format="d", colorbar=True)
    plt.title(f"Confusion Matrix (Test) - CNN - {name}")
    plt.tight_layout()
    confusion_path = os.path.join(
        MODEL_OUTPUT_DIR,
        f"cnn_{name.lower().replace('-', '_')}_confusion_matrix.png",
    )
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    plt.savefig(confusion_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"Saved confusion matrix: {confusion_path}")

    # Save every independently trained model before starting the next dataset.
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(
        MODEL_OUTPUT_DIR,
        f"cnn_{name.lower().replace('-', '_')}_best.pt",
    )
    torch.save(
        {
            "dataset": name,
            "model_state_dict": best_state,
            "threshold": float(threshold),
            "threshold_method": "Youden's J on validation set",
            "best_validation_auroc": float(best_val_auroc),
            "test_auroc": float(auroc),
            "test_auprc": float(auprc),
            "test_metrics": test_result,
            "n_channels": int(n_channels),
        },
        checkpoint_path,
    )
    print(f"Saved model: {checkpoint_path}")

    return {
        "dataset": name,
        "model": "CNN",
        "auroc": auroc,
        "auprc": auprc,
        "precision": test_result["precision"],
        "sensitivity": test_result["sensitivity"],
        "specificity": test_result["specificity"],
        "f1": test_result["f1"],
        "accuracy_train": train_result["accuracy"],
        "accuracy_test": test_result["accuracy"],
    }


# %%
# ============================================================
# MAIN — run all 3 datasets through the identical pipeline (Step 7)
# ============================================================

if __name__ == "__main__":
    results = []
    experiments = [
        ("Bonn", load_bonn),
        ("CHB-MIT", load_chbmit),
        ("Siena", load_siena),
    ]

    # Each call constructs a brand-new CNNClassifier and optimizer. Runs are
    # sequential: Bonn completes and is saved, then CHB-MIT, then Siena.
    for dataset_name, loader_fn in experiments:
        results.append(run_dataset(dataset_name, loader_fn))

    print("\n\n" + "=" * 70)
    print("FINAL COMPARISON TABLE — CNN across all 3 datasets")
    print("=" * 70)
    header = f"{'Dataset':<10}{'Model':<6}{'AUROC':<8}{'AUPRC':<8}{'Prec':<8}{'Sens':<8}{'Spec':<8}{'F1':<8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['dataset']:<10}{r['model']:<6}{r['auroc']:<8.3f}{r['auprc']:<8.3f}"
              f"{r['precision']:<8.3f}{r['sensitivity']:<8.3f}{r['specificity']:<8.3f}{r['f1']:<8.3f}")