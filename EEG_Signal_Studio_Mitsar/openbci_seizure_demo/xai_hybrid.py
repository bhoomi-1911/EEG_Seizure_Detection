"""
xai_hybrid.py - Explainability (Grad-CAM + SHAP) for the CNN-BiLSTM-Transformer seizure model.

Put this file inside  openbci_seizure_demo/  (next to model_definition.py and inference.py)
or pass --demo_dir. It uses your three trained checkpoints and the demo .npz windows.

What it computes for every EEG window (all explanations are for the SEIZURE logit):
  1. Grad-CAM            WHEN (and in which channels) did the CNN features that drove the
                         seizure score occur?  Target layer = last Conv1d block of the encoder.
  2. GradientSHAP        signed contribution of every (channel, time-sample) to the logit
     (expected gradients) = the estimator behind shap.GradientExplainer; a completeness check
                         (sum of attributions ~ f(x) - E[f(background)]) is reported.
  3. Band Shapley (exact) signed contribution of the 5 clinical EEG bands (delta..gamma) to the
                         logit. Only 5 "players" -> all 2^5 coalitions are evaluated, so these are
                         EXACT Shapley values, not an approximation.
  4. Deletion test       faithfulness check: removing the Grad-CAM-top regions should reduce the
                         seizure probability MORE than removing the same amount at random.

Usage:
  python xai_hybrid.py                       # all 3 datasets, demo windows, figures in ./xai_out
  python xai_hybrid.py --datasets CHB-MIT --out xai_out
  python xai_hybrid.py --datasets Siena --data_dir path/to/your_npz_windows
    (npz files need an 'eeg' array shaped (channels, 1024); 'label' and 'channels' are optional)
"""
import os
# Windows/Anaconda: torch + numpy/matplotlib can each load their own OpenMP runtime (libiomp5md.dll),
# which aborts with "OMP: Error #15". This script only does inference, so allowing it is fine.
# Must be set BEFORE torch/numpy are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import glob
import itertools
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", message="enable_nested_tensor")

FS = 256                      # model sampling rate (Hz)
WIN = 1024                    # samples per window (4 s)
CAM_STEP = 16                 # encoder downsamples 1024 -> 64 steps (two MaxPool(4)) => 16 samples/step
BANDS = {"delta\n0.5-4 Hz": (0.5, 4), "theta\n4-8 Hz": (4, 8), "alpha\n8-13 Hz": (8, 13),
         "beta\n13-30 Hz": (13, 30), "gamma\n30-40 Hz": (30, 40)}   # training filter was 0.5-40 Hz


# --------------------------------------------------------------------------------------
# loading / normalisation (identical to inference.py)
# --------------------------------------------------------------------------------------
def load(demo_dir, dataset):
    sys.path.insert(0, str(demo_dir))
    from inference import load_model
    model, ckpt = load_model(dataset, folder=str(Path(demo_dir) / "checkpoints"))
    for p in model.parameters():
        p.requires_grad_(True)
    return model.eval(), ckpt


def normalise(window, ckpt):
    """CHB-MIT / Siena: global train mean/std stored in the checkpoint. Bonn windows are
    already normalised (recording-level z-score) so they are used as they are."""
    x = np.asarray(window, dtype=np.float32)
    mean, std = ckpt.get("normalization_mean"), ckpt.get("normalization_std")
    if mean is None or std is None:
        return x
    return (x - float(mean)) / (float(std) + 1e-8)


@torch.no_grad()
def prob_of(model, x):
    """x: (N,C,T) tensor -> seizure probabilities (N,)"""
    return torch.sigmoid(model(x))


# --------------------------------------------------------------------------------------
# 1) Grad-CAM on the last conv block of the shared CNN encoder
# --------------------------------------------------------------------------------------
class GradCAM:
    """
    encoder.net[8] is the final ReLU of the CNN: activations A have shape (C, K=64, 64 steps)
    because the encoder is applied to every channel independently (channel-agnostic encoder).
    For each channel c:   alpha_ck = mean_t dLogit/dA_ckt ;   CAM_c(t) = ReLU( sum_k alpha_ck * A_ckt )
    NOTE: the encoder max-pools across channels, so gradient only reaches the channel that "won"
    each (feature, time) slot -> channels that never win have an all-zero CAM. That is a real
    property of the architecture, and the per-channel map should be read with that in mind.
    """

    def __init__(self, model):
        self.model = model
        self.act = None
        self.grad = None
        self._handle = model.encoder.net[8].register_forward_hook(self._hook)

    def close(self):
        """Remove the hook (call this when done, e.g. inside Streamlit)."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook(self, module, inp, out):
        self.act = out
        if out.requires_grad:                      # skip no-grad forward passes (probability checks)
            out.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x):
        """x: (1,C,T) tensor -> dict(cam_ct (C,T) in [0,1], cam_t (T,) in [0,1], logit)"""
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x)
        logit.sum().backward()
        A, G = self.act.detach(), self.grad.detach()            # (C,K,S)
        alpha = G.mean(dim=2, keepdim=True)                     # (C,K,1)
        cam = torch.relu((alpha * A).sum(dim=1))                # (C,S)
        cam_ct = F.interpolate(cam.unsqueeze(0), size=x.shape[-1], mode="linear",
                               align_corners=False)[0]          # (C,T)
        cam_t = cam_ct.sum(dim=0)
        peak = float(cam_ct.max())
        if peak > 0:
            cam_ct = cam_ct / peak
        tmax = float(cam_t.max())
        cam_t = cam_t / tmax if tmax > 0 else cam_t
        return {"cam_ct": cam_ct.numpy(), "cam_t": cam_t.numpy(), "logit": float(logit.item())}


# --------------------------------------------------------------------------------------
# 2) GradientSHAP (expected gradients)
# --------------------------------------------------------------------------------------
def gradient_shap(model, x, background, n_samples=300, noise_std=0.0, seed=0, chunk=16):
    """
    phi_i = E_{x' ~ background, a ~ U(0,1)} [ (x_i - x'_i) * dF/dx_i ( x' + a (x - x') ) ]
    x: (1,C,T)   background: (B,C,T).  Explains the LOGIT.  Returns phi (C,T) and the
    completeness gap  f(x) - E[f(x')] - sum(phi)  (should be small relative to f(x) - E[f(x')]).
    Same estimator as shap.GradientExplainer. Samples are processed in small chunks to keep
    memory low (the CNN runs on every channel separately).
    """
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(background), (n_samples,), generator=g)
    alphas = torch.rand(n_samples, 1, 1, generator=g)
    phi = torch.zeros_like(x[0])
    for s0 in range(0, n_samples, chunk):
        base = background[idx[s0:s0 + chunk]]
        pts = base + alphas[s0:s0 + chunk] * (x - base)
        if noise_std > 0:
            pts = pts + noise_std * torch.randn(pts.shape, generator=g)
        pts = pts.clone().requires_grad_(True)
        (grads,) = torch.autograd.grad(model(pts).sum(), pts)
        phi += ((x - base) * grads).sum(dim=0)
    phi /= n_samples
    with torch.no_grad():
        fx = float(model(x).item())
        fb = float(model(background).mean().item())
    gap = fx - fb - float(phi.sum())
    return phi.numpy(), {"f_x": fx, "f_background": fb, "completeness_gap": gap}


# --------------------------------------------------------------------------------------
# 3) exact Shapley values over the 5 EEG frequency bands
# --------------------------------------------------------------------------------------
def band_components(x):
    """x: (C,T) numpy -> (5,C,T) band-limited components via FFT masking."""
    T = x.shape[-1]
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(T, 1.0 / FS)
    comps = [np.fft.irfft(X * ((f >= lo) & (f < hi)), n=T, axis=-1) for lo, hi in BANDS.values()]
    return np.stack(comps).astype(np.float32)


@torch.no_grad()
def band_shapley(model, x_np):
    """
    Players  = the 5 bands.  Coalition S = signal rebuilt from only the bands in S.
    Baseline (empty coalition) = all-zero signal = the dataset-mean EEG after normalisation.
    value v(S) = seizure LOGIT.   phi_i = sum_S |S|!(K-|S|-1)!/K! * (v(S+i) - v(S))   (exact).
    """
    comps = band_components(x_np)
    K = comps.shape[0]
    subsets = list(itertools.product([0, 1], repeat=K))
    batch = torch.from_numpy(np.stack([sum(comps[i] for i in range(K) if s[i]) if any(s)
                                       else np.zeros_like(comps[0]) for s in subsets]))
    vals = np.concatenate([model(batch[i:i + 8]).numpy() for i in range(0, len(batch), 8)])
    v = {s: float(val) for s, val in zip(subsets, vals)}
    phi = np.zeros(K)
    for i in range(K):
        for s in subsets:
            if s[i]:
                continue
            k = sum(s)
            w = math.factorial(k) * math.factorial(K - k - 1) / math.factorial(K)
            s_i = tuple(1 if j == i else s[j] for j in range(K))
            phi[i] += w * (v[s_i] - v[s])
    return phi, {"v_empty": v[(0,) * K], "v_full": v[(1,) * K]}


# --------------------------------------------------------------------------------------
# 4) deletion test: is Grad-CAM faithful?
# --------------------------------------------------------------------------------------
@torch.no_grad()
def deletion_test(model, windows, cam_ts, frac=0.25, n_random=20, seed=0):
    """Zero (= mean EEG) the top `frac` of 16-sample blocks ranked by Grad-CAM, vs the same number of
    RANDOM blocks, and measure the drop in the seizure LOGIT (probabilities saturate near 1, so the
    logit is the more sensitive readout). Faithful maps => drop_gradcam > drop_random."""
    rng = np.random.default_rng(seed)
    n_blocks = WIN // CAM_STEP
    k = max(1, int(round(frac * n_blocks)))
    rows = []
    for x, cam_t in zip(windows, cam_ts):
        z0 = float(model(x[None]).item())
        blocks = cam_t.reshape(n_blocks, CAM_STEP).mean(axis=1)
        top = np.argsort(-blocks)[:k]

        def masked(ids):
            m = x.clone()
            for b in ids:
                m[:, b * CAM_STEP:(b + 1) * CAM_STEP] = 0.0
            return float(model(m[None]).item())

        z_cam = masked(top)
        z_rand = np.mean([masked(rng.choice(n_blocks, k, replace=False)) for _ in range(n_random)])
        rows.append((z0, z0 - z_cam, z0 - z_rand))
    r = np.array(rows)
    return {"logit_original": r[:, 0].mean(), "logit_drop_gradcam": r[:, 1].mean(), "logit_drop_random": r[:, 2].mean(),
            "windows_where_gradcam_beats_random": int((r[:, 1] > r[:, 2]).sum())}


# --------------------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------------------
def build_figure(title, x, channels, cam, phi, band_phi, prob, thr):
    """Returns a matplotlib Figure (used by the CLI and by the Streamlit app)."""
    t = np.arange(WIN) / FS
    ch = int(np.argmax(cam["cam_ct"].sum(axis=1))) if cam["cam_ct"].max() > 0 else int(np.argmax(np.abs(x).sum(1)))
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    fig.suptitle(f"{title}\nP(seizure) = {prob:.3f}  |  threshold = {thr:.3f}  |  "
                 f"{'ALERT' if prob >= thr else 'no alert'}", fontsize=12)

    a = ax[0, 0]                                                  # waveform + Grad-CAM shading
    a.imshow(cam["cam_t"][None], aspect="auto", cmap="Reds", alpha=0.55, extent=[0, WIN / FS, x[ch].min(), x[ch].max()])
    a.plot(t, x[ch], color="k", lw=0.8)
    a.set_title(f"Normalised EEG, channel '{channels[ch]}'  +  Grad-CAM (red = important time)")
    a.set_xlabel("time (s)"); a.set_ylabel("z-score")

    a = ax[0, 1]                                                  # channel x time Grad-CAM
    im = a.imshow(cam["cam_ct"], aspect="auto", cmap="inferno", extent=[0, WIN / FS, len(channels), 0])
    a.set_yticks(np.arange(len(channels)) + 0.5)
    a.set_yticklabels(channels, fontsize=6 if len(channels) > 10 else 9)
    a.set_title("Grad-CAM per channel (last CNN block)"); a.set_xlabel("time (s)")
    fig.colorbar(im, ax=a, fraction=0.04)

    a = ax[1, 0]                                                  # GradientSHAP over time
    prof = phi.sum(axis=0)
    k = 8
    prof_s = np.convolve(prof, np.ones(k) / k, mode="same")
    a.fill_between(t, 0, prof_s, where=prof_s >= 0, color="crimson", alpha=0.8, label="pushes toward seizure")
    a.fill_between(t, 0, prof_s, where=prof_s < 0, color="royalblue", alpha=0.8, label="pushes toward non-seizure")
    a.axhline(0, color="k", lw=0.5)
    a.set_title("GradientSHAP over time (summed over channels, logit units)")
    a.set_xlabel("time (s)"); a.legend(fontsize=8, loc="upper right")

    a = ax[1, 1]                                                  # band Shapley
    names = list(BANDS.keys())
    a.barh(names, band_phi, color=["crimson" if v >= 0 else "royalblue" for v in band_phi])
    a.axvline(0, color="k", lw=0.6); a.invert_yaxis()
    a.set_title("Exact Shapley value per frequency band (logit units)")
    a.set_xlabel("contribution to seizure logit")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def make_figure(path, title, x, channels, cam, phi, band_phi, prob, thr):
    fig = build_figure(title, x, channels, cam, phi, band_phi, prob, thr)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# one-call API used by the Streamlit app (eeg_app.py)
# --------------------------------------------------------------------------------------
def _background_for(window_norm, ckpt, bg_file):
    """Background windows for GradientSHAP. Uses a saved bg_*.npz if its channel count matches the window,
    otherwise a zero baseline (= the dataset-mean EEG after normalisation), which makes the estimator
    equivalent to Integrated Gradients with a zero reference."""
    C = window_norm.shape[0]
    if bg_file is not None and Path(bg_file).is_file():
        bg = np.load(bg_file, allow_pickle=True)["eeg"]
        if bg.ndim == 3 and bg.shape[1] == C and bg.shape[2] == WIN:
            return torch.from_numpy(np.stack([normalise(w, ckpt) for w in bg])), f"{len(bg)} saved training windows"
    return torch.zeros(8, C, WIN), "zero (mean-EEG) baseline"


def explain_window(model, ckpt, window_norm, channels=None, shap_samples=100, bg_file=None, title="EEG window"):
    """
    Explain ONE window with exactly the model the app used for its prediction.
    window_norm: (C,1024) numpy array, ALREADY normalised the way the model sees it
                 (i.e. what predict() feeds into the network).
    Returns a dict: prob, thr, band_phi (5,), band_names, cam_t (T,), cam_ct (C,T), top_channels,
    peak_window_s (start,end of the most Grad-CAM-important half second), background, fig (matplotlib).
    """
    x = np.asarray(window_norm, dtype=np.float32)
    channels = list(channels) if channels else [f"ch{i}" for i in range(x.shape[0])]
    channels = (channels + [f"ch{i}" for i in range(len(channels), x.shape[0])])[:x.shape[0]]
    xt = torch.from_numpy(x.copy()).unsqueeze(0)
    thr = float(ckpt["threshold"])
    was_training = model.training
    model.eval()
    gc = GradCAM(model)
    try:
        with torch.enable_grad():
            cam = gc(xt.clone().requires_grad_(True))
            bg, bg_desc = _background_for(x, ckpt, bg_file)
            phi, chk = gradient_shap(model, xt, bg, n_samples=int(shap_samples), seed=0)
        with torch.no_grad():
            prob = float(torch.sigmoid(model(xt)).item())
            band_phi, _ = band_shapley(model, x)
    finally:
        gc.close()
        model.train(was_training)
    imp = np.abs(phi).sum(axis=1)
    top = [(channels[i], float(imp[i])) for i in np.argsort(-imp)[:3]]
    c = np.convolve(cam["cam_t"], np.ones(FS // 2) / (FS // 2), mode="valid")
    p0 = int(np.argmax(c)) if len(c) else 0
    fig = build_figure(title, x, channels, cam, phi, band_phi, prob, thr)
    return {"prob": prob, "thr": thr, "band_phi": band_phi, "band_names": [k.split("\n")[0] for k in BANDS],
            "cam_t": cam["cam_t"], "cam_ct": cam["cam_ct"], "top_channels": top,
            "peak_window_s": (p0 / FS, p0 / FS + 0.5), "background": bg_desc,
            "completeness_gap": chk["completeness_gap"], "fig": fig}


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def collect_windows(data_dir, dataset):
    key = {"CHB-MIT": "chb-mit", "Siena": "siena", "Bonn": "bonn"}[dataset]
    items = []
    for f in sorted(glob.glob(str(Path(data_dir) / f"{key}_*.npz"))):
        d = np.load(f, allow_pickle=True)
        if "constructed" in d.files and bool(d["constructed"]):
            continue                                              # skip stitched demo windows
        eeg = np.asarray(d["eeg"], dtype=np.float32)
        if eeg.ndim != 2 or eeg.shape[1] != WIN:
            continue
        names = [str(c) for c in d["channels"]] if "channels" in d.files else [f"ch{i}" for i in range(eeg.shape[0])]
        label = -1
        if "label" in d.files:
            raw = str(d["label"]).strip().lower()
            label = 1 if raw in ("1", "seizure") else 0 if raw in ("0", "normal", "non-seizure") else -1
        items.append((Path(f).stem, eeg, names, label))
    return items


@torch.no_grad()
def channel_ablation(model, X, labels, thr, chans, chunk=16):
    """Leave-one-channel-out: zero (= mean EEG) one channel at a time and measure the change in
    the seizure logit. Large positive 'drop' = the model leans on that channel to say 'seizure'.
    A channel that dominates for BOTH classes may be an artifact / shortcut."""
    N, C, _ = X.shape
    base = torch.cat([model(X[i:i + chunk]) for i in range(0, N, chunk)])
    rows = []
    for c in range(C):
        Xa = X.clone()
        Xa[:, c, :] = 0.0
        z = torch.cat([model(Xa[i:i + chunk]) for i in range(0, N, chunk)])
        d = (base - z).numpy()
        flips = (torch.sigmoid(z).numpy() >= thr) != (torch.sigmoid(base).numpy() >= thr)
        row = {"channel": chans[c]}
        for name, m in (("seizure", labels == 1), ("normal", labels == 0)):
            if m.any():
                row[f"mean_logit_drop_{name}"] = round(float(d[m].mean()), 3)
                row[f"alert_flips_{name}"] = int(flips[m].sum())
        rows.append(row)
    return rows


def band_summary_figure(path, title, rows):
    names = [k.split("\n")[0] for k in BANDS]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.38
    for off, (lab, col) in enumerate((("seizure", "crimson"), ("normal", "royalblue"))):
        sel = [r for r in rows if r["label"] == (1 if lab == "seizure" else 0)]
        if not sel:
            continue
        M = np.array([[r[f"shapley_{n}"] for n in names] for r in sel])
        ax.bar(np.arange(5) + (off - 0.5) * w, M.mean(0), w, yerr=M.std(0) / np.sqrt(len(M)),
               color=col, label=f"{lab} (n={len(sel)})", capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(5)); ax.set_xticklabels(names)
    ax.set_ylabel("mean Shapley value (logit units)  +/- s.e.m.")
    ax.set_title(title); ax.legend()
    plt.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo_dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--data_dir", default=None, help="folder with <dataset>_*.npz windows "
                    "(default: ../eeg_demo_samples relative to demo_dir). Optional bg_<dataset>.npz "
                    "in the same folder is used as the SHAP background.")
    ap.add_argument("--datasets", nargs="+", default=["CHB-MIT", "Siena", "Bonn"])
    ap.add_argument("--out", default="xai_out")
    ap.add_argument("--shap_samples", type=int, default=300)
    ap.add_argument("--n_figs", type=int, default=5,
                    help="per class and dataset: how many windows get a full figure + GradientSHAP "
                         "(Grad-CAM, band Shapley, deletion test and ablation use ALL windows)")
    ap.add_argument("--no_ablation", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    data_dir = args.data_dir or str(Path(args.demo_dir).parent / "eeg_demo_samples")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    keys = {"CHB-MIT": "chb-mit", "Siena": "siena", "Bonn": "bonn"}

    for ds in args.datasets:
        model, ckpt = load(args.demo_dir, ds)
        thr = float(ckpt["threshold"])
        items = collect_windows(data_dir, ds)
        if not items:
            print(f"[{ds}] no windows found in {data_dir}"); continue
        X = torch.from_numpy(np.stack([normalise(e, ckpt) for _, e, _, _ in items]))
        labels = np.array([it[3] for it in items])
        bg_file = Path(data_dir) / f"bg_{keys[ds]}.npz"
        if bg_file.is_file():
            bg = np.load(bg_file, allow_pickle=True)["eeg"]
            BG = torch.from_numpy(np.stack([normalise(w, ckpt) for w in bg]))
            bg_msg = f"background = {len(BG)} windows from {bg_file.name}"
        else:
            BG = X
            bg_msg = "background = the evaluated windows themselves (no bg file found)"
        chans = items[0][2]
        gradcam = GradCAM(model)
        print(f"\n=== {ds}: {len(items)} windows ({int((labels == 1).sum())} seizure, {int((labels == 0).sum())} normal), "
              f"threshold {thr:.4f}; {bg_msg}")
        ds_rows, cams, seizure_idx, figs_done = [], [], [], {0: 0, 1: 0, -1: 0}
        for i, (name, eeg, chs, label) in enumerate(items):
            x = X[i:i + 1]
            cam = gradcam(x.clone())
            prob = float(prob_of(model, x).item())
            band_phi, _ = band_shapley(model, X[i].numpy())
            row = {"dataset": ds, "window": name, "label": label, "prob": round(prob, 4), "alert": int(prob >= thr),
                   **{f"shapley_{k.split(chr(10))[0]}": round(float(v), 3) for k, v in zip(BANDS, band_phi)}}
            if figs_done[label] < args.n_figs:
                phi, chk = gradient_shap(model, x, BG, n_samples=args.shap_samples, seed=i)
                figs_done[label] += 1
                make_figure(out / f"{name}.png", f"{ds} - {name} (true label: {'seizure' if label == 1 else 'normal' if label == 0 else '?'})",
                            X[i].numpy(), chs, cam, phi, band_phi, prob, thr)
                row["top_channel_gradshap"] = chs[int(np.argmax(np.abs(phi).sum(axis=1)))]
                row["gradshap_f_minus_baseline"] = round(chk["f_x"] - chk["f_background"], 3)
                row["gradshap_completeness_gap"] = round(chk["completeness_gap"], 3)
            ds_rows.append(row)
            cams.append(cam["cam_t"])
            if label == 1:
                seizure_idx.append(i)
        rows.extend(ds_rows)

        # --- dataset-level results -------------------------------------------------------------
        names = [k.split(chr(10))[0] for k in BANDS]
        for lab, lv in (("seizure", 1), ("normal", 0)):
            sel = [r for r in ds_rows if r["label"] == lv]
            if sel:
                M = np.array([[r[f"shapley_{n}"] for n in names] for r in sel])
                print(f"  mean band Shapley, {lab:8s} (n={len(sel):3d}): " +
                      "  ".join(f"{n[:5]}:{v:+.2f}" for n, v in zip(names, M.mean(0))))
        sens = np.mean([r["alert"] for r in ds_rows if r["label"] == 1]) if seizure_idx else float("nan")
        spec = 1 - np.mean([r["alert"] for r in ds_rows if r["label"] == 0]) if (labels == 0).any() else float("nan")
        print(f"  on these windows: sensitivity {sens:.3f}, specificity {spec:.3f}")
        band_summary_figure(out / f"{keys[ds]}_band_summary.png", f"{ds}: mean band Shapley value by class", ds_rows)
        if seizure_idx:
            dt = deletion_test(model, [X[i] for i in seizure_idx], [cams[i] for i in seizure_idx])
            summary.append({"dataset": ds, "n_seizure_windows": len(seizure_idx), **{k: round(float(v), 4) for k, v in dt.items()}})
            print(f"  deletion test (top 25% blocks, {len(seizure_idx)} seizure windows): "
                  f"logit drop Grad-CAM = {dt['logit_drop_gradcam']:.2f} vs random = {dt['logit_drop_random']:.2f} "
                  f"(Grad-CAM larger in {dt['windows_where_gradcam_beats_random']}/{len(seizure_idx)} windows)")
        if not args.no_ablation:
            ab = channel_ablation(model, X, labels, thr, chans)
            with open(out / f"{keys[ds]}_channel_ablation.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(ab[0].keys())); w.writeheader(); w.writerows(ab)
            top = sorted(ab, key=lambda r: -abs(r.get("mean_logit_drop_seizure", 0)))[:3]
            print("  channel ablation, top-3 by |mean logit drop| on seizure windows: " +
                  ", ".join(f"{r['channel']} ({r.get('mean_logit_drop_seizure', 0):+.2f})" for r in top))

    if rows:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(out / "xai_per_window.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval=""); w.writeheader(); w.writerows(rows)
    if summary:
        with open(out / "xai_deletion_test.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    print(f"\nSaved figures and CSVs to {out.resolve()}")


if __name__ == "__main__":
    main()