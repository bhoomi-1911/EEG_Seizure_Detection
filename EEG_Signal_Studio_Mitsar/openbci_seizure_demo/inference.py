"""Checkpoint loading and frozen-model inference."""
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from model_definition import CNNBiLSTMTransformer

CHECKPOINTS = {
    "CHB-MIT": "hybrid_chb_mit_best.pt",
    "Siena": "hybrid_siena_best.pt",
    "Bonn": "hybrid_bonn_best.pt",
}


def load_model(name, folder="checkpoints"):
    path = Path(folder) / CHECKPOINTS[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    # These three files are the supplied training outputs. Refuse arbitrary paths.
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Older checkpoint dictionaries may include numpy scalar metadata,
        # which the restricted loader cannot reconstruct. Only load checkpoints
        # from this trusted, user-supplied folder; PyTorch pickle can execute code.
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"{path.name} is not a complete model checkpoint")
    model = CNNBiLSTMTransformer().eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    threshold = float(ckpt["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid saved threshold")
    return model, ckpt


def predict(model, ckpt, window, already_normalized=False):
    x = np.asarray(window, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 1024 or not np.isfinite(x).all():
        raise ValueError("Expected finite EEG array shaped (channels, 1024)")
    if not already_normalized:
        mean, std = ckpt.get("normalization_mean"), ckpt.get("normalization_std")
        if mean is None or std is None:
            raise ValueError("Bonn needs its original recording-level normalization")
        if float(std) <= 0:
            raise ValueError("Invalid checkpoint standard deviation")
        x = (x - float(mean)) / (float(std) + 1e-8)
    t0 = perf_counter()
    with torch.inference_mode():
        prob = float(torch.sigmoid(model(torch.from_numpy(x.copy()).unsqueeze(0))).item())
    latency_ms = (perf_counter() - t0) * 1000
    threshold = float(ckpt["threshold"])
    return {"probability": prob, "threshold": threshold,
            "prediction": int(prob >= threshold), "latency_ms": latency_ms}
