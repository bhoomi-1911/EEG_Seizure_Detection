"""Check strict checkpoint loading and expected window dimensions."""
import numpy as np
from inference import CHECKPOINTS, load_model, predict

for name in CHECKPOINTS:
    model, ckpt = load_model(name)
    n = int(ckpt.get("n_channels", 1))
    print(name, "channels:", n, "threshold:", ckpt["threshold"],
          "mean:", ckpt.get("normalization_mean"), "std:", ckpt.get("normalization_std"))
    if name != "Bonn":
        result = predict(model, ckpt, np.zeros((n,1024),dtype=np.float32))
        print("  dummy forward pass:", result)
    else:
        result = predict(model, ckpt, np.zeros((1,1024),dtype=np.float32), already_normalized=True)
        print("  dummy forward pass:", result)
