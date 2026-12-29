"""Explicit units, montage, filtering and resampling for recorded/live EEG."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly
from fractions import Fraction

TARGET_FS = 256


def process_referential(raw, fs, unit="uV", bipolar=True):
    """raw is (channels, samples); channels must follow FP1 FP2 F7 F8 T7 T8 O1 O2.

    This is a demo montage, not proof of montage compatibility with CHB-MIT.
    Filter continuous signal before extracting overlapping windows.
    """
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 8 or x.shape[1] < int(fs * 5):
        raise ValueError("Need 8 mapped channels and at least 5 seconds of data")
    if not np.isfinite(x).all():
        raise ValueError("NaN/Inf in EEG")
    if unit == "V":
        x *= 1e6
    elif unit == "mV":
        x *= 1e3
    elif unit != "uV":
        raise ValueError("Choose V, mV or uV explicitly")
    if bipolar:
        x = np.stack((x[0]-x[2], x[1]-x[3], x[2]-x[4],
                      x[3]-x[5], x[4]-x[6], x[5]-x[7]))
    nyq = fs / 2
    high = min(60., nyq * .95)
    if high <= .5:
        raise ValueError("Sampling rate too low")
    sos = butter(4, [.5, high], btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    ratio = Fraction(TARGET_FS / fs).limit_denominator(1000)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=-1).astype(np.float32)


def latest_window(processed):
    if processed.shape[1] < 1024:
        raise ValueError("Four seconds have not arrived")
    return processed[:, -1024:]
