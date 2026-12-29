"""Experimental Mitsar CSV replay using all usable recorded EEG channels.

Place beside inference.py, model_definition.py and checkpoints/ in the project.
"""

import copy
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch import nn
from fractions import Fraction

from inference import CHECKPOINTS, load_model, predict
try:                                    # explainability (Grad-CAM + SHAP) lives in xai_hybrid.py
    from xai_hybrid import explain_window
except Exception as _xai_error:         # app still works without it
    explain_window = None
    _XAI_IMPORT_ERROR = str(_xai_error)


FS_OUT = 256
WINDOW = 4 * FS_OUT
EEG_LABEL = re.compile(
    r"^(?:FP[12Z]|AF[3-8Z]|F[1-8Z]|FC[1-8Z]|FT[7-9]|"
    r"C[1-6Z]|CP[1-6Z]|T[3-8]|TP[7-9]|P[1-8Z]|PO[3-8Z]|"
    r"O[1-2Z]|IZ)$"
)


def electrode_name(column):
    label = str(column).strip().upper()
    label = re.sub(r"^EEG[\s_-]*", "", label)
    label = re.split(r"\s*[-:]\s*(?:REF|LE|AVG|A[12]|M[12])\b", label)[0]
    label = re.sub(r"\s+", "", label)
    return label if EEG_LABEL.fullmatch(label) else None


def read_eeg_csv(file_bytes, unit):
    # index_col=False prevents an occasional extra timestamp field from shifting
    # every electrode one column to the left.
    df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", index_col=False)
    scale = {"uV": 1.0, "mV": 1e3, "V": 1e6}[unit]
    names, arrays, rejected = [], [], []
    seen = set()
    for column in df.columns:
        name = electrode_name(column)
        if name is None:
            continue  # event, timestamp, unnamed extra fields are not EEG.
        if name in seen:
            rejected.append((str(column), "duplicate electrode label"))
            continue
        seen.add(name)
        x = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64) * scale
        if not np.isfinite(x).all():
            rejected.append((str(column), "missing, nonnumeric, or infinite sample"))
            continue
        # A channel that goes flat even briefly cannot safely be fed as valid EEG.
        n = len(x)
        chunks = [x[i:min(i + 1000, n)] for i in range(0, n, 1000)]
        if np.std(x) < 1e-6 or any(len(v) >= 500 and np.std(v) < 1e-6 for v in chunks):
            rejected.append((str(column), "flat interval"))
            continue
        names.append(str(column))
        arrays.append(x)
    if not arrays:
        raise ValueError("No usable, labeled EEG electrodes were found in the CSV.")
    return np.stack(arrays), names, rejected


def preprocess(raw_uv, fs):
    if raw_uv.shape[1] < 5 * fs:
        raise ValueError("Each recording portion needs at least five seconds.")
    # Input stays in referential form; no forced bipolar pairs or channel count.
    sos = butter(4, [0.5, min(60.0, fs * 0.475)], btype="bandpass", fs=fs, output="sos")
    clean = sosfiltfilt(sos, raw_uv, axis=1)
    ratio = Fraction(FS_OUT / fs).limit_denominator(1000)
    return resample_poly(clean, ratio.numerator, ratio.denominator, axis=1).astype(np.float32)


@st.cache_resource(show_spinner=False)
def source_model(name):
    return load_model(name, str(Path(__file__).parent / "checkpoints"))


def adapt_bn(name, windows):
    source, ckpt = source_model(name)
    mean, std = ckpt.get("normalization_mean"), ckpt.get("normalization_std")
    if mean is None or std is None or float(std) <= 0:
        raise ValueError(f"{name} checkpoint lacks valid normalization statistics.")
    model = copy.deepcopy(source).eval()
    bn_layers = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
    if not bn_layers:
        raise ValueError(f"{name} has no BatchNorm layers.")
    for layer in bn_layers:
        layer.reset_running_stats()
        layer.train()
    # One batch for the entire 5–32 window calibration set. This avoids giving
    # a four-window remainder equal weight to a 16-window batch.
    batch = torch.from_numpy(windows.copy())
    with torch.no_grad():
        model((batch - float(mean)) / (float(std) + 1e-8))
    return model.eval(), ckpt


def waveform_plot(raw, names, fs, state_color=None):
    # Keep the display focused on the eight original app positions, when present.
    selected = []
    for wanted in ("FP1", "FP2", "F7", "F8", "T7", "T8", "O1", "O2"):
        for i, name in enumerate(names):
            actual = electrode_name(name)
            actual = {"T3": "T7", "T4": "T8"}.get(actual, actual)
            if actual == wanted:
                selected.append(i)
                break
    if not selected:
        selected = list(range(min(len(names), 8)))
    n = len(selected)
    recent = raw[selected, :min(raw.shape[1], 8 * fs)]
    gap = max(float(np.percentile(np.ptp(recent, axis=1), 80)) * 1.5, 1.0)
    t = np.arange(recent.shape[1]) / fs
    fig = go.Figure()
    for i, index in enumerate(selected):
        name = names[index]
        fig.add_trace(go.Scattergl(
            x=t, y=recent[i] + (n-i-1)*gap, mode="lines", name=name,
            line=dict(width=1, color=state_color) if state_color else dict(width=1), customdata=recent[i],
            hovertemplate="%{x:.2f} s · %{customdata:.2f} µV<extra>%{fullData.name}</extra>"))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#10222c", plot_bgcolor="#10222c",
        height=max(310, 65*n), margin=dict(l=15, r=15, t=20, b=30),
        xaxis_title="Seconds from start", yaxis=dict(showticklabels=False),
        legend=dict(orientation="h", y=1.15))
    return fig


def sample_waveform_plot(signal, names, state_color=None):
    # Keep archived sample channels in their original order, as in the source app.
    n = min(len(signal), 8)
    t = np.arange(signal.shape[1]) / FS_OUT
    gap = max(float(np.percentile(np.ptp(signal[:n], axis=1), 85)) * 1.5, 0.01)
    fig = go.Figure()
    for i in range(n):
        values = signal[i]
        fig.add_trace(go.Scattergl(
            x=t, y=values + (n-i-1)*gap, mode="lines",
            name=str(names[i]) if i < len(names) else f"Ch {i+1}",
            line=dict(width=1.3, color=state_color) if state_color else dict(width=1.3),
            customdata=values,
            hovertemplate="%{x:.2f} s · %{customdata:.3f}<extra>%{fullData.name}</extra>"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#10222c", plot_bgcolor="#10222c",
                      height=max(300, 80*n), margin=dict(l=25, r=10, t=22, b=30),
                      xaxis_title="Time (s)", yaxis=dict(showticklabels=False),
                      legend=dict(orientation="h", y=1.13))
    return fig


def timeline(log):
    fig = go.Figure()
    for name, color in [("CHB-MIT", "#69dbef"), ("Siena", "#f5bf69"),
                        ("Bonn", "#c4a5f8")]:
        col = name.lower().replace("-", "_") + "_prediction"
        fig.add_trace(go.Scatter(
            x=log.start_s, y=log[col], name=name, mode="lines+markers",
            line=dict(shape="hv", color=color),
            marker=dict(size=8, color=["#ef4444" if value else "#22c55e" for value in log[col]])))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#10222c", plot_bgcolor="#10222c",
        height=320, margin=dict(l=15, r=15, t=20, b=30),
        xaxis=dict(title="Prediction window start (s)", dtick=1),
        yaxis=dict(tickvals=[0, 1], ticktext=["Non-seizure", "Seizure"], range=[-.15, 1.15]))
    return fig


def state_card(name, prediction, detail=""):
    positive = bool(prediction)
    background, border = ("#7f1d1d", "#ef4444") if positive else ("#14532d", "#22c55e")
    state = "Seizure pattern" if positive else "Non-seizure pattern"
    st.markdown(
        f'<div style="background:{background} !important;border:2px solid {border} !important;'
        f'padding:18px;border-radius:15px;color:#fff !important;margin:8px 0">'
        f'<div style="font-size:.9rem;font-weight:700;color:#fff !important">{name}</div>'
        f'<div style="font-size:1.4rem;font-weight:800;color:#fff !important">{state}</div>'
        f'<div style="font-size:.85rem;color:#fff !important">{detail}</div></div>',
        unsafe_allow_html=True)


def read_sample(file_bytes):
    with np.load(io.BytesIO(file_bytes), allow_pickle=False) as data:
        if "eeg" not in data:
            raise ValueError("This file needs an eeg array from make_test_samples.py.")
        signal = np.asarray(data["eeg"], dtype=np.float32)
        def field(key, default):
            return str(data[key].item()) if key in data else default
        dataset = field("dataset", "")
        dataset = {"chb-mit": "CHB-MIT", "chbmit": "CHB-MIT", "siena": "Siena", "bonn": "Bonn"}.get(dataset.lower(), dataset)
        label = field("label", "unknown")
        source = field("source", "unknown")
        split = field("source_split", "unknown")
        names = data["channels"].astype(str).tolist() if "channels" in data else []
        fs = int(data["fs"].item()) if "fs" in data else FS_OUT
        constructed = bool(data["constructed"].item()) if "constructed" in data else False
        boundary = float(data["boundary_sec"].item()) if "boundary_sec" in data else None
    if dataset not in CHECKPOINTS or fs != FS_OUT or signal.ndim != 2 or signal.shape[1] < WINDOW:
        raise ValueError("Expected a Bonn, CHB-MIT, or Siena sample with at least four seconds at 256 Hz.")
    if signal.shape[0] < 1 or not np.isfinite(signal).all():
        raise ValueError("The sample has no valid EEG channels or contains NaN/Inf values.")
    if dataset == "Bonn" and signal.shape[0] != 1:
        raise ValueError("Bonn dataset samples must contain one pre-normalized channel.")
    return signal, dataset, label, names, source, split, constructed, boundary


@st.cache_data(show_spinner=False)
def evaluate_sample(file_bytes, model_name):
    signal, dataset, *_ = read_sample(file_bytes)
    if model_name == "Bonn" and dataset != "Bonn":
        raise ValueError("Bonn requires the original Bonn recording normalization.")
    model, ckpt = source_model(model_name)
    rows = []
    for start in range(0, signal.shape[1] - WINDOW + 1, FS_OUT):
        result = predict(model, ckpt, signal[:, start:start+WINDOW],
                         already_normalized=(model_name == "Bonn"))
        rows.append({"start_s": start / FS_OUT, "end_s": (start + WINDOW) / FS_OUT, **result})
    return pd.DataFrame(rows)


def sample_timeline(results, boundary=None):
    fig = go.Figure(go.Scatter(
        x=results.end_s, y=results.prediction, mode="lines+markers",
        line=dict(shape="hv", color="#b4c6ce", width=2),
        marker=dict(size=10, color=["#ef4444" if x else "#22c55e" for x in results.prediction]),
        text=["Seizure pattern" if x else "Non-seizure pattern" for x in results.prediction],
        hovertemplate="Window ends %{x:g} s · %{text}<extra></extra>"))
    if boundary is not None:
        fig.add_vline(x=boundary, line_dash="dot", line_color="#fbbf24",
                      annotation_text="Constructed join")
    fig.update_layout(template="plotly_dark", paper_bgcolor="#10222c", plot_bgcolor="#10222c",
                      height=310, margin=dict(l=15, r=15, t=30, b=30),
                      xaxis_title="Window end time (s)",
                      yaxis=dict(tickvals=[0, 1], ticktext=["Non-seizure", "Seizure"], range=[-.15, 1.15]))
    return fig


XAI_BG_NAMES = {"CHB-MIT": "chb-mit", "Siena": "siena", "Bonn": "bonn"}


def describe_explanation(res):
    names, phi = res["band_names"], np.asarray(res["band_phi"])
    order = np.argsort(-phi)
    up = [f"{names[i]} ({phi[i]:+.1f})" for i in order if phi[i] > 0][:2]
    down = [f"{names[i]} ({phi[i]:+.1f})" for i in order[::-1] if phi[i] < 0][:2]
    state = "Seizure pattern" if res["prob"] >= res["thr"] else "Non-seizure pattern"
    lines = [f"**{state}** — P(seizure) = {res['prob']:.3f}, threshold = {res['thr']:.3f}."]
    lines.append("Frequency bands pushing toward **seizure**: " + (", ".join(up) if up else "none") + ".")
    lines.append("Frequency bands pushing toward **non-seizure**: " + (", ".join(down) if down else "none") + ".")
    a, b = res["peak_window_s"]
    lines.append(f"Grad-CAM is strongest around **{a:.1f}–{b:.1f} s** of the window. "
                 "Most influential channels (GradientSHAP): " +
                 ", ".join(f"{n}" for n, _ in res["top_channels"]) + ".")
    return "  \n".join(lines)


def explain_panel(scope, window_key, model_options, get_inputs, names, title):
    """Explain-this-window button. get_inputs(model_name) -> (model, ckpt, window already normalised
    exactly as the model sees it). The explanation reuses the SAME model object the prediction used
    (for Mitsar: the BatchNorm-calibrated copy)."""
    st.divider()
    st.markdown("#### Explain this window")
    if explain_window is None:
        st.info("Explainability is unavailable: put xai_hybrid.py next to this file and install matplotlib. "
                f"({_XAI_IMPORT_ERROR})")
        return
    choice = (st.selectbox("Model to explain", model_options, key=f"{scope}_xai_model")
              if len(model_options) > 1 else model_options[0])
    samples = 100
    run_key = f"{scope}|{window_key}|{choice}|{samples}"
    if st.button("🔍 Explain this window", key=f"{scope}_xai_button"):
        with st.spinner("Computing Grad-CAM, GradientSHAP and band Shapley values..."):
            model, ckpt, window = get_inputs(choice)
            bg = Path(__file__).parent / "xai_test_windows" / f"bg_{XAI_BG_NAMES[choice]}.npz"
            st.session_state["xai_result"] = (run_key, explain_window(
                model, ckpt, window, names, shap_samples=samples, bg_file=bg,
                title=f"{choice} model · {title}"))
    stored = st.session_state.get("xai_result")
    if stored and stored[0] == run_key:
        res = stored[1]
        st.markdown(describe_explanation(res))
        st.pyplot(res["fig"], clear_figure=False)
        st.caption(f"SHAP background: {res['background']}. Grad-CAM = which moments of the CNN features drove the "
                   "seizure score; GradientSHAP = signed contribution per channel and time point; band Shapley = "
                   "exact contribution of each EEG frequency band. These show what drives the MODEL's output; "
                   "they do not prove that a region is clinically meaningful.")


st.set_page_config(page_title="EEG • All-channel experiment", page_icon="◉", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Space+Grotesk:wght@600;700&display=swap');
.stApp {background:radial-gradient(circle at top right,#173844,#08141e 60%);color:#eaf3f5;font-family:'DM Sans',sans-serif}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif}
.hero {padding:26px 30px;border:1px solid #365664;border-radius:22px;background:linear-gradient(110deg,#173540,#10242f);margin-bottom:20px}
.hero small {color:#78dfd2;letter-spacing:.18em;font-weight:700}
.hero h1 {color:#f3ffff;margin:7px 0;font-size:clamp(1.8rem,3vw,3rem)}
.hero p {color:#bdd1d5;margin:0}
div[data-testid="stPlotlyChart"] {border:1px solid #34525b;border-radius:16px}
.stButton > button, .stDownloadButton > button, button[data-testid^="stBaseButton"] {background-color:#000 !important;color:#fff !important;border:1px solid #365664 !important}
.stButton > button *, .stDownloadButton > button *, button[data-testid^="stBaseButton"] * {color:#fff !important}
.stButton > button:hover, .stDownloadButton > button:hover, button[data-testid^="stBaseButton"]:hover {background-color:#14232b !important;border-color:#78dfd2 !important}
@media(max-width:680px){.hero{padding:17px}}
</style>
<div class="hero"><small>EEG / SIGNAL STUDIO · EXPERIMENT</small>
<h1>EEG signal studio</h1>
<p>Explore archived dataset samples and replay Mitsar EEG recordings.</p></div>
""", unsafe_allow_html=True)
st.caption("Research demonstration")

with st.sidebar:
    st.markdown("### Signal studio")
    mode = st.radio("Input", ["Dataset sample", "Mitsar CSV recording"], label_visibility="collapsed")
    st.divider()

if mode == "Dataset sample":
    st.subheader("Dataset sample")
    sample_upload = st.file_uploader("Open a generated .npz test sample", type="npz", key="dataset_sample")
    if sample_upload is not None:
        try:
            file_bytes = sample_upload.getvalue()
            signal, dataset, label, names, source, split, constructed, boundary = read_sample(file_bytes)
            duration = signal.shape[1] / FS_OUT
            st.caption(f"{dataset} · {label} · {split} split · {len(signal)} channels · "
                       f"{duration:g} seconds · {FS_OUT} Hz")
            if constructed:
                st.warning("Constructed demo: separately archived segments were joined at 10 s. "
                           "The join may create an artifact; it is not a recorded seizure onset.")
            with st.expander("Source information"):
                st.code(source)
            if duration > 4:
                st.plotly_chart(sample_waveform_plot(signal, names), use_container_width=True)
            results = evaluate_sample(file_bytes, dataset)
            st.plotly_chart(sample_timeline(results, boundary), use_container_width=True)
            st.download_button("Download window predictions", results.to_csv(index=False).encode(),
                               "sample_predictions.csv", mime="text/csv")
            if len(results) == 1:
                selected = 0
                st.caption("Prediction window: 0–4 s")
            else:
                selected = st.slider("Inspect a four-second window starting at", min_value=0,
                                     max_value=len(results)-1, value=0, format="%d s",
                                     key="sample_start")
            view = signal[:, selected*FS_OUT:selected*FS_OUT+WINDOW]
            primary = results.iloc[selected]
            color = "#ef4444" if primary.prediction else "#22c55e"
            st.plotly_chart(sample_waveform_plot(view, names, state_color=color), use_container_width=True)
            selected_models = [dataset]
            cards = st.columns(len(selected_models))
            for column, model_name in zip(cards, selected_models):
                with column:
                    model, ckpt = source_model(model_name)
                    current = predict(model, ckpt, view, already_normalized=(model_name == "Bonn"))
                    state_card(model_name, current["prediction"],
                               f"Window {selected}–{selected+4} s · archived label: {label} · "
                               f"inference {current['latency_ms']:.1f} ms")
            def sample_inputs(model_name):
                model, ckpt = source_model(model_name)
                if model_name == "Bonn":
                    return model, ckpt, view
                return model, ckpt, (view - float(ckpt["normalization_mean"])) / (float(ckpt["normalization_std"]) + 1e-8)
            explain_panel("sample", f"{hash(file_bytes)}|{selected}", selected_models, sample_inputs, names,
                          f"{dataset} sample, window {selected}-{selected+4} s")
            st.caption("Waveform color follows the matching dataset model's selected-window prediction; "
                       "it does not label each individual EEG sample.")
        except Exception as exc:
            st.error(str(exc))

elif mode == "Mitsar CSV recording":
    upload = st.file_uploader("Upload saved Mitsar EEG CSV", type="csv")
    left, right = st.columns(2)
    with left:
        fs = st.number_input("Sampling rate from EEG Studio (Hz)", min_value=125, max_value=4000, value=250)
    with right:
        unit = st.selectbox("Signal units (confirm in EEG Studio)", ["uV", "mV", "V"], index=1)

    if upload is not None:
        try:
            raw, names, rejected = read_eeg_csv(upload.getvalue(), unit)
            duration = raw.shape[1] / fs
            max_windows = min(32, int((duration - 20) // 4))
            if max_windows < 5:
                raise ValueError("Need at least 40 seconds: 20 for calibration and 20 for predictions.")
            if rejected:
                st.warning(f"Excluded {len(rejected)} invalid or duplicate EEG channels.")
                st.dataframe(pd.DataFrame(rejected, columns=["CSV column", "Reason"]),
                             hide_index=True, use_container_width=True)
            st.plotly_chart(waveform_plot(raw, names, fs), use_container_width=True)

            count = min(10, max_windows)
            split = int(count) * 4 * int(fs)
            offset = int(count) * 4

            cal = preprocess(raw[:, :split], int(fs))
            test = preprocess(raw[:, split:], int(fs))
            windows = np.stack([cal[:, i*WINDOW:(i+1)*WINDOW] for i in range(int(count))])
            # Experimental Bonn all-channel path: retain its one recording-level
            # z-score step, independently for each input channel. The model is
            # frozen, and predict(already_normalized=True) does not normalize again.
            bonn_full = preprocess(raw, int(fs))
            bonn_mean = bonn_full.mean(axis=1, keepdims=True)
            bonn_std = bonn_full.std(axis=1, keepdims=True)
            if np.any(bonn_std <= 1e-8):
                raise ValueError("At least one Bonn input channel has near-zero variance.")
            models = {}
            with st.spinner("Evaluating"):
                for model_name in ("CHB-MIT", "Siena"):
                    models[model_name] = adapt_bn(model_name, windows)
                models["Bonn"] = source_model("Bonn")
                rows = []
                for start in range(0, test.shape[1] - WINDOW + 1, FS_OUT):
                    row = {"start_s": len(rows) + 1,
                           "end_s": len(rows) + 4,
                           "channels_used": len(names),
                           "input_type": "all usable referential EEG channels",
                           "bonn_channel": "all usable referential EEG channels"}
                    segment = test[:, start:start+WINDOW]
                    for model_name, (model, ckpt) in models.items():
                        if model_name == "Bonn":
                            absolute_start = offset * FS_OUT + start
                            bonn_segment = ((bonn_full[:, absolute_start:absolute_start+WINDOW] - bonn_mean) /
                                            (bonn_std + 1e-8)).astype(np.float32)
                            result = predict(model, ckpt, bonn_segment, already_normalized=True)
                        else:
                            result = predict(model, ckpt, segment)
                        prefix = model_name.lower().replace("-", "_")
                        row.update({prefix+"_"+key: result[key] for key in
                                    ("prediction", "probability", "threshold", "latency_ms")})
                    rows.append(row)
            if not rows:
                raise ValueError("Not enough samples remain for an evaluated four-second window.")
            log = pd.DataFrame(rows)
            st.plotly_chart(timeline(log), use_container_width=True)
            if len(log) == 1:
                inspected = 0
                st.caption("1–4 s")
            else:
                inspected = st.select_slider("Inspect prediction window", options=list(range(1, len(log) + 1)), value=1, format_func=lambda start: f"{start}–{start + 3} s") - 1
            cols = st.columns(3)
            for col, model_name in zip(cols, ("CHB-MIT", "Siena", "Bonn")):
                prefix = model_name.lower().replace("-", "_")
                pred = int(log.iloc[inspected][prefix+"_prediction"])
                with col:
                    state_card(model_name, pred, f"Window {inspected + 1}–{inspected + 4} s")
            def mitsar_inputs(model_name):
                model, ckpt = models[model_name]
                start = inspected * FS_OUT
                if model_name == "Bonn":
                    abs_start = offset * FS_OUT + start
                    window = ((bonn_full[:, abs_start:abs_start+WINDOW] - bonn_mean) / (bonn_std + 1e-8)).astype(np.float32)
                else:
                    window = (test[:, start:start+WINDOW] - float(ckpt["normalization_mean"])) / (float(ckpt["normalization_std"]) + 1e-8)
                return model, ckpt, window
            explain_panel("mitsar", f"{hash(upload.getvalue())}|{int(count)}|{inspected}", ["CHB-MIT", "Siena", "Bonn"],
                          mitsar_inputs, names, f"Mitsar window {inspected + 1}–{inspected + 4} s")
            st.download_button("Download prediction log", log.to_csv(index=False).encode(),
                               "mitsar_all_channels_experimental_predictions.csv", mime="text/csv")
        except Exception as exc:
            st.error(str(exc))