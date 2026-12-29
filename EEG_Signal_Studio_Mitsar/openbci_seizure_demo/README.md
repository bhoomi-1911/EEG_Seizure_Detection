# EEG Signal Studio · Mitsar SmartBCI x24

Research demonstration for the frozen CHB-MIT, Siena and Bonn hybrid EEG checkpoints. The app displays model classifications for dataset examples, mapped saved CSV files, and an EEG Studio Lab Streaming Layer (LSL) live EEG stream. It is not a medical seizure detector.

## Install and run on Windows

From the `openbci_seizure_demo` folder:

```powershell
py -3.10 -m pip install -r requirements.txt
py -3.10 -m streamlit run app.py
```

Use `py -3.10 -m pip` and `py -3.10 -m streamlit` so both commands use the same Python. If the browser shows an old version, close the Streamlit process with Ctrl+C and start it again.

## Live Mitsar setup

1. Connect SmartBCI x24 to EEG Studio using the SmartAIR adapter. In EEG Studio, start EEG input and enable its **LSL EEG output**. The app does not talk to SmartAIR directly and does not use a Cyton COM port.
2. In LabRecorder, confirm that the EEG stream appears, and record a separate `.xdf` file for the source data. LabRecorder is independent of the app.
3. In the app, choose **Live EEG Studio (LSL)**, then **Find LSL EEG streams**. Select the EEG stream with the expected channel count and sampling rate.
4. Check and assign eight referential EEG channels: Fp1, Fp2, F7, F8, T3 (T7), T4 (T8), O1, O2. Confirm the electrode positions and common reference. Channel names may have `-REF` suffixes. The app selects by label, never by assuming the first eight of the x24 channels.
5. Confirm the **LSL numeric data units** in EEG Studio or the stream metadata and choose µV, mV or V. The app converts to µV internally. The EEG Studio plot scale (e.g. `mV/cm`) does not prove the LSL numeric units.
6. Click **Start session**. At least five seconds of data must arrive before the first four-second classification. The app shows CHB-MIT, Siena and Bonn separately, and uses CHB-MIT only for the sustained alert.
7. Stop and save the LabRecorder XDF; download the mapped EEG CSV and prediction log from the app before closing or restarting it. Logs record the selected channel mapping and the units. The app's in-memory CSV is supplemental; XDF is the source recording.

If no EEG stream appears, verify EEG Studio's LSL outlet on the same computer and whether LabRecorder can see it. If channels lack labels, assign each position manually from a verified montage. Do not infer position from stream index. Do not interpret a blank/zero EEG Studio display as an EEG recording.

## Processing and interpretation

Eight selected referential channels form six bipolar derivations: FP1-F7, FP2-F8, F7-T7, F8-T8, T7-O1, T8-O2. The live pipeline filters 0.5–60 Hz, resamples to 256 Hz, and evaluates 4-second windows. CHB-MIT and Siena use their checkpoint normalization; Bonn takes one FP1-F7 bipolar signal normalized with the available recording history. The Bonn online normalization changes as the recording grows. Siena source preprocessing and the Mitsar cap montage differ, so its output is exploratory. None of the models has been validated on Mitsar EEG. A successful forward pass does not establish classification accuracy.

The live app uses a growing recording buffer for provisional filtering and can become slow on long runs. The prediction log includes model latency, not the full acquisition-to-display delay. Evaluate false alarms on confirmed non-seizure periods; seizure sensitivity is not measurable without independently annotated seizures. The prediction log by itself does not establish ground truth or processing success.

## Other files

`app.py` is the Streamlit UI; `acquisition.py` reads the LSL EEG stream; `preprocessing.py` and `inference.py` provide the model input pipeline; `make_test_samples.py` generates dataset examples; `verify_checkpoints.py` checks the three supplied checkpoint files. Saved CSV upload expects the eight mapped columns FP1, FP2, F7, F8, T7, T8, O1, O2 in µV unless another unit is selected. `.xdf` upload is not implemented in this version; keep XDF for offline analysis and use the app's mapped CSV for replay.
