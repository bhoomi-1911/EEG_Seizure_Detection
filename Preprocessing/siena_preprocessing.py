import os
import re
import json
import time
import numpy as np
import mne

# ============================================================
# CONFIG  (values that MUST match CHB-MIT / Bonn per the
# standardization guide are copied over unchanged)
# ============================================================

INPUT_DIR = "sienascalp_dataset"          # CHANGE to real Siena dataset root
OUTPUT_DIR = "siena_processed"
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "manifest.json")

WINDOW_SEC = 4
FS = 256
WINDOW_SAMPLES = WINDOW_SEC * FS          # 1024 samples per window
SEIZURE_STRIDE_SEC = 2                    # 50% overlap for seizure windows
NORMAL_STRIDE_SEC = 4                     # no overlap for normal windows

PREICTAL_BUFFER_SEC = 300                 # exclude 5 min before/after seizure
MAX_NORMAL_PER_SEIZURE = 5
MAX_NORMAL_IF_NO_SEIZURE = 100

INT16_SCALE = 100.0
NOTCH_FREQ_HZ = 50.0                      # Siena recorded in Italy -> 50Hz powerline

SEIZURE_OVERLAP_THRESHOLD = 0.5

# Siena uses a REFERENTIAL (unipolar) montage, unlike CHB-MIT's bipolar pairs.
# This is the canonical 29-channel list confirmed from PN00's real EDF header
# (NOT copied from the doc, which had a typo: doc listed channel 5 as "1",
# real EDF header shows it is O1). Non-EEG channels (EKG, SPO2, HR, markers)
# are excluded explicitly by name below, since EDF doesn't reliably tag them.
CANONICAL_CHANNELS = [
    "FP1", "F3", "C3", "P3", "O1", "F7", "T3", "T5",
    "FC1", "FC5", "CP1", "CP5", "F9", "FZ", "CZ", "PZ",
    "FP2", "F4", "C4", "P4", "O2", "F8", "T4", "T6",
    "FC2", "FC6", "CP2", "CP6", "F10"
]

# Non-EEG channel name fragments to always exclude, confirmed from PN00 header
# (EEG Fp1, ... EKG EKG, SPO2, HR, "1", "2", MK). Match is case-insensitive
# and substring-based for the EKG/SPO2/HR/MK names; "1"/"2" are matched exactly
# since they're bare numeric channel labels, not EEG electrode names.
NON_EEG_EXACT = {"1", "2", "MK", "SPO2", "HR"}
NON_EEG_SUBSTR = ["EKG"]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# MANIFEST (identical pattern to CHB-MIT — resumable runs)
# ============================================================

def load_manifest():
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r") as f:
            return json.load(f)
    return {"completed": [], "log": [], "anomalies": []}


def save_manifest(manifest):
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


# ============================================================
# STEP 1: parse Seizures-list-PNxx.txt
#
# Format (confirmed from real PN00 file):
#   Seizure n <k>
#   File name: PNxx-k.edf
#   Registration start time: HH.MM.SS
#   Registration end time:  HH.MM.SS
#   Seizure start time: HH.MM.SS
#   Seizure end time: HH.MM.SS
#
# One file can have multiple seizure blocks (e.g. PN10-4.5.6.edf covers
# seizures 4, 5 and 6) -- the files dict below accumulates all of them,
# same pattern as the CHB-MIT parser.
#
# Times are clock times, not offsets. "Registration start time" is used
# as the t=0 reference for that file. Verified against real EDF headers:
# registration-start clock time in the doc reliably matches the file's
# true start; registration-end is consistently ~20s short of the real
# file duration, so it is NOT used as a reliability anchor, only start is.
# ============================================================

def _parse_clock(s):
    """'19.58.36' or '16:13.23' (mixed separators, confirmed in real PN12
    data) -> seconds since midnight. Splits on either ':' or '.'."""
    parts = re.split(r"[:.]", s.strip())
    h, m, sec = (int(x) for x in parts[:3])
    return h * 3600 + m * 60 + sec


def _normalize_filename_typo(fname):
    """Fixes the letter-O-for-digit-0 typo confirmed in real PN06 data
    ("PNO6-1.edf" -> "PN06-1.edf")."""
    return re.sub(r"^PNO(\d)", r"PN0\1", fname.strip(), flags=re.IGNORECASE)


def _resolve_filename(subject, raw_name, on_disk_files, manifest=None):
    """
    Resolves a parsed filename against the real files actually present for
    this subject. Confirmed real-world mismatches this handles:
      - PN06: "PNO6-1.edf" (letter O) vs real "PN06-1.edf" (digit 0)
      - PN01: doc says "PN01.edf" (no file number) vs real "PN01-1.edf"
      - PN11: doc says "PN11-.edf" (missing number) vs real "PN11-1.edf"
    Never guesses when ambiguous (more than one on-disk file and no match)
    -- logs instead of silently picking one.
    """
    fixed = _normalize_filename_typo(raw_name)
    on_disk_lower = {f.lower(): f for f in on_disk_files}

    if fixed.lower() in on_disk_lower:
        return on_disk_lower[fixed.lower()]

    if len(on_disk_files) == 1:
        # Single-file subject: the doc's filename doesn't need to be exact,
        # e.g. "PN01.edf" for a subject whose only real file is "PN01-1.edf".
        return on_disk_files[0]

    if manifest is not None:
        manifest["anomalies"].append({
            "subject": subject, "issue": "filename_unresolved",
            "raw_name": raw_name, "on_disk_files": on_disk_files,
        })
    print(f"    [ANOMALY] {subject}: could not resolve filename '{raw_name}' "
          f"against on-disk files {on_disk_files} -- needs manual review")
    return None


def parse_siena_annotations(subject, on_disk_files, manifest=None):
    """
    Returns {filename: {"seizures": [(start_sec, end_sec), ...]}}
    offsets are seconds relative to that file's own registration start.

    Handles real format variance confirmed across all 13 subjects' text
    files, not just the PN00 format originally assumed:
      - context carry-over: file/registration lines aren't always restated
        per seizure block (confirmed in PN01 and PN12) -- "ctx" persists
        across blocks, only overwritten when a new File name/Registration
        line actually appears, while "cur" (seizure start/end) resets fresh
        for every "Seizure n" block.
      - flexible labels: accepts both "Seizure start time:"/"Start time:"
        and "Seizure end time:"/"End time:" (PN01 uses the short form).
      - filename typo normalization + fallback resolution against real
        on-disk files (see _resolve_filename).

    Anomalies (seizure end beyond registration window, seizure end before
    seizure start, unresolvable filenames) are logged into
    manifest["anomalies"] rather than silently trusted or silently dropped,
    and the offending seizure is DROPPED so a bad timestamp can't corrupt
    labeling -- but the run continues.
    """
    txt_path = os.path.join(INPUT_DIR, subject, f"Seizures-list-{subject}.txt")
    with open(txt_path, "r", errors="ignore") as f:
        text = f.read()

    files = {}
    ctx = {}   # persistent: file, reg_start, reg_end -- carries across blocks
    cur = {}   # per-seizure: sz_start, sz_end -- resets every "Seizure n" block

    def flush(ctx, cur):
        if not cur.get("sz_start") or not cur.get("sz_end"):
            return  # nothing pending

        raw_fname = ctx.get("file")
        if raw_fname is None:
            if manifest is not None:
                manifest["anomalies"].append({
                    "subject": subject, "issue": "seizure with no known filename",
                    "raw": dict(cur),
                })
            print(f"    [ANOMALY] {subject}: seizure times found with no "
                  f"filename context -- dropped")
            return

        fname = _resolve_filename(subject, raw_fname, on_disk_files, manifest)
        if fname is None:
            return  # unresolved, already logged

        files.setdefault(fname, {"seizures": []})

        reg_start = ctx.get("reg_start")
        if reg_start is None:
            if manifest is not None:
                manifest["anomalies"].append({
                    "subject": subject, "file": fname,
                    "issue": "no registration start time available -- "
                             "cannot compute reliable offset",
                    "raw": dict(cur),
                })
            print(f"    [ANOMALY] {subject}/{fname}: no registration start "
                  f"time known -- seizure DROPPED")
            return

        try:
            rs = _parse_clock(reg_start)
            ss = _parse_clock(cur["sz_start"])
            se = _parse_clock(cur["sz_end"])
        except Exception as e:
            if manifest is not None:
                manifest["anomalies"].append({
                    "subject": subject, "file": fname,
                    "issue": f"unparseable clock time: {e}", "raw": dict(cur),
                })
            print(f"    [ANOMALY] {subject}/{fname}: unparseable clock time "
                  f"({e}) -- seizure DROPPED")
            return

        if ss < rs:
            ss += 86400
        if se < rs:
            se += 86400

        sz_start_off = ss - rs
        sz_end_off = se - rs

        anomaly = None
        if sz_end_off <= sz_start_off:
            anomaly = f"seizure end ({sz_end_off}s) <= seizure start ({sz_start_off}s)"
        elif ctx.get("reg_end"):
            re_ = _parse_clock(ctx["reg_end"])
            if re_ < rs:
                re_ += 86400
            reg_dur = re_ - rs
            if sz_end_off > reg_dur + 60:
                # +60s slack: registration-end time itself was found to run
                # ~20s short of real EDF duration (confirmed on PN00), so
                # allow a small margin -- but a seizure running far past the
                # documented recording window is a real data error, not slack.
                anomaly = (f"seizure end ({sz_end_off}s) exceeds registration "
                           f"window ({reg_dur}s) by more than 60s slack")

        if anomaly:
            if manifest is not None:
                manifest["anomalies"].append({
                    "subject": subject, "file": fname, "issue": anomaly,
                    "raw": dict(cur),
                })
            print(f"    [ANOMALY] {subject}/{fname}: {anomaly} -- seizure "
                  f"DROPPED, needs manual review against raw data")
            return

        files[fname]["seizures"].append((sz_start_off, sz_end_off))

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("Seizure n"):
            flush(ctx, cur)
            cur = {}
        elif line.startswith("File name:"):
            ctx["file"] = line.split(":", 1)[1].strip()
        elif line.startswith("Registration start time:"):
            ctx["reg_start"] = line.split(":", 1)[1].strip()
        elif line.startswith("Registration end time:"):
            ctx["reg_end"] = line.split(":", 1)[1].strip()
        elif line.startswith("Seizure start time:") or line.startswith("Start time:"):
            cur["sz_start"] = line.split(":", 1)[1].strip()
        elif line.startswith("Seizure end time:") or line.startswith("End time:"):
            cur["sz_end"] = line.split(":", 1)[1].strip()
    flush(ctx, cur)  # flush final pending block

    return files


# ============================================================
# STEP 2: load + resample + filter + channel-select
# ============================================================

def preprocess_raw(subject, filename):
    edf_path = os.path.join(INPUT_DIR, subject, filename)
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

    if raw.info["sfreq"] != FS:
        raw.resample(FS, verbose=False)

    # Normalize channel names: strip leading "EEG " prefix (present in real
    # Siena EDF headers), strip whitespace, uppercase -- so they match
    # CANONICAL_CHANNELS regardless of source formatting quirks.
    def clean_name(ch):
        c = ch.strip().upper()
        c = re.sub(r"^EEG\s+", "", c)
        c = re.sub(r"^EKG\s+", "EKG", c)
        return c

    raw.rename_channels({ch: clean_name(ch) for ch in raw.ch_names})

    # Explicitly drop non-EEG channels (EKG, SPO2, HR, bare numeric/marker
    # channels) rather than relying on MNE's channel-type guess, which
    # mislabels all of these as "eeg" for this dataset (confirmed on PN00).
    to_drop = [
        ch for ch in raw.ch_names
        if ch in NON_EEG_EXACT or any(s in ch for s in NON_EEG_SUBSTR)
    ]
    if to_drop:
        raw.drop_channels(to_drop)

    canonical_upper = [ch.upper() for ch in CANONICAL_CHANNELS]
    available = [ch for ch in canonical_upper if ch in raw.ch_names]
    n_available = len(available)
    n_total_in_file = len(raw.ch_names)

    # Siena subjects legitimately have different channel counts (confirmed:
    # PN10 has 20 EEG channels per subject_info.csv vs 29 for most others),
    # so a fixed minimum threshold is more lenient than CHB-MIT's; the
    # channel-agnostic encoder handles this per the standardization guide.
    MIN_CHANNELS = 10
    if n_available < MIN_CHANNELS:
        print(f"    [skip] only {n_available}/{len(canonical_upper)} canonical channels "
              f"(file has {n_total_in_file} total) -- skipping")
        return None, [], n_available, n_total_in_file

    raw.pick(available)
    selected_channels = list(raw.ch_names)

    raw.filter(
        l_freq=0.5, h_freq=40.0,
        method="iir",
        iir_params=dict(order=5, ftype="butter"),
        verbose=False
    )
    raw.notch_filter(
        freqs=NOTCH_FREQ_HZ,
        method="iir",
        iir_params=dict(order=4, ftype="butter"),
        verbose=False
    )

    data = raw.get_data(units="uV")
    return data, selected_channels, n_available, n_total_in_file


# ============================================================
# STEP 3: windowing -- identical logic to CHB-MIT (ported unchanged,
# this function is dataset-agnostic: raw data + seizure list + fs in,
# labeled windows out)
# ============================================================

def make_windows(data, seizures, subject, filename, fs=FS):
    n_channels, n_samples = data.shape

    ictal_mask = np.zeros(n_samples, dtype=bool)
    exclude_mask = np.zeros(n_samples, dtype=bool)

    for start_sec, end_sec in seizures:
        start_s = min(int(start_sec * fs), n_samples)
        end_s = min(int(end_sec * fs), n_samples)
        ictal_mask[start_s:end_s] = True
        buf_start_s = max(0, int((start_sec - PREICTAL_BUFFER_SEC) * fs))
        buf_end_s = min(n_samples, int((end_sec + PREICTAL_BUFFER_SEC) * fs))
        exclude_mask[buf_start_s:buf_end_s] = True

    min_overlap_samples = int(WINDOW_SAMPLES * SEIZURE_OVERLAP_THRESHOLD)

    seizure_windows = []
    seizure_meta = []
    if seizures:
        stride = SEIZURE_STRIDE_SEC * fs
        for start_s in range(0, n_samples - WINDOW_SAMPLES, stride):
            end_s = start_s + WINDOW_SAMPLES
            window = data[:, start_s:end_s]
            if window.shape[1] != WINDOW_SAMPLES:
                continue
            overlap = int(ictal_mask[start_s:end_s].sum())
            if overlap >= min_overlap_samples:
                seizure_windows.append(window)
                seizure_meta.append({
                    "subject": subject, "file": filename,
                    "start_sample": int(start_s), "end_sample": int(end_s),
                    "label": 1, "overlap_samples": overlap,
                })

    normal_candidates = []
    normal_meta_candidates = []
    stride = NORMAL_STRIDE_SEC * fs
    for start_s in range(0, n_samples - WINDOW_SAMPLES, stride):
        end_s = start_s + WINDOW_SAMPLES
        window = data[:, start_s:end_s]
        if window.shape[1] != WINDOW_SAMPLES:
            continue
        if not exclude_mask[start_s:end_s].any():
            normal_candidates.append(window)
            normal_meta_candidates.append({
                "subject": subject, "file": filename,
                "start_sample": int(start_s), "end_sample": int(end_s),
                "label": 0, "overlap_samples": 0,
            })

    n_seizure = len(seizure_windows)
    cap = n_seizure * MAX_NORMAL_PER_SEIZURE if n_seizure > 0 else MAX_NORMAL_IF_NO_SEIZURE
    if len(normal_candidates) > cap:
        idx = np.linspace(0, len(normal_candidates) - 1, cap).astype(int)
        normal_windows = [normal_candidates[i] for i in idx]
        normal_meta = [normal_meta_candidates[i] for i in idx]
    else:
        normal_windows = normal_candidates
        normal_meta = normal_meta_candidates

    def to_int16(windows):
        if not windows:
            return np.empty((0, n_channels, WINDOW_SAMPLES), dtype=np.int16)
        arr = np.stack(windows).astype(np.float32) * INT16_SCALE
        return np.clip(arr, -32000, 32000).astype(np.int16)

    return to_int16(seizure_windows), to_int16(normal_windows), seizure_meta, normal_meta


# ============================================================
# MAIN LOOP -- identical pattern to CHB-MIT
# ============================================================

def process_subject(subject, manifest):
    print(f"\n{'='*50}")
    print(f"  SUBJECT: {subject}")
    print(f"{'='*50}")

    subject_dir = os.path.join(OUTPUT_DIR, subject)
    os.makedirs(subject_dir, exist_ok=True)

    # Real on-disk EDF files are gathered FIRST, so the parser can resolve
    # filename typos/mismatches (PNO6 vs PN06, PN01.edf vs PN01-1.edf, etc.)
    # against ground truth rather than against the possibly-wrong doc text.
    on_disk = sorted(
        f for f in os.listdir(os.path.join(INPUT_DIR, subject))
        if f.lower().endswith(".edf")
    )

    file_info = parse_siena_annotations(subject, on_disk, manifest)

    # Also include files with NO seizures listed at all (pure-normal files)
    # that the seizure-list txt wouldn't mention.
    for f in on_disk:
        file_info.setdefault(f, {"seizures": []})

    for filename, info in file_info.items():
        key = f"{subject}/{filename}"
        if key in manifest["completed"]:
            print(f"  [skip] {filename} already done")
            continue

        edf_path = os.path.join(INPUT_DIR, subject, filename)
        if not os.path.exists(edf_path):
            print(f"  [missing] {filename} not found in input -- skipping")
            continue

        try:
            t0 = time.time()
            print(f"\n  [process] {filename}")

            result, selected_channels, n_ch_available, n_ch_total = preprocess_raw(subject, filename)
            t1 = time.time()
            print(f"    preprocess: {t1-t0:.1f}s | channels: {n_ch_available}/{len(CANONICAL_CHANNELS)} "
                  f"(file has {n_ch_total} total)")

            if result is None:
                manifest["completed"].append(key)
                manifest["log"].append({
                    "file": key, "status": "skipped_channels",
                    "channels_available": n_ch_available, "channels_total": n_ch_total,
                })
                save_manifest(manifest)
                continue

            data = result
            seizures = info.get("seizures", [])
            print(f"    seizures: {len(seizures)} {seizures if seizures else '(none)'}")

            seizure_windows, normal_windows, seizure_meta, normal_meta = make_windows(
                data, seizures, subject, filename
            )
            t2 = time.time()
            print(f"    windowing: {t2-t1:.1f}s | seizure={seizure_windows.shape[0]} "
                  f"normal={normal_windows.shape[0]}")

            out_path = os.path.join(subject_dir, f"{filename.replace('.edf', '')}.npz")
            np.savez_compressed(
                out_path,
                dataset="siena",
                seizure_windows=seizure_windows,
                normal_windows=normal_windows,
                selected_channels=np.array(selected_channels),
                seizure_meta=np.array(json.dumps(seizure_meta)),
                normal_meta=np.array(json.dumps(normal_meta)),
                scale_factor=np.float32(INT16_SCALE),
                subject=f"siena_{subject}",
                filename=filename,
                n_seizure_events=len(seizures),
                window_sec=WINDOW_SEC,
                fs=FS,
            )
            t3 = time.time()
            size_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(f"    save: {t3-t2:.1f}s | size: {size_mb:.2f} MB | TOTAL: {t3-t0:.1f}s")

            # Same automatic sanity check as CHB-MIT -- catches the
            # units/all-zero bug immediately after every single save.
            check = np.load(out_path, allow_pickle=True)
            has_normal = check["normal_windows"].shape[0] > 0
            has_seizure = check["seizure_windows"].shape[0] > 0
            if has_normal:
                nz = check["normal_windows"]
                print(f"  [sanity check] normal_windows: min={nz.min()} max={nz.max()} "
                      f"std={nz.std():.2f} {'*** ALL ZERO -- BUG! ***' if nz.std() == 0 else '(OK)'}")
            if has_seizure:
                sz = check["seizure_windows"]
                print(f"  [sanity check] seizure_windows: min={sz.min()} max={sz.max()} "
                      f"std={sz.std():.2f} {'*** ALL ZERO -- BUG! ***' if sz.std() == 0 else '(OK)'}")

            manifest["completed"].append(key)
            manifest["log"].append({
                "file": key, "status": "ok",
                "seizure_windows": int(seizure_windows.shape[0]),
                "normal_windows": int(normal_windows.shape[0]),
                "seizure_events": len(seizures),
                "channels_used": n_ch_available,
                "channels_total": n_ch_total,
                "selected_channels": selected_channels,
            })
            save_manifest(manifest)

        except Exception as e:
            print(f"  [ERROR] {filename}: {e}")
            continue


def print_summary(manifest):
    print("\n" + "=" * 50)
    print("SIENA PREPROCESSING SUMMARY")
    print("=" * 50)
    ok = [e for e in manifest["log"] if e.get("status") == "ok"]
    skipped = [e for e in manifest["log"] if e.get("status") == "skipped_channels"]
    total_s = sum(e.get("seizure_windows", 0) for e in ok)
    total_n = sum(e.get("normal_windows", 0) for e in ok)
    print(f"Files processed:              {len(ok)}")
    print(f"Files skipped (ch mismatch):  {len(skipped)}")
    print(f"Total seizure windows:        {total_s}")
    print(f"Total normal windows:         {total_n}")
    if total_s:
        print(f"Seizure:Normal ratio:         1:{total_n // total_s}")
    if manifest["anomalies"]:
        print(f"\n*** {len(manifest['anomalies'])} ANNOTATION ANOMALIES logged "
              f"-- see manifest.json['anomalies'], needs manual review ***")
    print("=" * 50)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    manifest = load_manifest()

    SUBJECTS = sorted(
        d for d in os.listdir(INPUT_DIR)
        if os.path.isdir(os.path.join(INPUT_DIR, d))
    )

    for subject in SUBJECTS:
        process_subject(subject, manifest)

    print_summary(manifest)
    print(f"\nDone. Output saved in {OUTPUT_DIR}")