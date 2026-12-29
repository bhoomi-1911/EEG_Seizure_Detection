"""Read a labelled EEG Lab Streaming Layer stream from EEG Studio."""
import numpy as np


def discover_eeg(timeout=2):
    from pylsl import resolve_streams, StreamInlet
    candidates = [s for s in resolve_streams(wait_time=timeout)
                  if s.type().strip().lower() == "eeg" and s.channel_count() >= 8]
    found = []
    for s in candidates:
        inlet = StreamInlet(s)
        try:
            found.append(inlet.info(timeout=3))  # Full channel metadata.
        finally:
            inlet.close_stream()
    return found


def channel_labels(info):
    count = info.channel_count()
    labels = []
    node = info.desc().child("channels").child("channel")
    for i in range(count):
        label = node.child_value("label") if not node.empty() else ""
        labels.append(label.strip() or f"Channel {i + 1}")
        node = node.next_sibling()
    return labels


class EEGStream:
    def __init__(self, info, indices):
        from pylsl import StreamInlet
        self.fs = float(info.nominal_srate())
        if self.fs < 125:
            raise ValueError("EEG stream needs at least 125 Hz for this preprocessing")
        self.labels = channel_labels(info)
        self.indices = tuple(indices)
        if (len(self.indices) != 8 or len(set(self.indices)) != 8 or
                any(i < 0 or i >= len(self.labels) for i in self.indices)):
            raise ValueError("Map eight different EEG channels")
        self.inlet = StreamInlet(info, max_buflen=60)
        self.inlet.open_stream(timeout=5)

    def pull(self):
        samples, stamps = self.inlet.pull_chunk(timeout=0, max_samples=4096)
        if not stamps:
            return np.empty((8, 0), dtype=np.float32), []
        data = np.asarray(samples, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != len(self.labels):
            raise ValueError("LSL stream channel count changed")
        return data[:, self.indices].T, stamps

    def close(self):
        self.inlet.close_stream()
