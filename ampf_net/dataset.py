from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


CL_DRIVE_SHAPES = {
    "eeg": (4, 2560),
    "ecg": (3, 5120),
    "eda": (4, 1280),
    "gaze": (4, 500),
}
MODALITIES = tuple(CL_DRIVE_SHAPES)


class CLDriveDataset(Dataset):
    """Load aligned CL-Drive signals shaped (samples, channels, time) from an NPZ file."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        self.signals = {}
        with np.load(path, allow_pickle=False) as bundle:
            missing = [key for key in (*MODALITIES, "labels") if key not in bundle.files]
            if missing:
                raise KeyError(f"Missing arrays in {path}: {missing}")
            labels = bundle["labels"]
            if labels.ndim != 1 or labels.size == 0:
                raise ValueError("Expected a nonempty, one-dimensional labels array.")
            if labels.dtype.kind not in "biuf" or not np.isfinite(labels).all():
                raise ValueError("Labels must be finite numbers.")
            self.labels = labels.astype(np.int64, copy=False)
            if not np.array_equal(labels, self.labels) or self.labels.min() < 0:
                raise ValueError("Labels must be nonnegative integers.")

            for name in MODALITIES:
                signal = np.asarray(bundle[name], dtype=np.float32)
                if signal.ndim != 3 or signal.size == 0:
                    raise ValueError(f"Expected {name} shape (samples, channels, time).")
                if len(signal) != len(self.labels):
                    raise ValueError(f"Sample count mismatch between {name} and labels.")
                if not np.isfinite(signal).all():
                    raise ValueError(f"{name} contains NaN or Inf values.")
                self.signals[name] = signal

        self.input_shapes = {name: x.shape[1:] for name, x in self.signals.items()}

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[tuple[np.ndarray, ...], int]:
        signals = tuple(x[index] for x in self.signals.values())
        return signals, int(self.labels[index])
