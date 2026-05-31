"""
GDF data loader for BCI Competition IV Dataset 2a.

Dataset structure expected at data/bci4-2a/:
    A01T.gdf   (training, subject 1)
    A01E.gdf   (evaluation, subject 1)
    A01T.mat   (labels for training — optional if annotations in GDF)
    ...
    A09T.gdf / A09E.gdf

Event codes in the GDF files:
    769  → left-hand motor imagery   (class 0)
    770  → right-hand motor imagery  (class 1)
    771  → feet
    772  → tongue

We keep only 769 and 770 (left vs right hand).

Download (free registration required):
    https://www.bbci.de/competition/iv/#dataset2a

Each Epochs object is returned with shape (n_trials, n_channels, n_times).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np

import config

mne.set_log_level("WARNING")
logger = logging.getLogger(__name__)

# Map GDF event id → integer class label
EVENT_ID = {config.CLASS_LEFT: 0, config.CLASS_RIGHT: 1}


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class SubjectData:
    subject: str
    X_train: np.ndarray   # (n_trials, n_channels, n_times)  float32
    y_train: np.ndarray   # (n_trials,)  int64
    X_test:  np.ndarray
    y_test:  np.ndarray
    sfreq:   float
    ch_names: list[str]


# ---------------------------------------------------------------------------
# Core loading
# ---------------------------------------------------------------------------

def _load_gdf(path: Path) -> mne.io.Raw:
    """Read a GDF file, keep only EEG channels, bandpass 4–40 Hz."""
    raw = mne.io.read_raw_gdf(str(path), preload=True, verbose=False)

    # Keep only non-EOG channels (first 22 in Dataset 2a)
    eeg_chs = [ch for ch in raw.ch_names
               if not any(x in ch.upper() for x in ("EOG", "EMG", "STATUS"))]
    eeg_chs = eeg_chs[:config.N_CHANNELS]
    raw.pick_channels(eeg_chs)
    raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})

    # Preprocessing
    raw.filter(4.0, 40.0, fir_design="firwin", verbose=False)
    raw.notch_filter([50.0], verbose=False)

    if abs(raw.info["sfreq"] - config.SFREQ) > 1:
        raw.resample(config.SFREQ, verbose=False)

    return raw


def _epoch_raw(raw: mne.io.Raw) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Extract left/right hand epochs from a Raw object.
    Returns (X, y) or None if no matching events found.
    """
    events, _ = mne.events_from_annotations(raw, verbose=False)

    # Keep only left-hand (769) and right-hand (770) events
    mask = np.isin(events[:, 2], list(EVENT_ID.keys()))
    events = events[mask]
    if len(events) == 0:
        return None

    event_id_mne = {str(k): k for k in EVENT_ID}
    epochs = mne.Epochs(
        raw, events,
        event_id={str(k): k for k in EVENT_ID},
        tmin=config.EPOCH_TMIN,
        tmax=config.EPOCH_TMAX,
        baseline=config.BASELINE,
        preload=True,
        verbose=False,
        on_missing="ignore",
    )
    epochs.drop_bad(verbose=False)

    X = epochs.get_data().astype(np.float32)   # (n_trials, n_ch, n_times)
    y = np.array([EVENT_ID[e] for e in epochs.events[:, 2]], dtype=np.int64)
    return X, y


def load_subject(
    subject: str,
    data_dir: Path = config.DATA_DIR,
) -> SubjectData | None:
    """Load training + evaluation GDF files for one subject."""
    train_path = data_dir / f"{subject}T.gdf"
    eval_path  = data_dir / f"{subject}E.gdf"

    if not train_path.exists():
        logger.warning("Missing %s — skipping subject %s.", train_path, subject)
        return None

    logger.info("Loading %s …", subject)
    raw_train = _load_gdf(train_path)
    result_train = _epoch_raw(raw_train)
    if result_train is None:
        logger.warning("No valid epochs in %s.", train_path)
        return None
    X_train, y_train = result_train

    if eval_path.exists():
        raw_eval = _load_gdf(eval_path)
        result_eval = _epoch_raw(raw_eval)
        if result_eval is not None:
            X_test, y_test = result_eval
        else:
            X_test = np.empty((0, *X_train.shape[1:]), dtype=np.float32)
            y_test = np.empty(0, dtype=np.int64)
    else:
        # No evaluation file: split training data 80/20
        n = len(X_train)
        split = int(n * 0.8)
        X_test,  y_test  = X_train[split:], y_train[split:]
        X_train, y_train = X_train[:split], y_train[:split]

    logger.info(
        "  %s → train %d trials, test %d trials  (left=%d, right=%d)",
        subject,
        len(X_train), len(X_test),
        (y_train == 0).sum() + (y_test == 0).sum(),
        (y_train == 1).sum() + (y_test == 1).sum(),
    )
    return SubjectData(
        subject=subject,
        X_train=X_train, y_train=y_train,
        X_test=X_test,   y_test=y_test,
        sfreq=raw_train.info["sfreq"],
        ch_names=raw_train.ch_names,
    )


def load_dataset(
    data_dir: Path = config.DATA_DIR,
    subjects: list[str] | None = None,
) -> list[SubjectData]:
    """Load all (or specified) subjects and return a list of SubjectData."""
    subjects = subjects or config.SUBJECTS
    results = []
    for subj in subjects:
        sd = load_subject(subj, data_dir)
        if sd is not None:
            results.append(sd)
    if not results:
        raise FileNotFoundError(
            f"No GDF files found in {data_dir}.\n"
            "  Download from https://www.bbci.de/competition/iv/#dataset2a\n"
            "  or run: python main.py --synthetic"
        )
    return results


# ---------------------------------------------------------------------------
# Pool subjects into one flat array (cross-subject training)
# ---------------------------------------------------------------------------

def pool_subjects(
    subject_data: list[SubjectData],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate all subjects → (X_train, y_train, X_test, y_test)."""
    X_tr = np.concatenate([s.X_train for s in subject_data])
    y_tr = np.concatenate([s.y_train for s in subject_data])
    X_te = np.concatenate([s.X_test  for s in subject_data])
    y_te = np.concatenate([s.y_test  for s in subject_data])
    return X_tr, y_tr, X_te, y_te
