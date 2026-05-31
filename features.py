"""
Feature extraction for motor imagery classification.

Two feature representations:

1. Band-power features  (for SVM)
   ─────────────────────────────
   Per epoch, per channel: log-band-power in mu (8–12 Hz) and beta (13–30 Hz)
   via Welch PSD.  Output shape: (n_trials, n_channels × n_bands)

2. CSP-transformed sequences  (also for SVM, optionally)
   ──────────────────────────────────────────────────────
   Common Spatial Patterns (CSP) finds spatial filters that maximise variance
   ratio between classes.  sklearn's CSP is used here; it returns a compact
   projection already.

3. Raw normalised epochs  (for LSTM)
   ──────────────────────────────────
   z-score per channel; shape (n_trials, n_channels, n_times) — fed directly
   to the LSTM.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config


# ---------------------------------------------------------------------------
# Band-power helpers
# ---------------------------------------------------------------------------

def _band_power(psd: np.ndarray, freqs: np.ndarray, fmin: float, fmax: float) -> float:
    idx = (freqs >= fmin) & (freqs <= fmax)
    return float(np.trapz(psd[idx], freqs[idx])) if idx.sum() >= 2 else 0.0


def log_band_power_epoch(
    epoch: np.ndarray,   # (n_channels, n_times)
    sfreq: float,
    nperseg: int = 128,
) -> np.ndarray:
    """
    Return log-band-power features for one epoch.
    Shape: (n_channels × n_bands,)  where n_bands = len(config.BANDS)
    """
    n_ch = epoch.shape[0]
    band_names = list(config.BANDS.keys())
    n_bands = len(band_names)
    feats = np.zeros((n_ch, n_bands), dtype=np.float32)

    for ch in range(n_ch):
        freqs, psd = welch(epoch[ch], fs=sfreq,
                           nperseg=min(nperseg, epoch.shape[1]),
                           window="hann")
        for bi, band in enumerate(band_names):
            fmin, fmax = config.BANDS[band]
            feats[ch, bi] = _band_power(psd, freqs, fmin, fmax)

    return np.log1p(feats).flatten()


def build_band_power_matrix(
    X: np.ndarray,   # (n_trials, n_channels, n_times)
    sfreq: float,
) -> np.ndarray:
    """
    Compute log-band-power features for a full dataset.
    Returns (n_trials, n_channels × n_bands).
    """
    return np.stack([log_band_power_epoch(X[i], sfreq) for i in range(len(X))])


# ---------------------------------------------------------------------------
# Normalise raw sequences for LSTM
# ---------------------------------------------------------------------------

def normalise_epochs(X: np.ndarray) -> np.ndarray:
    """Channel-wise z-score per trial.  Returns float32 array same shape."""
    mu    = X.mean(axis=-1, keepdims=True)
    sigma = X.std(axis=-1,  keepdims=True) + 1e-8
    return ((X - mu) / sigma).astype(np.float32)


# ---------------------------------------------------------------------------
# ERP computation (for plotting)
# ---------------------------------------------------------------------------

def compute_erp(
    X: np.ndarray,   # (n_trials, n_channels, n_times)
    y: np.ndarray,
    sfreq: float,
    tmin: float = config.EPOCH_TMIN,
) -> dict:
    """
    Return per-class mean ERP and time axis.

    Returns
    -------
    {
      "times": np.ndarray,               # (n_times,)
      "erp": {0: (n_ch, n_t), 1: (n_ch, n_t)},
      "sem": {0: (n_ch, n_t), 1: (n_ch, n_t)},
      "ch_names": list[str] | None,
    }
    """
    n_times = X.shape[-1]
    times = tmin + np.arange(n_times) / sfreq

    erp, sem = {}, {}
    for cls in (0, 1):
        mask = y == cls
        trials = X[mask]                          # (k, n_ch, n_t)
        erp[cls] = trials.mean(axis=0)            # (n_ch, n_t)
        sem[cls] = trials.std(axis=0) / np.sqrt(max(mask.sum(), 1))
    return {"times": times, "erp": erp, "sem": sem}


# ---------------------------------------------------------------------------
# Mu/beta power over time (event-related desynchronisation proxy)
# ---------------------------------------------------------------------------

def band_power_over_time(
    X: np.ndarray,   # (n_trials, n_channels, n_times)
    y: np.ndarray,
    sfreq: float,
    band: str = "mu",
    window_ms: int = 500,
) -> dict:
    """
    Compute sliding-window band power over the epoch for each class.

    Returns dict with "times", "power" {0: (n_t',), 1: (n_t',)}.
    """
    fmin, fmax = config.BANDS[band]
    win = int(window_ms * sfreq / 1000)
    step = win // 4
    n_t = X.shape[-1]
    centres = []
    powers: dict[int, list[float]] = {0: [], 1: []}

    for start in range(0, n_t - win + 1, step):
        centres.append((start + win / 2) / sfreq + config.EPOCH_TMIN)
        for cls in (0, 1):
            seg = X[y == cls, :, start:start + win]  # (k, ch, win)
            ch_pows = []
            for ch in range(seg.shape[1]):
                freqs, psd = welch(seg[:, ch, :].mean(axis=0),
                                   fs=sfreq, nperseg=min(win, 64))
                ch_pows.append(_band_power(psd, freqs, fmin, fmax))
            powers[cls].append(np.mean(ch_pows))

    times = np.array(centres)
    return {
        "times": times,
        "power": {cls: np.array(v) for cls, v in powers.items()},
        "band": band,
    }
