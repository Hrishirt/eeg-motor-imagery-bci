"""
Synthetic motor imagery EEG dataset generator.

Simulates key neurophysiological signatures:

Left-hand MI  (class 0)
    Contralateral (right hemisphere, C4-area) mu desynchronisation:
    suppressed 8–12 Hz, elevated beta rebound after ~2 s.
    Ipsilateral (C3) shows mild synchronisation.

Right-hand MI  (class 1)
    Mirror of the above: C3-area mu desynchronisation, C4 synchronised.

Channels are assigned laterality based on their index:
    Odd  channels  → right hemisphere (desynchronise for left-hand MI)
    Even channels  → left hemisphere  (desynchronise for right-hand MI)

Usage:
    python generate_synthetic_data.py
    python generate_synthetic_data.py --subjects 5 --trials 144
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)

NPZ_PATH = Path("data/synthetic_mi.npz")


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    f = np.fft.rfftfreq(n)
    f[0] = 1e-6
    spec = np.fft.rfft(w) / np.sqrt(f)
    pink = np.fft.irfft(spec, n=n)
    return (pink / (pink.std() + 1e-8)).astype(np.float32)


def _generate_trial(
    label: int,
    n_channels: int,
    sfreq: float,
    tmin: float,
    tmax: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Synthesise one EEG trial (n_channels, n_times).

    label 0 = left hand  → right-hemisphere channels desync in mu/beta
    label 1 = right hand → left-hemisphere channels desync in mu/beta
    """
    n_times = int((tmax - tmin) * sfreq)
    t = tmin + np.arange(n_times) / sfreq
    data = np.zeros((n_channels, n_times), dtype=np.float32)

    # Cue appears at t=0; motor imagery from t=0 to t=3 s
    mi_start = int(-tmin * sfreq)   # sample index of t=0
    mi_end   = min(int((3.0 - tmin) * sfreq), n_times)

    for ch in range(n_channels):
        # Base: pink noise + alpha oscillation
        sig = _pink_noise(n_times, rng) * 0.6
        phase = rng.uniform(0, 2 * np.pi)
        sig  += 1.2 * np.sin(2 * np.pi * 10.0 * t + phase)   # alpha (10 Hz)
        sig  += 0.4 * np.sin(2 * np.pi * 20.0 * t + phase)   # beta  (20 Hz)

        # Hemisphere laterality
        is_right_hemi = (ch % 2 == 1)
        desync_this_ch = (label == 0 and is_right_hemi) or \
                         (label == 1 and not is_right_hemi)

        if desync_this_ch:
            # ERD: reduce mu/beta amplitude during motor imagery
            erd_mask = np.ones(n_times, dtype=np.float32)
            erd_mask[mi_start:mi_end] = rng.uniform(0.25, 0.50)
            # Beta rebound after MI
            rebound_start = mi_end
            rebound_end   = min(mi_end + int(0.8 * sfreq), n_times)
            erd_mask[rebound_start:rebound_end] = rng.uniform(1.3, 1.8)
            sig *= erd_mask
        else:
            # ERS: mild increase in mu on ipsilateral side
            ers_mask = np.ones(n_times, dtype=np.float32)
            ers_mask[mi_start:mi_end] = rng.uniform(1.0, 1.3)
            sig *= ers_mask

        # Global amplitude jitter per channel
        sig *= rng.uniform(0.8, 1.2)
        data[ch] = sig

    return data


# ---------------------------------------------------------------------------
# SubjectData-compatible structure
# ---------------------------------------------------------------------------

@dataclass
class SubjectData:
    """Mirrors data_loader.SubjectData so it's drop-in compatible."""
    subject:  str
    X_train:  np.ndarray
    y_train:  np.ndarray
    X_test:   np.ndarray
    y_test:   np.ndarray
    sfreq:    float
    ch_names: list[str]


def generate_subject(
    subject_id: str,
    n_trials: int = 144,
    n_channels: int = config.N_CHANNELS,
    sfreq: float = float(config.SFREQ),
    tmin: float = config.EPOCH_TMIN,
    tmax: float = config.EPOCH_TMAX,
    rng: np.random.Generator | None = None,
) -> SubjectData:
    if rng is None:
        rng = np.random.default_rng(config.SEED)

    n_times  = int((tmax - tmin) * sfreq)
    n_left   = n_trials // 2
    n_right  = n_trials - n_left
    ch_names = [f"EEG{i+1:02d}" for i in range(n_channels)]

    X = np.zeros((n_trials, n_channels, n_times), dtype=np.float32)
    y = np.zeros(n_trials, dtype=np.int64)

    for i in range(n_left):
        X[i] = _generate_trial(0, n_channels, sfreq, tmin, tmax, rng)
        y[i] = 0
    for i in range(n_right):
        X[n_left + i] = _generate_trial(1, n_channels, sfreq, tmin, tmax, rng)
        y[n_left + i] = 1

    # Shuffle
    idx = rng.permutation(n_trials)
    X, y = X[idx], y[idx]

    split = int(n_trials * 0.8)
    return SubjectData(
        subject=subject_id,
        X_train=X[:split], y_train=y[:split],
        X_test=X[split:],  y_test=y[split:],
        sfreq=sfreq,
        ch_names=ch_names,
    )


def generate_dataset(
    n_subjects: int = 5,
    n_trials:   int = 144,
    seed:       int = config.SEED,
) -> list[SubjectData]:
    rng = np.random.default_rng(seed)
    logger.info("Generating synthetic MI dataset: %d subjects × %d trials …",
                n_subjects, n_trials)
    subjects = []
    for i in range(n_subjects):
        sid = f"S{i+1:02d}"
        sd  = generate_subject(sid, n_trials=n_trials, rng=rng)
        subjects.append(sd)
        logger.info("  %s: train=%d  test=%d", sid, len(sd.X_train), len(sd.X_test))
    return subjects


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_dataset(subjects: list[SubjectData], path: Path = NPZ_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, object] = {}
    for i, s in enumerate(subjects):
        arrays[f"s{i}_X_train"]  = s.X_train
        arrays[f"s{i}_y_train"]  = s.y_train
        arrays[f"s{i}_X_test"]   = s.X_test
        arrays[f"s{i}_y_test"]   = s.y_test
        arrays[f"s{i}_sfreq"]    = np.array([s.sfreq])
        arrays[f"s{i}_subject"]  = np.array([s.subject])
        arrays[f"s{i}_ch_names"] = np.array(s.ch_names)
    arrays["n_subjects"] = np.array([len(subjects)])
    np.savez_compressed(str(path), **arrays)
    size_mb = path.stat().st_size / 1e6
    logger.info("Saved synthetic dataset -> %s  (%.1f MB)", path, size_mb)


def load_dataset(path: Path = NPZ_PATH) -> list[SubjectData]:
    if not path.exists():
        raise FileNotFoundError(
            f"Synthetic dataset not found at {path}.\n"
            "Run: python generate_synthetic_data.py"
        )
    npz = np.load(str(path), allow_pickle=True)
    n = int(npz["n_subjects"][0])
    subjects = []
    for i in range(n):
        subjects.append(SubjectData(
            subject=str(npz[f"s{i}_subject"][0]),
            X_train=npz[f"s{i}_X_train"],
            y_train=npz[f"s{i}_y_train"],
            X_test=npz[f"s{i}_X_test"],
            y_test=npz[f"s{i}_y_test"],
            sfreq=float(npz[f"s{i}_sfreq"][0]),
            ch_names=list(npz[f"s{i}_ch_names"]),
        ))
    logger.info("Loaded synthetic dataset: %d subjects from %s", n, path)
    return subjects


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic motor imagery dataset.")
    parser.add_argument("--subjects", type=int, default=5,   help="Number of synthetic subjects.")
    parser.add_argument("--trials",   type=int, default=144, help="Trials per subject.")
    parser.add_argument("--out",      default=str(NPZ_PATH), help="Output .npz path.")
    args = parser.parse_args()
    subjects = generate_dataset(n_subjects=args.subjects, n_trials=args.trials)
    save_dataset(subjects, Path(args.out))
