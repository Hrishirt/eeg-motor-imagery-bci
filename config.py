from pathlib import Path

DATA_DIR    = Path("data/bci4-2a")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

# BCI Competition IV Dataset 2a
SFREQ           = 250          # Hz
N_CHANNELS      = 22           # EEG channels (excluding EOG)
EPOCH_TMIN      = 0.5          # seconds after cue onset
EPOCH_TMAX      = 3.5          # seconds after cue onset  (3 s window)
BASELINE        = (None, 0)    # baseline correction window

# Classes (GDF event codes)
CLASS_LEFT  = 769              # imagined left-hand movement
CLASS_RIGHT = 770              # imagined right-hand movement
CLASS_NAMES = ["Left Hand", "Right Hand"]

# Frequency bands (Hz)
BANDS = {
    "mu":   (8.0,  12.0),
    "beta": (13.0, 30.0),
}

# All 9 subjects; override to run a subset
SUBJECTS = ["A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09"]

# CSP
N_CSP_COMPONENTS = 6

# Training (LSTM)
BATCH_SIZE   = 32
EPOCHS       = 60
LR           = 5e-4
WEIGHT_DECAY = 1e-4
SEED         = 42
TEST_SPLIT   = 0.2
VAL_SPLIT    = 0.15

# LSTM architecture
LSTM_HIDDEN  = 128
LSTM_LAYERS  = 2
LSTM_DROPOUT = 0.35
