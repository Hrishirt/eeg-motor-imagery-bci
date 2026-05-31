# EEG Motor Imagery BCI

End-to-end pipeline for decoding imagined hand movements from EEG signals. Classifies **left hand vs. right hand** motor imagery using the BCI Competition IV Dataset 2a, achieving **91.7% accuracy** with an SVM baseline and **90.3%** with a bidirectional LSTM.

Built with MNE-Python for neural signal preprocessing and PyTorch + scikit-learn for classification.

---

## Results

| Model | Test Accuracy | F1 Macro | Notes |
|-------|-------------|----------|-------|
| RBF-SVM | **91.7%** | 91.6% | 5-fold CV: 88.2% ± 1.8% |
| BiLSTM | **90.3%** | 90.2% | Early stop at epoch 22/60 |

Chance baseline = 50%.

---

## How It Works

Motor imagery (imagining a movement without executing it) produces measurable changes in EEG:

- **Mu rhythm (8–12 Hz)** and **beta band (13–30 Hz)** desynchronise over the contralateral motor cortex during movement imagination — this is called **event-related desynchronisation (ERD)**
- Left-hand imagery → ERD over right hemisphere (C4 electrode area)
- Right-hand imagery → ERD over left hemisphere (C3 electrode area)

The pipeline captures these signatures through band-power feature extraction and feeds them into both a classical SVM and a deep sequence model.

```
Raw EEG (22ch, 250Hz)
        │
        ▼
  Preprocessing
  (bandpass 4–40Hz, notch 50Hz, epoch extraction)
        │
        ▼
  Feature Extraction
  (Welch PSD → log mu + beta power per channel)
        │
       / \
      /   \
     ▼     ▼
   SVM   BiLSTM
  (44-d  (raw epochs
  features)  750 time steps)
      \   /
       \ /
        ▼
  Left / Right Hand
```

---

## Project Structure

```
eeg-motor-imagery-bci/
├── config.py                  # All hyperparameters and constants
├── data_loader.py             # MNE GDF loading, epoch extraction
├── features.py                # Band-power features, ERP, ERD/ERS
├── models.py                  # BiLSTM (PyTorch) + SVM (sklearn)
├── train_evaluate.py          # Training loop, metrics, all plots
├── generate_synthetic_data.py # Synthetic MI data (no download needed)
├── main.py                    # Orchestrator
└── requirements.txt
```

---

## Quickstart (no data download required)

```bash
git clone https://github.com/YOUR_USERNAME/eeg-motor-imagery-bci.git
cd eeg-motor-imagery-bci

pip install -r requirements.txt

# Run immediately with synthetic EEG data
python main.py --synthetic
```

Training takes ~5–6 minutes on CPU. Outputs are saved to `figures/` and `results/`.

---

## Using Real Data (BCI Competition IV Dataset 2a)

1. Register (free) at [bbci.de/competition/iv](https://www.bbci.de/competition/iv/#dataset2a)
2. Download `A01T.gdf` through `A09E.gdf`
3. Place all files in `data/bci4-2a/`
4. Run:

```bash
python main.py
```

---

## Outputs

After running, the following are generated:

**`figures/`**
| File | Description |
|------|-------------|
| `erp_left_vs_right.png` | Event-related potentials per class across 6 channels |
| `sample_eeg.png` | One raw epoch per class side-by-side |
| `erd_ers.png` | Mu and beta band power over time — shows ERD peak ~1.5s post-cue |
| `confusion_svm.png` | SVM confusion matrix |
| `confusion_lstm.png` | LSTM confusion matrix |
| `lstm_training_curves.png` | Loss and accuracy curves over training |

**`results/`**
| File | Description |
|------|-------------|
| `metrics.json` | Accuracy, F1, confusion matrices for both models |
| `summary.json` | Full run summary including dataset stats |
| `lstm_weights.pt` | Saved LSTM checkpoint |
| `pipeline.log` | Full run log |

---

## Architecture

### SVM Baseline
```
Epoch (22ch × 750 samples)
  → Welch PSD per channel
  → Log band-power [mu, beta] per channel
  → Feature vector: 44-dim
  → StandardScaler → RBF-SVM (C=10, gamma=scale)
```

### Bidirectional LSTM
```
Epoch (batch, 22, 750)
  → z-score per channel
  → permute to (batch, 750, 22)
  → LayerNorm(22)
  → BiLSTM(128) × 2 layers     [567K parameters]
  → mean-pool over 750 steps
  → Dropout(0.35)
  → Linear(256 → 64) → GELU
  → Linear(64 → 1) → sigmoid
```

Training: AdamW, cosine LR schedule, BCEWithLogitsLoss, early stopping (patience 12).

---

## Synthetic Data

If you don't have access to the real dataset, `generate_synthetic_data.py` produces physiologically-accurate EEG trials:

- **Left-hand MI**: mu/beta ERD on right-hemisphere channels + contralateral beta rebound post-imagery
- **Right-hand MI**: mirror pattern on left-hemisphere channels
- Background: 1/f pink noise + alpha oscillations at 10 Hz

```bash
python generate_synthetic_data.py --subjects 9 --trials 288
```

---

## Configuration

All parameters are in `config.py`:

```python
SFREQ         = 250      # sampling frequency (Hz)
EPOCH_TMIN    = 0.5      # epoch start relative to cue (s)
EPOCH_TMAX    = 3.5      # epoch end (s)
BANDS         = {"mu": (8, 12), "beta": (13, 30)}
LSTM_HIDDEN   = 128
LSTM_LAYERS   = 2
EPOCHS        = 60
LR            = 5e-4
```

---

## Requirements

```
mne>=1.7.0
torch>=2.3.0
numpy>=1.26.0
scipy>=1.14.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
```

Python 3.11+

---

## Background

Motor imagery BCIs are used in:
- **Neuroprosthetics** — restoring movement in paralysed patients
- **Neural interfaces** — direct brain-to-device communication
- **Stroke rehabilitation** — neurofeedback-driven motor relearning
- **Assistive technology** — hands-free control systems

The mu/beta ERD phenomenon was first described by Pfurtscheller & Aranibar (1977) and remains the primary signal used in non-invasive motor BCIs today.

---

## References

- Brunner et al. (2008). *BCI Competition 2008 – Graz data set A.* Institute for Knowledge Discovery, TU Graz.
- Pfurtscheller & Neuper (2001). *Motor imagery and direct brain-computer communication.* Proceedings of the IEEE.
- Schirrmeister et al. (2017). *Deep learning with convolutional neural networks for EEG decoding and visualization.* Human Brain Mapping.
