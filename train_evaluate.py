"""
Training, evaluation, and plotting for motor imagery classification.

Covers:
  - SVM: fit on band-power features, evaluate on test set
  - LSTM: full training loop with early stopping, evaluate on test set
  - Plots: ERP per class, sample EEG segment, confusion matrices, training curves
  - Metrics: accuracy, F1, per-class breakdown
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from torch.utils.data import DataLoader, TensorDataset

import config
from data_loader import pool_subjects
from features import (
    band_power_over_time,
    build_band_power_matrix,
    compute_erp,
    normalise_epochs,
)
from models import MotorImageryLSTM, build_svm, count_parameters

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SVM pipeline
# ---------------------------------------------------------------------------

def run_svm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    sfreq:   float,
) -> dict:
    """Extract band-power features, fit SVM, return metrics dict."""
    logger.info("  Extracting band-power features …")
    F_train = build_band_power_matrix(X_train, sfreq)
    F_test  = build_band_power_matrix(X_test,  sfreq)

    svm = build_svm()
    logger.info("  Fitting SVM (n_train=%d) …", len(F_train))
    svm.fit(F_train, y_train)

    y_pred = svm.predict(F_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="macro")
    cm   = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=config.CLASS_NAMES, output_dict=True)

    # 5-fold CV on training data
    cv_scores = cross_val_score(svm, F_train, y_train, cv=5, scoring="accuracy")

    logger.info("  SVM test acc=%.3f  F1=%.3f  CV=%.3f±%.3f",
                acc, f1, cv_scores.mean(), cv_scores.std())
    return {
        "accuracy":    round(float(acc),  4),
        "f1_macro":    round(float(f1),   4),
        "cv_mean":     round(float(cv_scores.mean()), 4),
        "cv_std":      round(float(cv_scores.std()),  4),
        "confusion_matrix": cm.tolist(),
        "report":      report,
        "model_obj":   svm,
    }


# ---------------------------------------------------------------------------
# LSTM training
# ---------------------------------------------------------------------------

def _make_loaders(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
) -> tuple[DataLoader, DataLoader]:
    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long(),
    )
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float()
        opt.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(xb)
    return total / len(loader.dataset)


@torch.no_grad()
def _eval_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device).float()
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * len(xb)
        correct += (logits.sigmoid().round().long() == yb.long()).sum().item()
        n += len(xb)
    return total_loss / n, correct / n


def run_lstm(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test:  np.ndarray, y_test:  np.ndarray,
    device: torch.device,
) -> dict:
    """Normalise epochs, train LSTM, return metrics dict + history."""
    torch.manual_seed(config.SEED)
    X_tr = normalise_epochs(X_train)
    X_te = normalise_epochs(X_test)

    n_channels = X_tr.shape[1]
    model = MotorImageryLSTM(n_channels=n_channels).to(device)
    logger.info("  LSTM: %d params", count_parameters(model))

    train_loader, test_loader = _make_loaders(X_tr, y_train, X_te, y_test)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(),
                             lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=config.EPOCHS, eta_min=1e-5)

    history: dict[str, list[float]] = {
        "train_loss": [], "test_loss": [], "test_acc": []}
    best_acc, best_state = 0.0, None
    patience, patience_cnt = 12, 0

    for epoch in range(1, config.EPOCHS + 1):
        tr_loss = _train_epoch(model, train_loader, opt, criterion, device)
        te_loss, te_acc = _eval_loader(model, test_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)

        if te_acc > best_acc:
            best_acc = te_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                logger.info("  Early stop at epoch %d (best acc=%.3f)", epoch, best_acc)
                break

        if epoch % 10 == 0 or epoch == 1:
            logger.info("  epoch %3d  train=%.4f  test=%.4f  acc=%.3f",
                        epoch, tr_loss, te_loss, te_acc)

    if best_state:
        model.load_state_dict(best_state)

    # Final predictions
    model.eval()
    all_probs, all_preds, all_true = [], [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            logits = model(xb.to(device))
            probs  = logits.sigmoid().cpu().numpy()
            preds  = (probs >= 0.5).astype(int)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_true.extend(yb.numpy().tolist())

    all_true  = np.array(all_true)
    all_preds = np.array(all_preds)
    acc  = accuracy_score(all_true, all_preds)
    f1   = f1_score(all_true, all_preds, average="macro")
    cm   = confusion_matrix(all_true, all_preds)
    report = classification_report(all_true, all_preds,
                                   target_names=config.CLASS_NAMES, output_dict=True)

    logger.info("  LSTM best_acc=%.3f  F1=%.3f", acc, f1)
    return {
        "accuracy":   round(float(acc), 4),
        "f1_macro":   round(float(f1),  4),
        "confusion_matrix": cm.tolist(),
        "report":     report,
        "history":    history,
        "model_obj":  model,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_erp(
    erp_data: dict,
    out_dir: Path = config.FIGURES_DIR,
    n_ch_show: int = 6,
    ch_names: Optional[list[str]] = None,
) -> None:
    """Plot ERP (mean ± SEM) for left vs right hand, first n_ch_show channels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    times = erp_data["times"]
    colors = {0: "steelblue", 1: "coral"}

    fig, axes = plt.subplots(n_ch_show, 1, figsize=(10, 9), sharex=True)
    fig.suptitle("Event-Related Potentials — Left vs Right Hand MI", fontsize=12)

    for ci, ax in enumerate(axes):
        label = ch_names[ci] if ch_names and ci < len(ch_names) else f"CH{ci+1}"
        for cls in (0, 1):
            mu  = erp_data["erp"][cls][ci]
            sem = erp_data["sem"][cls][ci]
            ax.plot(times, mu, color=colors[cls],
                    lw=1.5, label=config.CLASS_NAMES[cls])
            ax.fill_between(times, mu - sem, mu + sem,
                            color=colors[cls], alpha=0.15)
        ax.axvline(0, color="k", lw=0.8, linestyle="--")
        ax.set_ylabel(label, fontsize=7)
        ax.tick_params(labelsize=7)
        if ci == 0:
            ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("Time (s)", fontsize=9)
    plt.tight_layout()
    path = out_dir / "erp_left_vs_right.png"
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved %s", path)


def plot_sample_eeg(
    X: np.ndarray,   # (n_trials, n_channels, n_times)
    y: np.ndarray,
    sfreq: float,
    out_dir: Path = config.FIGURES_DIR,
    n_ch_show: int = 6,
    ch_names: Optional[list[str]] = None,
) -> None:
    """Plot one sample trial per class."""
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {0: "steelblue", 1: "coral"}
    tmin = config.EPOCH_TMIN
    n_times = X.shape[-1]
    times = tmin + np.arange(n_times) / sfreq

    fig, axes = plt.subplots(n_ch_show, 2, figsize=(12, 8), sharex=True)
    fig.suptitle("Sample EEG Epoch — Motor Imagery", fontsize=12)

    for cls_idx, cls in enumerate((0, 1)):
        trial_idx = np.where(y == cls)[0][0]
        trial = X[trial_idx]
        for ci, ax in enumerate(axes[:, cls_idx]):
            label = ch_names[ci] if ch_names and ci < len(ch_names) else f"CH{ci+1}"
            ax.plot(times, trial[ci], color=colors[cls], lw=0.8)
            ax.set_ylabel(label, fontsize=7)
            ax.tick_params(labelsize=7)
        axes[0, cls_idx].set_title(config.CLASS_NAMES[cls], fontsize=10)
        axes[-1, cls_idx].set_xlabel("Time (s)", fontsize=9)

    plt.tight_layout()
    path = out_dir / "sample_eeg.png"
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved %s", path)


def plot_band_power_time(
    X: np.ndarray, y: np.ndarray, sfreq: float,
    out_dir: Path = config.FIGURES_DIR,
) -> None:
    """Plot mu and beta ERD/ERS over time for left vs right."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {0: "steelblue", 1: "coral"}

    for bi, band in enumerate(["mu", "beta"]):
        ax = axes[bi]
        bdata = band_power_over_time(X, y, sfreq, band=band)
        for cls in (0, 1):
            ax.plot(bdata["times"], bdata["power"][cls],
                    color=colors[cls], lw=2,
                    label=config.CLASS_NAMES[cls])
        ax.axvline(0, color="k", lw=0.8, linestyle="--", label="Cue onset")
        ax.set_title(f"{band.capitalize()} Band Power Over Time", fontsize=10)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mean Power")
        ax.legend(fontsize=8)

    plt.suptitle("Event-Related (De)synchronisation — Mu & Beta Bands", fontsize=11)
    plt.tight_layout()
    path = out_dir / "erd_ers.png"
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved %s", path)


def plot_confusion_matrix(
    cm: np.ndarray, model_name: str,
    out_dir: Path = config.FIGURES_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(config.CLASS_NAMES); ax.set_yticklabels(config.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=10)
    plt.colorbar(im, ax=ax)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = out_dir / f"confusion_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(path, dpi=120); plt.close()
    logger.info("Saved %s", path)


def plot_training_curves(
    history: dict,
    out_dir: Path = config.FIGURES_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], label="Train loss")
    axes[0].plot(ep, history["test_loss"],  label="Test loss")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8)
    axes[1].plot(ep, history["test_acc"], color="coral")
    axes[1].set_title("Test Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    plt.suptitle("LSTM Training Curves", fontsize=11)
    plt.tight_layout()
    path = out_dir / "lstm_training_curves.png"
    plt.savefig(path, dpi=120); plt.close()
    logger.info("Saved %s", path)


def print_results_table(results: dict[str, dict]) -> None:
    header = f"{'Model':<20} {'Accuracy':>10} {'F1 (macro)':>12} {'CV Acc':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for name, m in results.items():
        cv = f"{m.get('cv_mean', 0):.4f}±{m.get('cv_std', 0):.4f}" \
             if "cv_mean" in m else "   N/A   "
        print(f"{name:<20} {m['accuracy']:>10.4f} {m['f1_macro']:>12.4f} {cv:>10}")
    print("=" * len(header) + "\n")


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    subject_data: list,
    device: Optional[torch.device] = None,
    save_results: bool = True,
) -> dict[str, dict]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = pool_subjects(subject_data)
    sfreq    = subject_data[0].sfreq
    ch_names = subject_data[0].ch_names

    logger.info("Pooled dataset: train=%d  test=%d", len(X_train), len(X_test))

    # ── Plots that don't require training ────────────────────────────────────
    logger.info("Generating ERP and sample EEG plots …")
    erp_data = compute_erp(X_train, y_train, sfreq)
    plot_erp(erp_data, ch_names=ch_names)
    plot_sample_eeg(X_train, y_train, sfreq, ch_names=ch_names)
    plot_band_power_time(X_train, y_train, sfreq)

    all_results: dict[str, dict] = {}

    # ── SVM ──────────────────────────────────────────────────────────────────
    logger.info("Training SVM …")
    svm_results = run_svm(X_train, y_train, X_test, y_test, sfreq)
    all_results["SVM"] = {k: v for k, v in svm_results.items() if k != "model_obj"}
    plot_confusion_matrix(np.array(svm_results["confusion_matrix"]), "SVM")

    # ── LSTM ─────────────────────────────────────────────────────────────────
    logger.info("Training LSTM …")
    lstm_results = run_lstm(X_train, y_train, X_test, y_test, device)
    all_results["LSTM"] = {k: v for k, v in lstm_results.items()
                           if k not in ("model_obj", "history")}
    plot_confusion_matrix(np.array(lstm_results["confusion_matrix"]), "LSTM")
    plot_training_curves(lstm_results["history"])

    # Save LSTM weights
    torch.save(lstm_results["model_obj"].state_dict(),
               config.RESULTS_DIR / "lstm_weights.pt")

    print_results_table(all_results)

    if save_results:
        with open(config.RESULTS_DIR / "metrics.json", "w") as fh:
            json.dump(all_results, fh, indent=2)

    return all_results
