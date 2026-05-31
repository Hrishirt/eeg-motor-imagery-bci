"""
Motor Imagery EEG Classifier — BCI Competition IV Dataset 2a
=============================================================

Usage:
    python main.py --synthetic              # run immediately, no data needed
    python main.py                          # real GDF data (place in data/bci4-2a/)

Real data:
    Download A01T.gdf … A09E.gdf from https://www.bbci.de/competition/iv/#dataset2a
    and place them in data/bci4-2a/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import torch

import config

config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.RESULTS_DIR / "pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def main(synthetic: bool = False) -> None:
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Motor Imagery EEG Classifier%s",
                " [SYNTHETIC]" if synthetic else " [BCI-IV-2a]")
    logger.info("=" * 60)
    logger.info("Device : %s", "cuda" if torch.cuda.is_available() else "cpu")
    logger.info("-" * 60)

    # ── 1. Load data ─────────────────────────────────────────────────────────
    logger.info("Step 1/3: Loading data …")
    if synthetic:
        from generate_synthetic_data import (
            NPZ_PATH, generate_dataset, load_dataset, save_dataset,
        )
        if NPZ_PATH.exists():
            subject_data = load_dataset(NPZ_PATH)
        else:
            logger.info("  Generating synthetic dataset …")
            subject_data = generate_dataset()
            save_dataset(subject_data, NPZ_PATH)
    else:
        from data_loader import load_dataset as load_real
        try:
            subject_data = load_real(config.DATA_DIR)
        except FileNotFoundError as exc:
            logger.error("%s", exc)
            sys.exit(1)

    n_subj = len(subject_data)
    total_train = sum(len(s.X_train) for s in subject_data)
    total_test  = sum(len(s.X_test)  for s in subject_data)
    logger.info("  %d subject(s)  |  %d train trials  |  %d test trials",
                n_subj, total_train, total_test)

    # ── 2. Train & evaluate ──────────────────────────────────────────────────
    logger.info("Step 2/3: Training SVM and LSTM …")
    from train_evaluate import run_pipeline
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = run_pipeline(subject_data, device=device)

    # ── 3. Save summary ──────────────────────────────────────────────────────
    logger.info("Step 3/3: Saving results …")
    summary = {
        "mode":     "synthetic" if synthetic else "real",
        "subjects": [s.subject for s in subject_data],
        "n_train":  total_train,
        "n_test":   total_test,
        "models":   results,
    }
    out = config.RESULTS_DIR / "summary.json"
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)

    elapsed = time.time() - t0
    logger.info("-" * 60)
    logger.info("Done in %.1f minutes.", elapsed / 60)
    logger.info("Figures  -> %s", config.FIGURES_DIR.resolve())
    logger.info("Results  -> %s", config.RESULTS_DIR.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Motor imagery EEG classifier.")
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use synthetic data — no download required.",
    )
    args = parser.parse_args()
    main(synthetic=args.synthetic)
