"""Plot what the word model hears: one training clip per class, as the board computes it.

Top row: 40 log-mel bands (dB) per 20 ms frame. Bottom row: the 13 MFCCs per frame that
the word model actually reads, normalised with the training set's mean and spread (49 frames x 13 = 637 inputs). Same settings as the board
and project_models.ipynb: fs 16 kHz with the anti-alias filter, win 480, hop 320, nfft 512.

    python tools/plot_word_spectra.py            # writes reports/figures/word_spectra.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from features import features            # noqa: E402
from team_audio import CLASSES, clip_list, get_clip  # noqa: E402

TEAM = 5
CLIP_INDEX = 0          # which of the 24 training clips of each class to show


def main():
    clips = clip_list(TEAM)
    per_class = {}
    for cid, lab in clips:
        per_class.setdefault(lab, []).append(cid)

    # The model normalises every input with the training set's mean and spread (MU_W, SD_W in the
    # notebook); do the same here so all 13 MFCCs are visible, not just MFCC 0 (overall loudness).
    allm = np.array([features(get_clip(TEAM, cid, 16000, antialias=True), 16000, 480, 320, 512, 40, 13)
                     for cid, _ in clips])
    mu, sd = allm.mean(axis=0), allm.std(axis=0) + 1e-6

    fig, axes = plt.subplots(2, len(CLASSES), figsize=(15, 5.6), constrained_layout=True)
    for j, lab in enumerate(CLASSES):
        x = get_clip(TEAM, per_class[lab][CLIP_INDEX], 16000, antialias=True)
        logmel = features(x, 16000, 480, 320, 512, 40, 0)     # (49, 40)
        mfcc = features(x, 16000, 480, 320, 512, 40, 13)      # (49, 13)
        t_end = logmel.shape[0] * 0.02
        im0 = axes[0, j].imshow(logmel.T, origin="lower", aspect="auto", cmap="magma",
                                extent=[0, t_end, 0, 40], vmin=-65, vmax=0)
        axes[0, j].set_title(lab, fontsize=12)
        im1 = axes[1, j].imshow(((mfcc - mu) / sd).T, origin="lower", aspect="auto", cmap="coolwarm",
                                extent=[0, t_end, 0, 13], vmin=-3, vmax=3)
        axes[1, j].set_xlabel("time (s)")
        if j == 0:
            axes[0, j].set_ylabel("log-mel band (low to high)")
            axes[1, j].set_ylabel("MFCC number")
    fig.colorbar(im0, ax=axes[0, :], shrink=0.9, label="dB")
    fig.colorbar(im1, ax=axes[1, :], shrink=0.9, label="MFCC, normalised as the model sees it")
    fig.suptitle(f"Team {TEAM}: what the word model hears (one training clip per class, 16 kHz, "
                 "30 ms frames every 20 ms)", fontsize=12)
    out = os.path.join(ROOT, "reports", "figures", "word_spectra.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out, "| frames per clip:", logmel.shape[0], "| inputs:", mfcc.size)


if __name__ == "__main__":
    main()
