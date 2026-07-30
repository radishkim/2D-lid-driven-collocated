"""Plot saved lid-driven cavity simulation results.

This script reads the NumPy archive produced by ``run_cfd.py`` and plots
velocity magnitude with streamlines together with vorticity contours.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Plot velocity, streamlines, and vorticity from saved CFD data."
    )
    parser.add_argument("file", type=Path, help="Path to a saved .npz solution file")
    args = parser.parse_args()

    # Load saved field data from a compressed NumPy archive.
    data = np.load(args.file)
    x, y = data["x"], data["y"]

    # Remove ghost cells from the saved fields before plotting.
    u = data["u"][1:-1, 1:-1]
    v = data["v"][1:-1, 1:-1]
    p = data["p"][1:-1, 1:-1]

    # Velocity magnitude for contour shading.
    speed = np.hypot(u, v)

    # Compute z-component vorticity from the in-plane velocity field.
    # We use central differences on the physical cells.
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dv_dx = np.gradient(v, x, y, edge_order=2)[0]
    du_dy = np.gradient(u, x, y, edge_order=2)[1]
    vorticity = dv_dx - du_dy

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    contour = axes[0].contourf(x, y, speed.T, 30, cmap="viridis")
    axes[0].streamplot(x, y, u.T, v.T, color="white", density=1.2, linewidth=0.8)
    fig.colorbar(contour, ax=axes[0], label="|velocity|")
    axes[0].set_title("Velocity magnitude and streamlines")
    axes[0].set_aspect("equal")

    levels = np.linspace(np.min(vorticity), np.max(vorticity), 20)
    vort_contour = axes[1].contour(x, y, vorticity.T, levels=levels, cmap="coolwarm", linewidths=0.8)
    axes[1].clabel(vort_contour, inline=True, fontsize=8, fmt="%.2e")
    axes[1].set_title("Vorticity contours")
    fig.colorbar(vort_contour, ax=axes[1], label="vorticity")
    axes[1].set_aspect("equal")
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    plt.show()


if __name__ == "__main__":
    main()
