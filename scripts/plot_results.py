import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    data = np.load(args.file)
    x, y = data["x"], data["y"]
    u = data["u"][1:-1, 1:-1]
    v = data["v"][1:-1, 1:-1]
    p = data["p"][1:-1, 1:-1]
    speed = np.hypot(u, v)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    contour = axes[0].contourf(x, y, speed.T, 30, cmap="viridis")
    axes[0].streamplot(x, y, u.T, v.T, color="white", density=1.2)
    fig.colorbar(contour, ax=axes[0], label="|velocity|")
    axes[0].set_title("Velocity and streamlines")
    pressure = axes[1].contourf(x, y, p.T, 30, cmap="coolwarm")
    fig.colorbar(pressure, ax=axes[1], label="pressure")
    axes[1].set_title("Pressure")
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    plt.show()


if __name__ == "__main__":
    main()
