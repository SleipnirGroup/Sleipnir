#!/usr/bin/env python3

"""
Plots the loss functions in sleipnir/optimization/estimation/robust_loss.hpp and
their pull on the solution, then writes the plot to
docs/build/graphs/robust-loss.svg and shows it unless --noninteractive is
passed.

The SVG is included inline in the docs, so its text and grid use the docs
theme's colors.
"""

import argparse
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Placeholder colors that the docs theme's colors are substituted for. They're
# close to the defaults so the shown plot looks normal.
TEXT = "#000001"
GRID = "#b0b0b1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--noninteractive", action="store_true", help="don't show the plot"
    )
    args = parser.parse_args()

    # r is in units of the loss's scale, so each loss and pull is divided by
    # the scale's appropriate power
    r = np.linspace(0.0, 5.0, 501)
    series = [
        ("least squares", r**2, 2.0 * r),
        (
            "pseudo-Huber",
            2.0 * (np.sqrt(1.0 + r**2) - 1.0),
            2.0 * r / np.sqrt(1.0 + r**2),
        ),
        ("Cauchy", np.log(1.0 + r**2), 2.0 * r / (1.0 + r**2)),
        ("Geman–McClure", r**2 / (1.0 + r**2), 2.0 * r / (1.0 + r**2) ** 2),
    ]

    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "robust-loss",
            "font.size": 14,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": GRID,
            "xtick.color": GRID,
            "ytick.color": GRID,
            "xtick.labelcolor": TEXT,
            "ytick.labelcolor": TEXT,
            "grid.color": GRID,
        }
    )
    fig, (loss_ax, pull_ax) = plt.subplots(
        1, 2, figsize=(9.0, 4.0), layout="constrained"
    )

    for ax, column, ymax, ylabel in (
        (loss_ax, 0, 5.0, "loss / scale²"),
        (pull_ax, 1, 2.5, "pull dρ/dr / scale"),
    ):
        for name, *values in series:
            ax.plot(r, values[column], linewidth=2.0, label=name)

        ax.set_xlim(0.0, 5.0)
        ax.set_ylim(0.0, ymax)
        ax.set_xlabel("r / scale")
        ax.set_ylabel(ylabel)
        ax.grid(linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    fig.legend(
        *loss_ax.get_legend_handles_labels(),
        loc="outside upper center",
        ncol=len(series),
        frameon=False,
    )

    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", transparent=True, metadata={"Date": None})
    svg = buffer.getvalue()

    # The docs include the SVG inline, so drop the XML declaration, doctype,
    # and metadata
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r" <metadata>.*?</metadata>\n", "", svg, flags=re.DOTALL)
    svg = re.sub(r" +$", "", svg, flags=re.MULTILINE)

    # Scale with the page instead of using a fixed size
    svg = re.sub(
        r'<svg ([^>]*?)width="[^"]*" height="[^"]*"',
        r'<svg \1style="width: 100%; height: auto"',
        svg,
        count=1,
    )

    svg = svg.replace(TEXT, "var(--page-foreground-color)")
    svg = svg.replace(GRID, "var(--separator-color)")

    # Inherit the page's font
    svg = re.sub(r" font-family: [^;]*;", "", svg)

    output = Path(__file__).resolve().parent.parent / "build/graphs/robust-loss.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg)

    if not args.noninteractive:
        plt.show()


if __name__ == "__main__":
    main()
