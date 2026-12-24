"""Vẽ các hình trong bài giảng. Chạy: ``uv run python scripts/ve_hinh.py``."""

from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "svg.hashsalt": "rlfound",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
    }
)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def three_answers() -> None:
    z, r = np.log([5.0, 3.0, 2.0]), np.array([0.0, 1.0, 0.0])
    history = []
    for _ in range(26):
        pi = np.exp(z) / np.exp(z).sum()
        history.append(pi)
        z = z + pi * (r - pi @ r)
    history = np.array(history)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    names = (("Sydney", ORANGE, 0.035), ("Canberra", BLUE, 0), ("Melbourne", AQUA, -0.035))
    for i, (name, color, shift) in enumerate(names):
        ax.plot(history[:, i], color=color, marker="o", ms=3.5)
        ax.text(25.5, history[-1, i] + shift, name, va="center")
    ax.set(xlabel="bước huấn luyện", ylabel="xác suất", ylim=(-0.03, 1.02), xlim=(-0.5, 29.5))
    ax.set_xticks(range(0, 26, 5))
    save(fig, "0-ba-dap-an")


def sample_mean() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
    for ax, n in zip(axes, (4, 16, 100), strict=True):
        k = np.arange(n + 1)
        prob = np.array([comb(n, i) * 0.3**i * 0.7 ** (n - i) for i in k])
        ax.bar(k / n, prob, width=0.8 / n, color=BLUE)
        ax.axvline(0.3, color=ORANGE, lw=1.6)
        ax.set(title=f"chấm {n} câu", xlabel="điểm trung bình", xlim=(-0.13, 1.13))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    axes[0].set_ylabel("xác suất")
    fig.tight_layout()
    save(fig, "a1-trung-binh")


def baseline_parabola() -> None:
    pi, s = np.array([0.5, 0.3, 0.2]), np.array([-0.3, 0.7, -0.3])
    r = np.array([10.0, 11.0, 10.0])

    def variance(c):
        x = (r - c) * s
        return pi @ x**2 - (pi @ x) ** 2

    cs = np.linspace(9.4, 12, 200)
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.plot(cs, [variance(c) for c in cs], color=BLUE)
    labels = (
        (10, "trừ 10", 9.95, 0.08, "right"),
        (10.3, "trừ điểm trung bình 10.3", 10.24, 0.018, "right"),
        (10.7, "tốt nhất 10.7", 10.7, 0.035, "center"),
    )
    for c, text, x, y, align in labels:
        ax.plot(c, variance(c), "o", color=ORANGE, ms=7)
        ax.text(x, y, text, ha=align, va="center")
    ax.set(xlabel="mức trừ c", ylabel="phương sai", ylim=(-0.015, 0.4), xlim=(9.4, 12))
    save(fig, "a3-parabol")


def two_directions() -> None:
    panels = (
        ("Thầy", [0.49, 0.01, 0.01, 0.49], MUTED),
        ("Trò A: KL(thầy‖trò) chọn", [0.25] * 4, BLUE),
        ("Trò B: KL(trò‖thầy) chọn", [0.97, 0.01, 0.01, 0.01], ORANGE),
    )
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.7), sharey=True)
    for ax, (title, prob, color) in zip(axes, panels, strict=True):
        ax.bar(range(1, 5), prob, width=0.62, color=color)
        for x, p in enumerate(prob, 1):
            ax.text(x, p + 0.02, f"{p:.2f}", ha="center", fontsize=9)
        ax.set(title=title, xlabel="kiểu trả lời", ylim=(0, 1.1))
        ax.set_xticks(range(1, 5))
    axes[0].set_ylabel("xác suất")
    fig.tight_layout()
    save(fig, "a4-hai-chieu")


def penalty_levels() -> None:
    p = np.linspace(0.03, 0.9999, 600)
    kl = p * np.log(p / 0.3) + (1 - p) * np.log((1 - p) / 0.7)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for beta, color in ((0.2, AQUA), (0.5, ORANGE), (1.0, BLUE)):
        value = p - beta * kl
        ax.plot(p, value, color=color)
        ax.plot(p[value.argmax()], value.max(), "o", color=color, ms=7)
        ax.text(1.015, value[-1], f"β = {beta:g}", va="center")
    ax.axvline(0.3, color=MUTED, lw=1, ls=":")
    ax.text(0.29, 0.86, "bản gốc", ha="right", color=MUTED)
    ax.set(
        xlabel="xác suất của Canberra", ylabel="F = điểm − β·KL", xlim=(0, 1.13), ylim=(-0.3, 0.95)
    )
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    save(fig, "a5-muc-phat")


def importance_estimates() -> None:
    n, new = 100, 0.6
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9))
    for ax, old, title in zip(
        axes, (0.3, 0.01), ("mô hình cũ đúng 30%", "mô hình cũ đúng 1%"), strict=True
    ):
        k = np.arange(n + 1)
        prob = np.array([comb(n, i) * old**i * (1 - old) ** (n - i) for i in k])
        ax.bar(k / n * new / old, prob, width=0.8 * new / old / n, color=BLUE)
        ax.axvline(new, color=ORANGE, lw=1.6)
        ax.set(title=title, xlabel="kết quả ước lượng", xlim=(-0.35, 3.35))
    axes[0].set_ylabel("xác suất")
    fig.tight_layout()
    save(fig, "a6-uoc-luong")


if __name__ == "__main__":
    three_answers()
    sample_mean()
    baseline_parabola()
    two_directions()
    penalty_levels()
    importance_estimates()
