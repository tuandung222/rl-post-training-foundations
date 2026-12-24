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


def explore_then_commit(m: int, total: int = 1000) -> float:
    """Regret trung bình khi thử mỗi prompt m lần rồi chốt, tính chính xác."""
    p = np.array([0.6, 0.4, 0.2])
    k = np.arange(m + 1)
    prob = np.array([[comb(m, i) * q**i * (1 - q) ** (m - i) for i in k] for q in p])
    below = np.cumsum(prob, axis=1) - prob
    choose = np.zeros(3)
    for a in range(3):
        b, c = (i for i in range(3) if i != a)
        win = below[b] * below[c] + prob[b] * prob[c] / 3
        win += (prob[b] * below[c] + below[b] * prob[c]) / 2
        choose[a] = prob[a] @ win
    gap = 0.6 - p
    return m * gap.sum() + (total - 3 * m) * (choose @ gap)


def how_many_tries() -> None:
    ms = np.arange(1, 301)
    regret = np.array([explore_then_commit(int(m)) for m in ms])
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.plot(ms, regret, color=BLUE)
    ax.plot(30, regret[29], "o", color=ORANGE, ms=7)
    ax.text(33, regret[29] - 16, "khoảng 30 lần")
    ax.text(24, 112, "thử quá ít:\nhay chốt nhầm", color=MUTED)
    ax.text(196, 84, "thử quá nhiều:\nmất điểm trong lúc thử", color=MUTED)
    ax.set(xlabel="số lần thử mỗi prompt", ylabel="regret sau 1000 lượt", ylim=(0, 190))
    save(fig, "b1-so-lan-thu")


def play(kind: str, turns: int = 10_000, players: int = 1500) -> np.ndarray:
    rng, p = np.random.default_rng(0), np.array([0.6, 0.4, 0.2])
    count, score, row = np.zeros((players, 3)), np.zeros((players, 3)), np.arange(players)
    regret = np.zeros(turns)
    for t in range(1, turns + 1):
        if t <= 3:
            arm = np.full(players, t - 1)
        else:
            index = score / count
            if kind == "ucb":
                index = index + np.sqrt(2 * np.log(t) / count)
            else:
                index = index + 1e-9 * rng.random((players, 3))
            arm = index.argmax(axis=1)
            if kind == "eps":
                arm = np.where(rng.random(players) < 0.1, rng.integers(0, 3, players), arm)
        count[row, arm] += 1
        score[row, arm] += rng.random(players) < p[arm]
        regret[t - 1] = (0.6 - p[arm]).mean()
    return regret.cumsum()


def three_players() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for kind, name, color in (
        ("greedy", "greedy", ORANGE),
        ("eps", "ε-greedy", AQUA),
        ("ucb", "UCB", BLUE),
    ):
        regret = play(kind)
        print(kind, [round(regret[t - 1], 1) for t in (100, 1000, 10_000)])
        ax.plot(np.arange(1, 10_001, 50), regret[::50], color=color)
        ax.text(10_120, regret[-1], name, va="center")
    ax.set(xlabel="số lượt", ylabel="regret", xlim=(0, 11_600), ylim=(0, 880))
    ax.set_xticks(range(0, 10_001, 2000))
    save(fig, "b1-regret")


def blank(width: float, height: float, xlim: tuple, ylim: tuple):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")
    return fig, ax


def arrow(ax, start, end, color=MUTED, bend=0.0) -> None:
    style = {"arrowstyle": "-|>", "color": color, "lw": 1.6, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", end, start, arrowprops=style | {"connectionstyle": f"arc3,rad={bend}"})


def two_states() -> None:
    fig, ax = blank(6.6, 2.5, (-2.3, 6.6), (-1.25, 1.6))
    for x, name, reward, color in ((0, "Suôn", "1 điểm", BLUE), (4.4, "Kẹt", "0 điểm", ORANGE)):
        ax.add_patch(plt.Circle((x, 0), 0.8, fill=False, ec=color, lw=2.2))
        ax.text(x, 0.16, name, ha="center", va="center", fontsize=11.5)
        ax.text(x, -0.27, reward, ha="center", va="center", color=MUTED, fontsize=9)
    arrow(ax, (0.76, 0.32), (3.64, 0.32), bend=-0.22)
    arrow(ax, (3.64, -0.32), (0.76, -0.32), bend=-0.22)
    arrow(ax, (-0.72, 0.42), (-0.72, -0.42), bend=1.5)
    ax.text(2.2, 0.82, "0.5", ha="center", va="bottom")
    ax.text(2.2, -0.82, "1", ha="center", va="top")
    ax.text(-1.5, 0, "0.5", ha="right", va="center")
    save(fig, "b2-hai-trang-thai")


def four_cells() -> None:
    fig, ax = blank(7.2, 2.3, (-1.75, 4.15), (-0.72, 1.12))
    for i in range(4):
        last = i == 3
        ax.add_patch(
            plt.Rectangle((i, 0), 1, 1, fc="#e9f2fd" if last else "white", ec=MUTED, lw=1.4)
        )
        ax.text(i + 0.1, 0.82, f"ô {i + 1}", color=MUTED, fontsize=9)
    ax.text(3.5, 0.42, "+1 điểm\nkết thúc", ha="center", va="center")
    ax.text(-1.05, 0.42, "+0.5 điểm\nkết thúc", ha="center", va="center")
    arrow(ax, (0.3, 0.42), (-0.5, 0.42), ORANGE)
    ax.text(-0.31, 0.6, "lấy ngay", ha="center", va="center", fontsize=8.5, color=MUTED)
    for x in (1, 2):
        arrow(ax, (x - 0.28, 0.5), (x + 0.28, 0.5), BLUE)
        arrow(ax, (x + 0.28, 0.32), (x - 0.28, 0.32), MUTED)
    arrow(ax, (2.72, 0.42), (3.1, 0.42), BLUE)
    ax.text(1.5, -0.35, "điểm nhận trễ một bước chỉ còn đáng giá 0.9 lần", ha="center", color=MUTED)
    save(fig, "b3-bon-o")


def mc_and_td() -> None:
    rng, steps, alpha = np.random.default_rng(3), 10, 0.1
    mc, td = np.zeros(steps + 1), np.zeros(steps + 1)
    history = []
    for _ in range(400):
        reward = rng.integers(0, 2, steps)
        mc[:-1] += alpha * (reward[::-1].cumsum()[::-1] - mc[:-1])
        for s in range(steps):
            td[s] += alpha * (reward[s] + td[s + 1] - td[s])
        history.append((mc[0], td[0]))
    history = np.array(history)
    print("dao động về sau (MC, TD):", history[200:].std(axis=0).round(2))
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.plot([0, 400], [5, 5], color=MUTED, lw=1.2)
    ax.plot(history[:, 0], color=ORANGE, lw=1.6)
    ax.plot(history[:, 1], color=BLUE, lw=1.8)
    ax.text(406, history[-1, 0], "MC", va="center")
    ax.text(406, history[-1, 1], "TD", va="center")
    ax.set(xlabel="số episode đã chơi", ylabel="giá trị đang đoán", xlim=(0, 430), ylim=(0, 6.6))
    save(fig, "b4-mc-td")


def decision_tree() -> None:
    fig, ax = blank(7.6, 3.2, (-0.9, 8.7), (-2.15, 1.75))
    boxes = (
        (0, 0, "đề bài", "0.575", BLUE),
        (3.6, -0.85, "có lời giải", "0.75", BLUE),
        (3.6, 1.1, "nộp", "0.4", MUTED),
        (7.6, 0.05, "nộp", "0.6", MUTED),
        (7.6, -1.7, "nộp", "0.9", MUTED),
    )
    for x, y, name, value, color in boxes:
        ax.add_patch(plt.Rectangle((x - 0.75, y - 0.4), 1.5, 0.8, fc="white", ec=color, lw=1.8))
        ax.text(x, y + 0.14, name, ha="center", va="center", fontsize=9.5)
        ax.text(x, y - 0.18, value, ha="center", va="center", fontsize=9.5, color=MUTED)
    moves = (
        ((0.8, 0.1), (2.8, 1.05), "nhẩm luôn"),
        ((0.8, -0.1), (2.8, -0.8), "viết từng bước"),
        ((4.4, -0.75), (6.8, 0.0), "nộp luôn"),
        ((4.4, -0.95), (6.8, -1.65), "kiểm tra lại"),
    )
    for start, end, name in moves:
        arrow(ax, start, end)
        mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        up = end[1] > start[1]
        ax.text(
            mid[0] - (0.1 if up else 0.0),
            mid[1] + (0.2 if up else -0.2),
            name,
            ha="right",
            va="bottom" if up else "top",
            fontsize=9,
        )
    save(fig, "b5-cay-quyet-dinh")


if __name__ == "__main__":
    three_answers()
    sample_mean()
    baseline_parabola()
    two_directions()
    penalty_levels()
    importance_estimates()
    how_many_tries()
    three_players()
    two_states()
    four_cells()
    mc_and_td()
    decision_tree()
