"""Vẽ các hình trong bài giảng. Chạy: ``uv run python scripts/ve_hinh.py``."""

import sys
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


def reinforce(rng, reward, steps, use_baseline=False, eta=1.0, batch=4) -> np.ndarray:
    """Một lần chạy REINFORCE từ mẫu, trả về xác suất Canberra sau từng bước."""
    z, baseline, history = np.log([5.0, 3.0, 2.0]), None, []
    for _ in range(steps + 1):
        pi = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        history.append(pi[1])
        a = rng.choice(3, size=batch, p=pi)
        mean = reward[a].mean()
        if use_baseline and baseline is None:
            baseline = mean
            continue
        weight = reward[a] - (baseline if use_baseline else 0)
        z = z + eta * (weight[:, None] * (np.eye(3)[a] - pi)).mean(axis=0)
        if use_baseline:
            baseline = 0.9 * baseline + 0.1 * mean
    return np.array(history)


def reinforce_runs() -> None:
    rng, reward = np.random.default_rng(1), np.array([0.0, 1.0, 0.0])
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for i in range(15):
        label = "từ bốn mẫu mỗi bước" if i == 0 else None
        ax.plot(reinforce(rng, reward, 50), color=BLUE, lw=1, alpha=0.55, label=label)
    z, exact = np.log([5.0, 3.0, 2.0]), []
    for _ in range(51):
        pi = np.exp(z) / np.exp(z).sum()
        exact.append(pi[1])
        z = z + pi * (reward - pi @ reward)
    ax.plot(exact, color=ORANGE, lw=2.6, label="đạo hàm chính xác")
    ax.set(xlabel="bước huấn luyện", ylabel="xác suất Canberra", ylim=(0, 1.02), xlim=(0, 50))
    ax.legend(frameon=False, loc="lower right")
    save(fig, "c1-mau")


def with_and_without_baseline() -> None:
    reward = np.array([10.0, 11.0, 10.0])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, use, title in zip(
        axes, (False, True), ("không trừ gì", "trừ điểm trung bình các bước trước"), strict=True
    ):
        rng = np.random.default_rng(2)
        runs = [reinforce(rng, reward, 60, use) for _ in range(20)]
        print(title, "số lần học đúng:", sum(r[-1] > 0.9 for r in runs), "/ 20")
        for run in runs:
            ax.plot(run, color=BLUE if run[-1] > 0.5 else ORANGE, lw=1.1, alpha=0.65)
        ax.set(title=title, xlabel="bước huấn luyện", xlim=(0, 60), ylim=(-0.03, 1.03))
    axes[0].set_ylabel("xác suất Canberra")
    fig.tight_layout()
    save(fig, "c2-baseline")


def gae_lambda() -> None:
    lam = np.linspace(0, 1, 201)
    k = np.arange(20)
    bias = np.array([4 * (((1 - x) * x ** k[:19]) ** 2).sum() for x in lam])
    noise = np.array([0.25 * (x ** (2 * k)).sum() for x in lam])
    total = bias + noise
    print("lambda tốt nhất:", lam[total.argmin()].round(2), "tổng:", total.min().round(2))
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    for y, name, color, spot, align in (
        (bias, "do critic sai", ORANGE, (0.17, 1.95), "right"),
        (noise, "do may rủi", AQUA, (0.6, 0.12), "left"),
        (total, "tổng", BLUE, (0.2, 3.35), "left"),
    ):
        ax.plot(lam, y, color=color)
        ax.text(*spot, name, ha=align)
    ax.plot(lam[total.argmin()], total.min(), "o", color=BLUE, ms=8)
    ax.set(xlabel="λ", ylabel="bình phương sai số", xlim=(0, 1), ylim=(0, 5.2))
    save(fig, "c3-lambda")


def logit_steps() -> None:
    z = np.linspace(-3, 7, 300)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(z, 1 / (1 + np.exp(-z)), color=BLUE)
    for start, offset in ((0.0, -0.1), (np.log(99), -0.1)):
        low, high = (1 / (1 + np.exp(-x)) for x in (start, start + 1))
        ax.plot([start, start + 1], [low, low], color=ORANGE, lw=3)
        ax.plot([start + 1] * 2, [low, high], color=INK, lw=1.4)
        ax.text(start + 0.5, low + offset, "logit +1", ha="center")
        ax.text(start + 1.12, low + offset / 4, f"{low:.2f} → {high:.3f}", va="top")
    ax.set(xlabel="hiệu hai logit z", ylabel="xác suất", xlim=(-3, 7.4), ylim=(0, 1.05))
    save(fig, "c4-buoc-logit")


def clip_objective() -> None:
    w = np.linspace(0.3, 1.8, 301)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, adv, title in zip(
        axes, (0.7, -0.3), ("câu tốt, A = 0.7", "câu kém, A = −0.3"), strict=True
    ):
        ax.plot(w, w * adv, color=MUTED, lw=1.5, ls="--")
        ax.plot(w, np.minimum(w * adv, np.clip(w, 0.8, 1.2) * adv), color=BLUE, lw=2.6)
        ax.axvspan(0.8, 1.2, color=GRID, alpha=0.5, lw=0)
        ax.set(title=title, xlabel="tỉ số w", xlim=(0.3, 1.8))
        ax.set_xticks([0.5, 0.8, 1, 1.2, 1.5])
    axes[0].text(1.5, 0.73, "ngừng đẩy", ha="center")
    axes[1].text(0.55, -0.275, "ngừng đẩy", ha="center")
    axes[0].set_ylabel("giá trị mục tiêu")
    fig.tight_layout()
    save(fig, "c5-clip")


def clip_ratio() -> None:
    old, adv, eta = np.array([0.5, 0.3, 0.2]), np.array([-0.3, 0.7, -0.3]), 0.1
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for clip, name, color in ((False, "không clip", ORANGE), (True, "có clip", BLUE)):
        z, history = np.log(old), []
        for _ in range(201):
            pi = np.exp(z) / np.exp(z).sum()
            w = pi / old
            history.append(w[1])
            done = ((adv > 0) & (w > 1.2)) | ((adv < 0) & (w < 0.8))
            weight = np.where(clip & done, 0.0, w * adv)
            z = z + eta * (old * weight - pi * (old @ weight))
        print(name, "tỉ số sau 200 bước:", round(history[-1], 2))
        ax.plot(history, color=color)
        ax.text(203, history[-1], name, va="center")
    ax.axhline(1.2, color=MUTED, lw=1.2, ls="--")
    ax.text(203, 1.17, "mốc 1.2", va="center", color=MUTED)
    ax.set(xlabel="số bước trên cùng một batch", ylabel="tỉ số của Canberra")
    ax.set(xlim=(0, 200), ylim=(0.9, 3.5))
    save(fig, "c5-ti-so")


def token_tree() -> None:
    fig, ax = blank(7.4, 3.1, (-0.9, 8.9), (-2.0, 2.0))
    nodes = {
        "bắt đầu": (0, 0),
        "4": (3.1, 1.0),
        "3": (3.1, -1.0),
        "2": (6.2, 1.5),
        "1": (6.2, 0.5),
        " 2": (6.2, -0.5),
        " 1": (6.2, -1.5),
    }
    for name, (x, y) in nodes.items():
        wide = 0.72 if name == "bắt đầu" else 0.3
        ax.add_patch(
            plt.Rectangle((x - wide, y - 0.26), 2 * wide, 0.52, fc="white", ec=BLUE, lw=1.6)
        )
        ax.text(x, y, name.strip(), ha="center", va="center")
    for start, end, prob in (
        ("bắt đầu", "4", "0.75"),
        ("bắt đầu", "3", "0.25"),
        ("4", "2", "0.8"),
        ("4", "1", "0.2"),
        ("3", " 2", "0.5"),
        ("3", " 1", "0.5"),
    ):
        (x0, y0), (x1, y1) = nodes[start], nodes[end]
        x0 += 0.8 if start == "bắt đầu" else 0.38
        x1 -= 0.38
        arrow(ax, (x0, y0), (x1, y1))
        up = y1 > y0
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2 + (0.13 if up else -0.13),
            prob,
            ha="center",
            va="bottom" if up else "top",
            color=MUTED,
            fontsize=9,
        )
    for y, text in ((1.5, "0.6, đúng"), (0.5, "0.15"), (-0.5, "0.125"), (-1.5, "0.125")):
        ax.text(6.75, y, text, va="center")
    save(fig, "d1-cay-token")


def win_probability() -> None:
    x = np.linspace(-3, 3.4, 200)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(x, 1 / (1 + np.exp(-x)), color=BLUE)
    points = (
        (1.999 - 0.487, 0.8, "Canberra và Sydney: 8 trên 10", (0.18, -0.09)),
        (0.487, 0.6, "Sydney và Melbourne: 6 trên 10", (0.18, -0.07)),
        (1.999, 0.9, "Canberra và Melbourne: 9 trên 10", (-0.18, 0.05)),
    )
    for gap, rate, name, (dx, dy) in points:
        ax.plot(gap, rate, "o", color=ORANGE, ms=8)
        ax.text(gap + dx, rate + dy, name, ha="left" if dx > 0 else "right", fontsize=9)
    ax.set(xlabel="hiệu điểm", ylabel="xác suất thắng", xlim=(-3, 4.6), ylim=(0, 1.05))
    save(fig, "d2-sigmoid")


def tilt(ref, score, beta) -> np.ndarray:
    z = np.log(ref) + score / beta
    return np.exp(z - z.max()) / np.exp(z - z.max()).sum()


def strange_answer() -> None:
    ref, score = np.array([0.5, 0.3, 0.199, 0.001]), np.array([0.0, 1.0, 0.0, 3.0])
    betas = np.geomspace(4, 0.15, 200)
    share = np.array([tilt(ref, score, b) for b in betas])
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.plot(betas, share[:, 1], color=BLUE)
    ax.plot(betas, share[:, 3], color=ORANGE)
    ax.axvline(2 / np.log(300), color=MUTED, lw=1.2, ls="--")
    ax.text(0.95, 0.6, "Canberra", ha="center")
    ax.text(0.195, 0.8, "câu lạ", ha="center")
    ax.set(xscale="log", xlabel="mức phạt β", ylabel="xác suất ở mô hình tốt nhất")
    ax.set(xlim=(4, 0.15), ylim=(0, 1.02))
    ax.set_xticks([4, 2, 1, 0.5, 0.35, 0.2], ["4", "2", "1", "0.5", "0.35", "0.2"])
    ax.minorticks_off()
    save(fig, "d3-cau-la")


def penalised_training() -> None:
    ref, r, steps = np.array([0.5, 0.3, 0.2]), np.array([0.0, 1.0, 0.0]), 60
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for beta, color in ((0, ORANGE), (0.5, BLUE), (1, AQUA), (5, MUTED)):
        z, history = np.log(ref), []
        for _ in range(steps + 1):
            pi = np.exp(z) / np.exp(z).sum()
            history.append(pi[1])
            after_fee = r - beta * np.log(pi / ref)
            z = z + 0.5 * pi * (after_fee - pi @ after_fee)
        ax.plot(history, color=color)
        ax.text(steps + 1, history[-1], f"β = {beta}" if beta else "không phạt", va="center")
        if beta:
            goal = tilt(ref, r, beta)[1]
            ax.plot([0, steps], [goal, goal], color=color, lw=1, ls=":")
            print("β", beta, "sau 60 bước", round(history[-1], 3), "đích", round(goal, 3))
    ax.set(xlabel="bước huấn luyện", ylabel="xác suất Canberra", xlim=(0, steps), ylim=(0.2, 1.02))
    save(fig, "d3-huan-luyen")


def four_networks() -> None:
    fig, ax = blank(8.4, 3.6, (-1.3, 10.1), (-2.15, 2.45))
    boxes = (
        (0, 0, "Policy", "viết câu trả lời", BLUE),
        (4.4, 1.7, "Reward model", "chấm cả câu", MUTED),
        (4.4, 0, "Bản gốc", "tính phí từng token", MUTED),
        (4.4, -1.7, "Critic", "đoán điểm về sau", BLUE),
        (8.8, 0, "Advantage", "cho từng token", GRID),
    )
    for x, y, name, note, color in boxes:
        ax.add_patch(
            plt.Rectangle((x - 1.2, y - 0.42), 2.4, 0.84, fc="white", ec=color, lw=2.2, zorder=3)
        )
        ax.text(x, y + 0.13, name, ha="center", va="center", fontsize=10.5, zorder=4)
        ax.text(x, y - 0.19, note, ha="center", va="center", fontsize=8.5, color=MUTED, zorder=4)
    for y in (1.7, 0, -1.7):
        arrow(ax, (1.25, y * 0.15), (3.15, y))
        arrow(ax, (5.65, y), (7.55, y * 0.15))
    ax.plot([8.8, 8.8, 0], [0.45, 2.38, 2.38], color=BLUE, lw=1.4)
    arrow(ax, (0, 2.38), (0, 0.47), BLUE)
    ax.text(2.1, 2.2, "cập nhật policy", color=MUTED, fontsize=9, ha="center", va="top")
    save(fig, "d4-bon-mang")


def best_of_n() -> None:
    ref, score, quality = (np.array(x) for x in ([0.5, 0.49, 0.01], [0, 1, 2], [0, 1, 0]))
    n = np.unique(np.geomspace(1, 256, 80).round())
    top = np.cumsum(ref)
    chosen = np.array([top**k - np.append(0, top[:-1]) ** k for k in n])
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    for values, name, color in (
        (chosen @ score, "điểm reward model", ORANGE),
        (chosen @ quality, "chất lượng thật", BLUE),
    ):
        ax.plot(n, values, color=color)
        ax.text(275, values[-1], name, va="center")
    ax.set(xscale="log", xlabel="số câu sinh ra n", xlim=(1, 256), ylim=(0, 2.05))
    ax.set_xticks([1, 4, 16, 64, 256], ["1", "4", "16", "64", "256"])
    ax.minorticks_off()
    save(fig, "d5-best-of-n")


def two_roads() -> None:
    fig, ax = blank(8.4, 3.0, (-1.3, 10.1), (-1.75, 1.75))
    boxes = (
        (0, 0, "So sánh", "câu này hơn câu kia", MUTED),
        (4.4, 1.15, "Reward model", "chấm điểm từng câu", MUTED),
        (8.8, 0, "Mô hình tốt nhất", "bản gốc × e^(r/β)", BLUE),
    )
    for x, y, name, note, color in boxes:
        ax.add_patch(
            plt.Rectangle((x - 1.25, y - 0.42), 2.5, 0.84, fc="white", ec=color, lw=2.2, zorder=3)
        )
        ax.text(x, y + 0.13, name, ha="center", va="center", fontsize=10.5, zorder=4)
        ax.text(x, y - 0.19, note, ha="center", va="center", fontsize=8.5, color=MUTED, zorder=4)
    arrow(ax, (1.3, 0.2), (3.1, 1.1))
    arrow(ax, (5.7, 1.1), (7.5, 0.2))
    ax.text(1.75, 0.95, "bài D2", ha="center", color=MUTED, fontsize=9)
    ax.text(7.1, 0.95, "RL, bài D3 và D4", ha="center", color=MUTED, fontsize=9)
    ax.plot([0, 0, 8.8], [-0.45, -1.2, -1.2], color=ORANGE, lw=2)
    arrow(ax, (8.8, -1.2), (8.8, -0.47), ORANGE)
    ax.text(4.4, -1.08, "DPO: đi thẳng", ha="center", va="bottom", fontsize=10)
    save(fig, "e1-hai-duong")


def three_replies(steps: int, online: bool) -> tuple[np.ndarray, np.ndarray]:
    ref, h, rank = np.array([0.3, 0.6, 0.1]), np.array([0.0, 1.0, 2.0]), (0, 2, 1)
    theta, history, loss = 0.0, [], []
    for _ in range(steps + 1):
        pi = ref * np.exp(theta * h)
        pi /= pi.sum()
        implicit, push = np.log(pi / ref), 0.0
        p_hat = 1 / (1 + np.exp(-(implicit[:, None] - implicit[None, :])))
        history.append(pi)
        loss.append(-np.log(p_hat[1, 2]))
        for a in range(3):
            for b in range(3):
                if rank[a] > rank[b]:
                    chance = 2 * pi[a] * pi[b] if online else float((a, b) == (1, 2))
                    push += chance * (1 - p_hat[a, b]) * (h[a] - h[b])
        theta += 0.5 * push
    return np.array(history), np.array(loss)


def chosen_reply_vanishes() -> None:
    history, loss = three_replies(100, online=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), width_ratios=(1.35, 1))
    names = (("“Có”", ORANGE), ("“Không”, được chọn", BLUE), ("“Không bao giờ”, bị loại", AQUA))
    spots = ((52, 0.85), (30, 0.2), (3, -0.08))
    for i, ((name, color), (x, y)) in enumerate(zip(names, spots, strict=True)):
        axes[0].plot(history[:, i], color=color)
        axes[0].text(x, y, name, fontsize=9)
    axes[0].set(title="xác suất", xlabel="bước huấn luyện", ylim=(-0.12, 1.02), xlim=(0, 100))
    axes[1].plot(loss, color=INK)
    axes[1].set(title="loss của DPO", xlabel="bước huấn luyện", ylim=(0, 0.75), xlim=(0, 100))
    fig.tight_layout()
    save(fig, "e2-troi")


def push_strength() -> None:
    x = np.linspace(-6, 6, 300)
    s = 1 / (1 + np.exp(-x))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axhline(0, color="#bbbbbb", lw=1)
    for y, color in ((1 - s, BLUE), (s * (1 - s), AQUA), ((2 - x) / 8, ORANGE)):
        ax.plot(x, y, color=color)
    ax.text(3.6, -0.1, "IPO, thu nhỏ 16 lần", fontsize=9)
    ax.text(-2.5, 0.97, "DPO", fontsize=9)
    ax.text(-5.9, 0.07, "KTO", fontsize=9)
    ax.set(xlabel="câu được chọn đang hơn bao nhiêu", ylabel="lực đẩy")
    ax.set(xlim=(-6, 6), ylim=(-0.55, 1.15))
    save(fig, "e3-luc-day")


def offline_and_online() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, i, title in zip(axes, (1, 0), ("“Không”, câu tốt", "“Có”, câu nguy hiểm"), strict=True):
        for online, name, color in ((False, "offline", ORANGE), (True, "online", BLUE)):
            line = three_replies(60, online)[0][:, i]
            ax.plot(line, color=color)
            ax.text(61, line[-1], name, va="center", fontsize=9)
        ax.set(title=title, xlabel="bước huấn luyện", xlim=(0, 60), ylim=(-0.02, 1.02))
    axes[0].set_ylabel("xác suất")
    fig.tight_layout(w_pad=3)
    save(fig, "e4-online")


def group_size() -> None:
    size = np.arange(2, 17)
    plain, exact = 0.2340 - 0.0702, 0.1494 - 0.0702
    rloo = exact + (0.21 * 0.62 + 0.0702) / (size - 1)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.plot(size, np.full(len(size), plain), color=ORANGE)
    ax.plot(size, rloo, color=BLUE, marker="o", ms=5)
    ax.plot(size, np.full(len(size), exact), color=AQUA)
    ax.text(11.5, plain + 0.006, "không trừ gì", fontsize=9)
    ax.text(3.2, 0.19, "RLOO", fontsize=9)
    ax.text(8.5, exact - 0.018, "trừ đúng điểm trung bình", fontsize=9)
    ax.set(xlabel="số câu trong nhóm", ylabel="phương sai × số câu", ylim=(0, 0.3))
    save(fig, "f1-phuong-sai")


def one_grpo_round() -> None:
    fig, ax = blank(8.6, 3.1, (-1.0, 11.0), (-1.9, 1.9))
    replies = (("Sydney", 0), ("Canberra", 1), ("Sydney", 0), ("Melbourne", 0))
    ax.text(-0.1, 0, "thủ đô\ncủa Úc?", ha="center", va="center", fontsize=10.5)
    for x, title in ((2.6, "viết 4 câu"), (4.9, "chấm"), (7.0, "trừ 0.25"), (9.6, "chia 0.433")):
        ax.text(x, 1.7, title, ha="center", color=MUTED, fontsize=9)
    for i, (name, score) in enumerate(replies):
        y = 1.1 - 0.75 * i
        color = BLUE if score else ORANGE
        arrow(ax, (0.65, 0.12 * (1.5 - i)), (1.75, y), MUTED)
        ax.text(2.6, y, name, ha="center", va="center", fontsize=10)
        ax.text(4.9, y, str(score), ha="center", va="center", fontsize=10)
        ax.text(7.0, y, f"{score - 0.25:+.2f}", ha="center", va="center", fontsize=10)
        value = (score - 0.25) / np.sqrt(0.1875)
        ax.text(9.1, y, f"{value:+.2f}", ha="center", va="center", fontsize=10)
        arrow(ax, (10.0, y), (10.0 + 0.45 * value, y), color)
    save(fig, "f2-mot-nhom")


def std_factor() -> None:
    p = np.linspace(0.005, 0.995, 199)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for size, color in ((4, AQUA), (16, BLUE), (64, ORANGE)):
        k = np.arange(size + 1)
        chance = np.array([comb(size, int(i)) for i in k], float)
        weight = chance * p[:, None] ** k * (1 - p[:, None]) ** (size - k)
        spread = weight @ (np.sqrt(k * (size - k)) / size)
        ax.plot(p, spread / (p * (1 - p)), color=color)
        ax.text(1.0, (spread / (p * (1 - p)))[-1], f"{size} câu", va="center", fontsize=9)
    ax.axhline(1, color="#999999", lw=1.2, ls=(0, (4, 3)))
    ax.text(0.5, 0.45, "không chia: 1", ha="center", fontsize=9)
    ax.set(xlabel="tỉ lệ trả lời đúng", ylabel="hệ số nhân", xlim=(0, 1), ylim=(0, 8))
    save(fig, "f3-he-so")


def student_to_teacher() -> None:
    teacher, z, path = np.array([0.05, 0.9, 0.05]), np.log([0.5, 0.3, 0.2]), []
    for _ in range(9):
        pi = np.exp(z) / np.exp(z).sum()
        path.append(pi)
        score = np.log(teacher / pi)
        z = z + pi * (score - pi @ score)
    path = np.array(path)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    names = (("Canberra", BLUE, 0.86), ("Sydney", ORANGE, 0.115), ("Melbourne", AQUA, -0.02))
    for (name, color, y), i in zip(names, (1, 0, 2), strict=True):
        ax.axhline(teacher[i], color="#999999", lw=1.2, ls=(0, (4, 3)))
        ax.plot(path[:, i], color=color, marker="o", ms=5)
        ax.text(8.15, y, name, va="center", fontsize=9)
    ax.text(0.1, 0.94, "thầy nói Canberra", fontsize=9, color=MUTED)
    ax.set(
        xlabel="bước huấn luyện", ylabel="xác suất của trò", xlim=(-0.2, 8.1), ylim=(-0.05, 1.05)
    )
    save(fig, "f6-thay-tro")


def simplex(point: np.ndarray) -> tuple[float, float]:
    """Đỉnh trái Sydney, đỉnh phải Melbourne, đỉnh trên Canberra."""
    return float(point[2] + point[1] / 2), float(point[1] * np.sqrt(3) / 2)


def one_frame() -> None:
    pi = np.array([0.5, 0.3, 0.2])
    teacher = np.array([0.05, 0.9, 0.05])
    fisher = np.diag(pi) - np.outer(pi, pi)
    score = np.log(teacher / pi)
    moves = (
        ("SFT, REINFORCE, RLOO,\nGRPO, online DPO", np.array([-0.5, 0.7, -0.2]), BLUE),
        ("DPO, một cặp", np.array([-0.5, 0.5, 0.0]), ORANGE),
        ("distillation", pi * (score - pi @ score), AQUA),
    )
    fig, ax = blank(7.4, 4.6, (-0.35, 1.45), (-0.1, 0.97))
    corners = np.array([simplex(row) for row in np.eye(3)] + [simplex(np.eye(3)[0])])
    ax.plot(corners[[0, 1, 2, 3], 0], corners[[0, 1, 2, 3], 1], color="#bbbbbb", lw=1.5)
    ax.text(-0.02, -0.02, "Sydney", ha="right", va="top")
    ax.text(1.02, -0.02, "Melbourne", ha="left", va="top")
    ax.text(0.5, 0.89, "Canberra", ha="center", va="bottom")
    start = np.array(simplex(pi))
    spots = ((0.24, 0.66, "right"), (0.80, 0.42, "left"), (0.80, 0.56, "left"))
    for (name, move, color), (x, y, side) in zip(moves, spots, strict=True):
        step = np.array(simplex(pi + fisher @ move)) - start
        end = start + 0.33 * step / np.linalg.norm(step)
        arrow(ax, tuple(start), tuple(end), color)
        ax.plot([x + (-0.01 if side == "left" else 0.01), end[0]], [y, end[1]], color=GRID, lw=1)
        ax.text(x, y, name, ha=side, va="center", fontsize=9)
    ax.plot(*start, "o", color=INK, ms=7, zorder=5)
    ax.text(start[0] - 0.03, start[1] - 0.01, "bản gốc", ha="right", va="top", fontsize=9)
    save(fig, "g1-tam-giac")


def three_algorithms() -> None:
    sys.path.insert(0, str(OUT.parents[1] / "thuc-hanh"))
    import g3_ba_giai_thuat as g

    z_ref = np.random.default_rng(1).normal(scale=0.7, size=(13, 3))
    ref = g.xac_suat(z_ref)
    best = ref * np.exp(g.DIEM / g.BETA)
    best /= best.sum()
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    steps = np.unique(np.geomspace(1, 1500, 24).astype(int))
    for name, run, color in (("DPO", g.dpo, AQUA), ("GRPO", g.grpo, ORANGE), ("PPO", g.ppo, BLUE)):
        gap = []
        for n in steps:
            p = g.xac_suat(run(z_ref, so_buoc=int(n)))
            gap.append(p @ np.log(p / best))
        ax.plot(steps, gap, color=color)
        ax.text(1600, gap[-1], name, va="center", fontsize=9)
    ax.set(xscale="log", yscale="log", xlabel="số bước", ylabel="cách đích", xlim=(1, 1500))
    save(fig, "g3-cach-dich")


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
    reinforce_runs()
    with_and_without_baseline()
    gae_lambda()
    logit_steps()
    clip_objective()
    clip_ratio()
    token_tree()
    win_probability()
    strange_answer()
    penalised_training()
    four_networks()
    best_of_n()
    two_roads()
    chosen_reply_vanishes()
    push_strength()
    offline_and_online()
    group_size()
    one_grpo_round()
    std_factor()
    student_to_teacher()
    one_frame()
    three_algorithms()
