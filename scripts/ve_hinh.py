"""Vẽ mọi hình trong docs/assets. Chạy: ``uv run python scripts/ve_hinh.py``."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE, AQUA, INK, GRAY = "#257de0", "#f47230", "#00b894", "#2b2b2b", "#6b7280"
ASSETS = Path(__file__).parents[1] / "docs" / "assets"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "svg.hashsalt": "torch-jax",
        "svg.fonttype": "path",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=(-0.05, width + 0.05), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color=BLUE, size=11):
    shape = "round,pad=0,rounding_size=0.12"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=shape, fc=color + "1c", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.5)


def arrow(ax, start, end, color=INK, bend=0.0, style="-|>", lw=1.4):
    ax.annotate(
        "",
        end,
        start,
        arrowprops={
            "arrowstyle": style,
            "color": color,
            "lw": lw,
            "connectionstyle": f"arc3,rad={bend}",
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def graph():
    fig, ax = canvas(8.6, 3.9)
    nodes = {"a": (0.2, 2.5), "b": (0.2, 0.5), "c": (3.4, 1.0), "d": (6.6, 1.7)}
    text = {"a": "a = 2", "b": "b = 3", "c": "c = a × b = 6", "d": "d = c + a = 8"}
    grads = {"a": "gradient 3 + 1 = 4", "b": "gradient 2", "c": "gradient 1", "d": "gradient 1"}
    for name, (x, y) in nodes.items():
        w = 1.2 if name in "ab" else 1.8
        box(ax, x, y, w, 0.7, text[name], BLUE if name in "ab" else GRAY)
        if name == "a":
            ax.text(x, y + 0.85, grads[name], color=ORANGE, ha="left", va="bottom")
        else:
            ax.text(x + w / 2, y - 0.12, grads[name], color=ORANGE, ha="center", va="top")
    arrow(ax, (1.4, 2.6), (3.4, 1.55))
    arrow(ax, (1.4, 0.85), (3.4, 1.2))
    arrow(ax, (5.2, 1.4), (6.6, 1.9))
    arrow(ax, (1.4, 2.95), (6.6, 2.25), bend=-0.12)
    labels = [(2.5, 2.22, "× 3"), (2.4, 0.78, "× 2"), (5.85, 1.42, "× 1"), (4.2, 3.12, "× 1")]
    for x, y, label in labels:
        ax.text(x, y, label, color=ORANGE, ha="center", va="center")
    save(fig, "a1-do-thi.svg")


def stride():
    fig, ax = canvas(8.6, 3.6)
    size, left = 0.75, 2.05
    for i in range(6):
        ax.add_patch(
            plt.Rectangle((left + i * size, 1.5), size, size, fc="#f3f4f6", ec=GRAY, lw=1.2)
        )
        ax.text(
            left + (i + 0.5) * size,
            1.5 + size / 2,
            str(i + 1),
            ha="center",
            va="center",
            fontsize=14,
        )
        ax.text(
            left + (i + 0.5) * size, 1.44, f"ô {i}", ha="center", va="top", fontsize=9, color=GRAY
        )

    def centre(i):
        return left + (i + 0.5) * size

    for i in (0, 1, 3, 4):
        arrow(ax, (centre(i), 2.3), (centre(i + 1), 2.3), BLUE, bend=-0.5)
    arrow(ax, (centre(0) - 0.12, 2.3), (centre(3), 2.3), BLUE, bend=-0.42, lw=2)
    arrow(ax, (centre(0), 1.15), (centre(3), 1.15), ORANGE, bend=0.32)
    arrow(ax, (centre(1), 1.15), (centre(4), 1.15), ORANGE, bend=0.32)
    arrow(ax, (centre(2), 1.15), (centre(5), 1.15), ORANGE, bend=0.32)
    ax.text(0.0, 2.75, "x, stride (3, 1)", color=BLUE, va="center")
    ax.text(0.0, 0.75, "x.T, stride (1, 3)", color=ORANGE, va="center")
    ax.text(6.75, 2.75, "sang hàng: nhảy 3\nsang cột: nhảy 1", color=BLUE, va="center", fontsize=10)
    ax.text(
        6.75, 0.75, "sang hàng: nhảy 1\nsang cột: nhảy 3", color=ORANGE, va="center", fontsize=10
    )
    save(fig, "b1-stride.svg")


def pipeline(name, stages, below, color, per_row=3):
    """Các chặng xếp thành nhiều hàng, đọc từ trái sang phải rồi xuống hàng."""
    width, gap, tall = 2.25, 0.6, 2.3
    rows = -(-len(stages) // per_row)
    fig, ax = canvas(per_row * width + (per_row + 1) * gap, rows * tall)
    for i, (stage, note) in enumerate(zip(stages, below, strict=True)):
        row, column = divmod(i, per_row)
        x, y = gap + column * (width + gap), (rows - 1 - row) * tall + 1.15
        box(ax, x, y, width, 0.95, stage, GRAY if i in (0, len(stages) - 1) else color)
        ax.text(
            x + width / 2,
            y - 0.12,
            note,
            ha="center",
            va="top",
            fontsize=9.5,
            color=GRAY,
            linespacing=1.4,
        )
        middle = y + 0.47
        if column:
            arrow(ax, (x - gap, middle), (x, middle))
        elif row:  # nối từ cuối hàng trên xuống đầu hàng này
            right, above, turn = per_row * (width + gap), middle + tall, y + 1.2
            xs = [right, right + gap / 2, right + gap / 2, x - gap / 2, x - gap / 2]
            ax.plot(xs, [above, above, turn, turn, middle], color=INK, lw=1.4)
            arrow(ax, (x - gap / 2, middle), (x, middle))
    save(fig, name)


def checkpoint():
    n, k = 100, np.arange(1, 101)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(k, k + n / k, color=BLUE, lw=2)
    for at, label, dx, dy in [
        (2, "2 đoạn: 52", 8, 4),
        (10, "10 đoạn: 20", 0, -16),
        (50, "50 đoạn: 52", 8, -8),
    ]:
        ax.plot(at, at + n / at, "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.annotate(label, (at, at + n / at), (dx, dy), textcoords="offset points")
    ax.set(xlabel="số đoạn", ylabel="số activation giữ lúc cao nhất", xlim=(0, 101), ylim=(0, 108))
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "d3-checkpoint.svg")


if __name__ == "__main__":
    graph()
    stride()
    pipeline(
        "b7-compile.svg",
        [
            "Hàm Python",
            "TorchDynamo",
            "AOTAutograd",
            "Tách nhỏ\nphép tính",
            "TorchInductor",
            "Kernel",
        ],
        [
            "bytecode",
            "gom phép tính\nthành đồ thị",
            "tạo sẵn đồ thị\nbackward",
            "viết lại bằng\nít loại phép hơn",
            "gộp phép,\nsinh code",
            "Triton (GPU)\nC++ (CPU)",
        ],
        BLUE,
    )
    pipeline(
        "c3-jit.svg",
        [
            "Hàm Python",
            "Trace",
            "Chuyển sang\nStableHLO",
            "XLA biên dịch",
            "Chương trình\ntrong cache",
        ],
        [
            "chỉ chạy khi\nchưa có trong cache",
            "chạy thử với tracer,\nđược jaxpr",
            "dạng đồ thị chung\ncho nhiều thư viện",
            "gộp phép, bỏ phép thừa,\nxếp bộ nhớ",
            "các lần gọi sau\nnhảy thẳng tới đây",
        ],
        AQUA,
    )
    checkpoint()
