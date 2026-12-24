"""Paired differences by source, directly from the two bootstrap summaries."""

import json, sys
from pathlib import Path


def draw(root):
    values = [
        json.loads((root / "results" / s / "bootstrap.json").read_text())["all"]
        for s in ("random", "time")
    ]
    colors = ["#006aa5", "#c04c17"]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="490" viewBox="0 0 1080 490" font-family="Arial, sans-serif">',
        "<title>Model E compared with each alternative. Positive favors E. Source bootstrap 95% intervals.</title>",
        '<rect width="1080" height="490" fill="#f8fafc" rx="14"/>',
    ]

    def text(x, y, s, sz=16, anchor="start", color="#182b44", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{s}</text>'
        )

    def line(x1, y1, x2, y2, c, w=1):
        parts.append(
            f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}" fill="none"/>'
        )

    text(24, 36, "Model E vs. each reference", 23, weight=700)
    for j, (x, name) in enumerate([(694, "Random pairs"), (874, "Time split")]):
        line(x, 29, x + 24, 29, colors[j], 4)
        text(x + 32, 35, name, 17, color=colors[j], weight=600)
    text(24, 80, "Reference", 16, weight=700)
    refs = [
        ("C", "C   Address only"),
        ("D", "D   Space only"),
        ("B", "B   Previous engine"),
        ("F", "F   Address + mera2"),
        ("mera2", "mera2"),
        ("hierarchy", "Hierarchical MDL"),
    ]
    for i, (arm, label) in enumerate(refs):
        y = 137 + 53 * i
        if i % 2 == 0:
            parts.append(f'<rect x="12" y="{y-26}" width="1056" height="52" fill="#edf2f7"/>')
        text(24, y + 6, label, 16)
    for x0, metric, title, ticks in [
        (220, "r10", "Recall@10 change (pp)", [-5, 0, 5, 10, 15]),
        (659, "bits", "Bits saved per target", [-0.5, 0, 0.5, 1, 1.5, 2, 2.5]),
    ]:
        text(x0 + 180, 80, title, 18, "middle", weight=700)

        def scale(t):
            return round(x0 + 352 * (t - ticks[0]) / (ticks[-1] - ticks[0]), 2)

        for tick in ticks:
            x = scale(tick)
            line(x, 109, x, 429, "#536679" if tick == 0 else "#ced8e3", 1.6 if tick == 0 else 1)
            text(x, 103, str(tick), 14, "middle")
        for i, (arm, _) in enumerate(refs):
            for j, data in enumerate(values):
                y = 137 + 53 * i + 16 * j - 8
                m, lo, hi = data["E-" + arm][metric]
                if metric == "bits":
                    m, lo, hi = -m, -hi, -lo
                else:
                    m, lo, hi = 100 * m, 100 * lo, 100 * hi
                color = colors[j]
                line(scale(lo), y, scale(hi), y, color, 3)
                parts.append(f'<circle cx="{scale(m)}" cy="{y}" r="5" fill="{color}"/>')
    text(
        24,
        466,
        "Positive values favor E. Lines show paired 95% bootstrap intervals over citing papers.",
        16,
        color="#465a70",
    )
    parts.append("</svg>")
    (root / "comparison.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
