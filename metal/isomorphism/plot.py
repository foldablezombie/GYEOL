"""Render the five within-target bins from results.json, with no plotting dependencies."""

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape


def plot(folder):
    report = json.loads((folder / "results.json").read_text())
    data = report["results"]["formula"]
    panels = [
        ("full_pct", "양방향 전문 압축 절약률", "%", 2),
        ("hidden_pct", "후반부 압축 절약률", "%", 2),
        ("new_word_pct", "새 단어 적중률", "% @10", 2),
        ("byte_bits", "다음 바이트 예측 이득", "bit/byte", 4),
        ("symbol_bits", "다음 수식 기호 예측 이득", "bit/token", 4),
        ("new_formula_pct", "새 수식 적중률", "% @10", 2),
    ]
    ink, muted = "#12253a", "#485e73"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="628" viewBox="0 0 1260 628" role="img">',
        "<title>수식 구조 유사도에 따른 압축과 미관측 정보 예측</title>",
        '<rect width="1260" height="628" rx="16" fill="#f0f4f8"/>',
        '<g font-family="system-ui, Apple SD Gothic Neo, sans-serif">',
    ]

    def label(x, y, s, size=17, color=ink, anchor="start", weight=500):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(s)}</text>'
        )

    label(26, 42, "수식 구조가 비슷할수록 어떤 정보가 더 잘 전달될까?", 26, ink, weight=700)
    label(1234, 41, f"arXiv  {report['papers']:,}편   /   {report['pairs']:,}쌍", 19, muted, "end")
    for i, (key, title, unit, precision) in enumerate(panels):
        values = data[key]["quintiles"]
        x, y = 18 + 412 * (i % 3), 65 + 255 * (i // 3)
        low, high = min(values), max(values)
        color = "#075ea3" if i % 3 == 0 else ("#007468" if i % 3 == 1 else "#6843ac")
        parts.append(f'<rect x="{x}" y="{y}" width="400" height="242" rx="12" fill="white"/>')
        label(x + 18, y + 34, title, 20, ink, weight=700)
        label(x + 382, y + 34, unit, 16, muted, "end")

        def row(v):
            return round(y + 177 - 84 * (v - low) / max(high - low, 1e-12), 2)

        if low < 0 < high:
            h = row(0)
            parts.append(f'<path d="M{x+12} {h} h376" stroke="#899eb1" stroke-dasharray="5 5"/>')
        points = [(x + 46 + 77 * j, row(v)) for j, v in enumerate(values)]
        path = " ".join(f"{a},{b}" for a, b in points)
        parts.append(f'<polyline points="{path}" stroke="{color}" stroke-width="3" fill="none"/>')
        for j, ((a, b), v) in enumerate(zip(points, values)):
            parts.append(
                f'<circle cx="{a}" cy="{b}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>'
            )
            label(a, y + 70, f"{v:.{precision}f}", 16, color, "middle", 650)
            label(a, y + 218, f"Q{j+1}", 16, muted, "middle")
    label(26, 604, "Q1 가장 다른 두 편   →   Q5 가장 비슷한 두 편", 17, ink, weight=650)
    label(
        1234,
        604,
        "패널마다 세로축 범위가 다릅니다. 예측 이득 0은 대상 단독 모형과 같습니다.",
        16,
        muted,
        "end",
    )
    parts.append("</g></svg>")
    (folder / "quintiles.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
