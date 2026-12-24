#!/usr/bin/env python3
"""Write the README scatterplot directly from the paired seed records."""
import csv
from pathlib import Path
import statistics
import sys

def plot(data, out):
    points = {}
    with data.open() as file:
        for r in csv.DictReader(file):
            points.setdefault((r['mode'],r['stage']),[]).append(r)
    def X(a):
        return 80+23*a
    def Y(a):
        return 383-175*(a-.8)
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="960" height="454" viewBox="0 0 960 454">
<title>OpenAlex 100만 편에서 직접 인용 이웃과 분야 거리비의 비교</title>
<desc>독립 초기화와 결합 초기화의 변화는 화살표로 표시했다. 결합 초기화의 직접 인용 이웃이 가장 많고 mera2의 분야 거리비가 가장 높다.</desc>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0 L10 5 L0 10Z" fill="#168274"/></marker></defs>
<rect width="960" height="454" rx="12" fill="#f8fafc"/>
<g font-family="system-ui, sans-serif" font-size="15" fill="#243852">
<text x="39" y="37" font-weight="bold" font-size="18">분야 거리비 ↑</text>
<circle cx="571" cy="31" r="5" fill="white" stroke="#168274" stroke-width="2"/>
<text x="587" y="37">갱신 전</text><circle cx="683" cy="31" r="6" fill="#168274"/>
<text x="699" y="37">갱신 후</text><circle cx="799" cy="31" r="6" fill="#435d83"/>
<text x="815" y="37">기존 모델</text>''']
    for x in range(0,36,5):
        svg.append(f'<path d="M{X(x)} 56V383" stroke="#dce4ed"/><text x="{X(x)}" y="405" text-anchor="middle">{x}%</text>')
    for y in (1,1.5,2,2.5):
        svg.append(f'<path d="M80 {Y(y)}H908" stroke="#cbd7e4"/><text x="65" y="{Y(y)+5}" text-anchor="end">{y:.1f}</text>')
    def xy(mode, stage):
        rows=points[mode,stage]
        assert len(rows)==3
        return X(100*statistics.mean(float(r['edge_at_10_tie_avg']) for r in rows)),Y(statistics.mean(float(r['ratio']) for r in rows))
    for m, name, dx, dy in [
        ('metal_mdl','산술 MDL 자동',14,-11), ('metal_mdl_fixed','산술 MDL 3차원',-14,-12),
        ('metal_strength_curvature','D',-12,-16), ('mera2','mera2',13,-10),
        ('cold','독립 초기화',12,27), ('warm','결합 초기화',-14,27)]:
        new=m in ('cold','warm')
        color='#168274' if new else '#435d83'
        x,y=xy(m,'level2' if new else 'control')
        if new:
            a,b=xy(m,'initial')
            svg.append(f'<path d="M{a} {b}L{x} {y}" stroke="{color}" stroke-width="3" marker-end="url(#arrow)"/><circle cx="{a}" cy="{b}" r="5" fill="white" stroke="{color}" stroke-width="2"/>')
        anchor='end' if dx<0 else 'start'
        svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/><text x="{x+dx}" y="{y+dy}" text-anchor="{anchor}" fill="{color}" font-size="17" font-weight="bold">{name}</text>')
    svg.append('<text x="495" y="437" font-weight="bold" text-anchor="middle" font-size="17">가까운 10편 중 직접 인용 비율 →</text></g></svg>')
    out.write_text('\n'.join(svg)+'\n')

if __name__=='__main__':
    plot(Path(sys.argv[1]), Path(sys.argv[2]))
