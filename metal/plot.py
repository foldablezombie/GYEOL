#!/usr/bin/env python3
"""Make a shared-scale XY density comparison from CW3D files. macOS, Pillow, NumPy, SciPy."""
import argparse
import json
import struct
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT = '/System/Library/Fonts/AppleSDGothicNeo.ttc'
BG = '#08121e'
TAX = json.loads((ROOT/'data/meta_app.json').read_text())['taxonomy']['domains']
SIDE = 700


def read(path):
    with path.open('rb') as f:
        magic, count, scale = struct.unpack('<IIf', f.read(12))
        rows = np.fromfile(f, dtype=[('xyz', '<i2', 3), ('info', 'u1', 6)])
    if (magic, count, scale) != (0x43573344, len(rows), 1000.0):
        raise ValueError(f'Bad CW3D file {path}')
    return rows


def panel(stars):
    # No fitting, rotations, subsampling, or label-dependent position changes.
    xy = np.rint((stars['xyz'][:, :2].astype(float)/32767+1)*((SIDE-1)/2)).astype(int)
    cell = (SIDE-1-xy[:, 1])*SIDE+xy[:, 0]
    density = np.zeros((SIDE,SIDE,1))
    rgb = np.zeros((SIDE,SIDE,3))
    for domain, record in TAX.items():
        counts = np.bincount(cell[stars['info'][:,1]==int(domain)], minlength=SIDE**2)
        a = gaussian_filter(counts.astype(float).reshape(SIDE,SIDE), sigma=0.85)[...,None]
        density += a
        rgb += a * ImageColor.getrgb(record['color'])
    alpha = 1-np.exp(-density/2)
    pixels = rgb / np.maximum(density, 1.e-12)*alpha + (1-alpha)*ImageColor.getrgb(BG)
    return Image.fromarray(np.clip(pixels,0,255).astype('uint8'))


def factorial(baseline, samples, titles, output, seed):
    # Four GPU panels form a 2x2 experiment. Keep the CPU reference outside it.
    labels = baseline['info'][:,:4]
    for sample in samples:
        if not np.array_equal(labels, sample['info'][:,:4]):
            raise ValueError('Graph and metadata differ')
    selected = (labels[:,3]>0) & (labels[:,0]>0) & (labels[:,1]>0)
    image = Image.new('RGB', (2260, 1750), BG)
    d = ImageDraw.Draw(image)
    def title(x, y, label, size=36, weight=5, color='#edf4fc', anchor='mm'):
        font = ImageFont.truetype(FONT, size=size, index=weight)
        d.text((x, y), label, font=font, fill=color, anchor=anchor)
    title(48, 62, 'OpenAlex 인용망의 공간 분포', 54, 6, anchor='lm')
    title(2212, 62, f'{selected.sum():,}편   /   시드 {seed}   /   XY 평면', 34, 3, '#bdcddd', 'rm')
    d.line((48, 120, 2212, 120), fill='#34495c', width=2)
    d.line((760, 156, 760, 1660), fill='#34495c', width=2)
    locations = [(380,485), (1140,172), (1880,172), (1140,965), (1880,965)]
    for (x,y),label,data in zip(locations, ['기존  mera2', *titles], [baseline, *samples]):
        image.paste(panel(data[selected]), (x-350, y+32))
        title(x, y, label, 39, 6)
    for k, record in enumerate(TAX.values()):
        x, y = 84 + (k%2)*318, 1350 + (k//2)*70
        d.ellipse((x-12,y-12,x+12,y+12), fill=record['color'])
        title(x+26, y, record['fullKo'], 30, 4, anchor='lm')
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('metal',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,required=True)
    design = parser.add_mutually_exclusive_group()
    design.add_argument('--factorial', nargs=3, type=Path, metavar=('NONE','FIELD','BOTH'))
    design.add_argument('--geometry', nargs=3, type=Path, metavar=('B','C','D'),
                        help='pass field-only A as the second positional argument')
    args=parser.parse_args()
    a,b=read(args.baseline),read(args.metal)
    if args.factorial:
        none, field, both = map(read, args.factorial)
        titles = ['밀도장 끔   ·   엔트로피 끔', '밀도장 끔   ·   엔트로피 켬',
                  '밀도장 켬   ·   엔트로피 끔', '밀도장 켬   ·   엔트로피 켬']
        factorial(a, [none,b,field,both], titles, args.output, args.seed)
        return
    if args.geometry:
        titles = ['A    단위 질량   ·   p = 1', 'B    단위 질량   ·   p = 2',
                  'C    연결 강도 질량   ·   p = 1', 'D    연결 강도 질량   ·   p = 2']
        factorial(a, [b, *map(read, args.geometry)], titles, args.output, args.seed)
        return
    if not np.array_equal(a['info'][:,:4],b['info'][:,:4]):
        raise ValueError('Graph and metadata differ')
    field,domain,_,connected = a['info'][:,:4].T
    selected=(connected!=0)&(field>0)&(domain>0)
    image=Image.new('RGB',(1520,1000),BG)
    d=ImageDraw.Draw(image)
    def text(x,y,label,size,weight=2,fill='#f2f6fc',anchor='lm'):
        font=ImageFont.truetype(FONT,size=size,index=weight)
        d.text((x,y),label,font=font,fill=fill,anchor=anchor)
    text(48,58,'인용망에서 나타난 분야별 분포',42,6)
    text(1472,58,f'OpenAlex   /   {selected.sum():,}편   /   시드 {args.seed}   /   XY 평면',26,2,'#a3b8cc','rm')
    d.line((48,110,1472,110),fill='#2b4051',width=2)
    for left, title, stars in [(30,'기존  mera2',a),(790,'Metal  산술 풀백',b)]:
        text(left+350,157,title,34,6,anchor='mm')
        image.paste(panel(stars[selected]),(left,186))
    d.line((760,141,760,850),fill='#233749',width=2)
    for x,record in zip([245,515,795,1155],TAX.values()):
        d.ellipse((x-10,934,x+10,954),fill=record['color'])
        text(x+23,944,record['fullKo'],28,4)
    image.save(args.output)


if __name__=='__main__':
    main()
