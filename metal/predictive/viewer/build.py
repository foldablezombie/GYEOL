"""Specialize the existing full-resolution WebGL viewer, leaving the public map untouched."""

from pathlib import Path
import sys

src = Path(__file__).resolve().parent


def build(folder):
    html = (src.parents[2] / "index.html").read_text()

    def switch(old, new):
        nonlocal html
        if html.count(old) != 1:
            raise ValueError(f"Expected one template slot: {old[:42]}")
        html = html.replace(old, new)

    def block(start, end, body):
        nonlocal html
        i = html.index(start)
        j = html.index(end, i)
        html = html[:i] + body + html[j:]

    block("<title>", "<style>", "<title>ArithField · arXiv 논문우주 10,000</title>\n")
    switch("</style>", (src / "panel.css").read_text() + "</style>")
    switch('<div class="top-hud">', (src / "panel.html").read_text() + '<div class="top-hud">')
    switch(">인용군집</button>", ">산술 주소</button>")
    switch('placeholder="검색 (/)"', 'placeholder="제목 · 저자 · arXiv ID 검색  /"')
    switch(
        "const _urlParams = new URLSearchParams(location.search);",
        'const _urlParams = new URLSearchParams("local=1");',
    )
    block(
        "const staticMode =",
        "const glCanvas =",
        """const staticMode=false,streamMode=false;
        const fetch=lab.get;
        """,
    )
    block(
        "        if (streamMode) {\n          statsEl.textContent = '스트리밍 초기화 중",
        "        statsEl.textContent = '3D 데이터 로딩 중",
        """        let gpuBuffers=[], revision=0;
        const reloadUniverse = (keepView=false) => {
          const current=++revision;
          document.body.dataset.ready='loading';
          const selected=selectedIdx;
          const filter={...filterState};
          const previous={...cam};
          if(selected>=0)clearPaperSelection(false);
          lab.prepare();
          lab.all.forEach(p=>titleCache.set(p.id,{title:p.title,authors:p.authors}));
          """,
    )
    switch(
        "gl.bindVertexArray(null);\n          renderDock();\n        });\n        }\n\n        // === 컨트롤",
        """gl.bindVertexArray(null);
          gpuBuffers=[pBuf,mBuf,aBuf,starMatchBuf,epBuf,egBuf,eiBuf,edgeMatchBuf];
          if(keepView) Object.assign(cam,previous);
          if(selected>=0)selectPaper(selected,{fly:!keepView});
          else if(filter.level!=='all')applyFilterState(filter,{fly:!keepView});
          else renderDock();
          document.body.dataset.ready='yes';
        }).catch(e=>{statsEl.textContent=String(e);console.error(e);});
        };
        lab.controls(reloadUniverse,i=>selectPaper(i,{fly:true}));
        reloadUniverse();

        // === 컨트롤""",
    )
    # Use a fixed initial view so a change of model never silently rotates the axes.
    switch(
        "]).then(([m, m3, cBuf, nBuf, dBuf, eBuf]) => {",
        """]).then(([m, m3, cBuf, nBuf, dBuf, eBuf]) => { if(current!==revision)return;
          for(const tex of [ctrlTex,densityTex])if(tex)gl.deleteTexture(tex);
          for(const vao of [starVao,coreEdgeVao,bgEdgeVao])if(vao)gl.deleteVertexArray(vao);
          for(const buffer of gpuBuffers)gl.deleteBuffer(buffer);
          gpuBuffers=[];
""",
    )
    block(
        "const bestViewCache = new Map();",
        "const flyToMatchingStars =",
        """const computeBestView = () => ({
          yaw:0,pitch:0,dist:Math.max(1910,1760*height/Math.max(1,width)),tx:0,ty:0,tz:0
        });
        """,
    )
    switch("인용군집 '", "산술 주소 '")
    switch("list.slice(0, 12).forEach((nb) => {", "list.forEach((nb) => {")
    switch(
        "const metaBits = [];\n              if (nb.year)",
        "const metaBits = [nb.arxiv];\n              if (nb.year)",
    )
    switch(
        "icTitle.textContent = selectedTitle;",
        "icTitle.textContent = selectedTitle; lab.compare(self.idx);",
    )
    switch("cam.tDist = 2050;", "cam.tDist = computeBestView().dist;")
    switch(
        "const oaUrl = wid ? \x60https://openalex.org/\x24{encodeURIComponent(wid)}\x60 : \x27\x27;",
        """const oaUrl = 'https://arxiv.org/abs/'+self.arxiv;
          icRoleEl.style.display='block';
          icRoleEl.textContent=self.category+' · 주소 '+self.path.split('').join('.')+
             (self.deg?'':' · 훈련 고립점')+
             (self.test?' · 가린 인용 '+self.test+'건 중 '+Number(self.hits.toFixed(2))+'건 적중':'');""",
    )
    switch(">OpenAlex ↗</a>", ">arXiv \x24{self.arxiv} ↗</a>")
    switch(
        "appendGroup('직접 인용 이웃', '#7dd3fc', directs, true, false);",
        "appendGroup('인용한 논문', '#7dd3fc', directs, true, true);",
    )
    switch(
        "appendGroup('동시인용 이웃', '#fcd34d', cocites, true, false);",
        "appendGroup('이 논문을 인용한 논문', '#fcd34d', cocites, true, true);",
    )
    switch("연결된 이웃 논문이 없습니다.", "선택한 인용선에 연결된 논문이 없습니다.")
    switch("전체 인용·동시인용 연결 수", "훈련 인용의 양방향 합")
    switch("const src = yNb && ySelf && yNb < ySelf ? p1 : p0;", "const src = p1;")
    html = html.replace("인용 \x24{Number(", "훈련 피인용 \x24{Number(")
    switch(
        "float baseSz = (conn > 0.5 ? (1.45 + cNorm * 3.0) : 0.95)",
        "float baseSz = (conn > 0.5 ? (7.0 + cNorm * 10.0) : 3.2)",
    )
    switch("0.30 + cNorm * 0.42) : 0.05", "1.0 + cNorm * 0.8) : 0.22")
    html = html.replace(
        "vec3 col = mix(colU, colV, t);",
        """vec3 col = mix(colU, colV, t);
            if((flags&4)!=0)col=vec3(0.14,1.0,0.79);
            if((flags&8)!=0)col=vec3(1.0,0.82,0.25);
            if((flags&16)!=0)col=vec3(1.0,0.32,0.23);""",
        1,
    )
    switch(
        "gl.uniform1f(edgeLoc.uAlphaScale, hdrEnabled ? 0.095 : 0.068);",
        """gl.uniform1f(edgeLoc.uAlphaScale,document.getElementById('links').value==='train'?0.13:0.48);""",
    )
    switch(
        "    <script>\n      (() => {",
        '    <script type="application/json" id="experiment">'
        + (folder / "map.json").read_text()
        + "</script>\n<script>\n"
        + (src / "adapter.js").read_text()
        + "\n      (() => {",
    )
    dest = folder.parent / "ArithField-arXiv.html"
    dest.write_text(html)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
