"""Specialize the existing full-resolution WebGL viewer, leaving the public map untouched."""

from pathlib import Path
import sys, json, re

src = Path(__file__).resolve().parent


def build(folder):
    dataset = json.loads((folder / "map.json").read_text())
    # Author metadata can contain contact details. Omit them from the public HTML.
    for paper in dataset["papers"]:
        paper[3] = re.sub(r"\s*\([^()]*@[^()]*\)", "", paper[3])
        paper[3] = re.sub(r"\S+@\S+", "", paper[3]).strip()
    supplement = folder / "tensor.json"
    if supplement.exists():
        for tag, batch in json.loads(supplement.read_text()).items():
            if tag in dataset:
                old = dataset[tag]
                assert old["test"] == batch["test"] and old["train"] == batch["train"]
                batch["scores"].update(old["scores"])
                for seed, runs in old["seeds"].items():
                    assert batch["seeds"][seed]["G0"]["points"] == runs["E"]["points"]
                    batch["seeds"][seed].update(runs)
            dataset[tag] = batch
    movement = folder / "motion.json"
    if movement.exists():
        if not supplement.exists():
            raise ValueError("motion.json requires tensor.json")
        for tag, extra in json.loads(movement.read_text()).items():
            batch = dataset[tag]
            assert batch["test"] == extra["test"]
            batch["effects"] = extra["effects"]
            batch["rank"] = extra["rank"]
            batch["trace"] = extra["trace"]
            for seed, new in extra["seeds"].items():
                runs = batch["seeds"][seed]
                assert new["H0"]["credit"] == runs[batch["plan"]["auto"]]["credit"]
                runs.update(new)
            batch["scores"].update(extra["scores"])
    constraints = folder / "constraint.json"
    if constraints.exists():
        if not movement.exists():
            raise ValueError("constraint.json requires motion.json")
        grouped = json.loads(constraints.read_text())
        assert set(grouped) == {"random", "time", "strict"}
        for tag, extra in grouped.items():
            batch = dataset[tag]
            assert batch["test"] == extra["test"]
            batch["constraint"] = extra["constraint"]
            for seed, new in extra["seeds"].items():
                runs = batch["seeds"][seed]
                assert new["I6"] == new["I7"]
                for k, ref in [("I0", "H0"), ("I1", "H5")]:
                    for field in ("top", "credit", "loss", "points"):
                        assert new[k][field] == runs[ref][field], (tag, seed, k, field)
                runs.update(new)
            batch["scores"].update(extra["scores"])
    intrinsic = folder / "intrinsic.json"
    if intrinsic.exists():
        if not constraints.exists():
            raise ValueError("intrinsic.json requires constraint.json")
        grouped = json.loads(intrinsic.read_text())
        assert set(grouped) == {"random", "time", "strict"}
        for tag, extra in grouped.items():
            batch = dataset[tag]
            assert batch["test"] == extra.pop("test")
            scores = extra.pop("scores")
            for k, old in [("J0", "I0"), ("J1", "I7")]:
                for metric in ("archive_B", "r10", "event_bits", "mrr"):
                    assert abs(scores[k][metric] - batch["scores"][old][metric]) < 1e-9
            assert len(extra["frames"]) == 1 + len(extra["months"])
            assert extra["runs"]["J6"] == extra["runs"]["J7"]
            batch["intrinsic"] = extra
            batch["scores"].update(scores)
    relative = folder / "relative.json"
    if relative.exists():
        if not intrinsic.exists():
            raise ValueError("relative.json requires intrinsic.json")
        grouped = json.loads(relative.read_text())
        assert set(grouped) == {"random", "time", "strict"}
        for tag, extra in grouped.items():
            batch = dataset[tag]
            assert batch["test"] == extra.pop("test")
            scores = extra.pop("scores")
            for k, old in [("K0", "J0"), ("K1", "J7")]:
                for metric in ("archive_B", "r10", "event_bits", "mrr"):
                    assert abs(scores[k][metric] - batch["scores"][old][metric]) < 1e-9
            assert extra["runs"]["K6"] == extra["runs"]["K7"]
            batch["relative"] = extra
            batch["scores"].update(scores)
    refinement = folder / "refinement.json"
    if refinement.exists():
        if not relative.exists():
            raise ValueError("refinement.json requires relative.json")
        grouped = json.loads(refinement.read_text())
        assert set(grouped) == {"random", "time", "strict"}
        for tag, extra in grouped.items():
            batch = dataset[tag]
            assert batch["test"] == extra.pop("test")
            scores = extra.pop("scores")
            for k, old in [("L0", "K2"), ("L1", "K3"), ("L2", "K6")]:
                for metric in ("r10", "event_bits", "mrr"):
                    assert abs(scores[k][metric] - batch["scores"][old][metric]) < 1e-9
            assert extra["runs"]["L6"] == extra["runs"]["L7"]
            batch["refinement"] = extra
            batch["scores"].update(scores)
    activation = folder / "activation.json"
    if activation.exists():
        if not refinement.exists():
            raise ValueError("activation.json requires refinement.json")
        grouped = json.loads(activation.read_text())
        assert set(grouped) == {"random", "time", "strict"}
        for tag, extra in grouped.items():
            batch = dataset[tag]
            assert batch["test"] == extra.pop("test")
            scores = extra.pop("scores")
            for k, old in [("M0", "L4"), ("M1", "L6")]:
                for metric in ("r10", "event_bits", "mrr"):
                    assert abs(scores[k][metric] - batch["scores"][old][metric]) < 1e-9
            assert extra["runs"]["M6"] == extra["runs"]["M7"]
            batch["activation"] = extra
            batch["scores"].update(scores)
    emergence = folder / "emergence.json"
    if emergence.exists():
        if not activation.exists():
            raise ValueError("emergence.json requires activation.json")
        batch = dataset["strict"]
        extra = json.loads(emergence.read_text())
        assert batch["test"] == extra.pop("test")
        assert extra["runs"]["N6"] == extra["runs"]["N7"]
        for k in ("M2","M6","M7"):
            assert abs(extra["rows"][k]["r10"] - batch["scores"][k]["r10"]) < 1e-10
            assert extra["runs"].pop(k)["credit"] == batch["activation"]["runs"][k]["credit"]
        for k in extra["runs"]:
            batch["scores"][k] = dict(extra["rows"][k], rule_B=7, gpu_ms=None)
        batch["emergence"] = extra
    payload = json.dumps(dataset, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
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

    version = (src.parents[2] / "VERSION").read_text().strip()
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}", version):
        raise ValueError("Invalid GYEOL version")
    block("<title>", "<style>", f"<title>GYEOL v{version} · arXiv 논문우주 10,000</title>\n")
    switch("</style>", (src / "panel.css").read_text() + "</style>")
    panel = (src / "panel.html").read_text().replace("{{version}}", version)
    switch('<div class="top-hud">', panel + '<div class="top-hud">')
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
    switch(
        "'인용한 논문', '#7dd3fc'",
        "document.getElementById('links').value==='top'?'예측 상위 후보':'인용한 논문', '#7dd3fc'",
    )
    switch(
        "'이 논문을 인용한 논문', '#fcd34d'",
        "document.getElementById('links').value==='top'?'이 논문을 예측한 논문':'이 논문을 인용한 논문', '#fcd34d'",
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
            if((flags&16)!=0)col=vec3(1.0,0.32,0.23);
            if((flags&32)!=0)col=vec3(0.53,0.40,0.88);""",
        1,
    )
    switch(
        "float baseA = uAlphaScale * lenFade * erW * depthFade;",
        """float baseA = uAlphaScale * lenFade * erW * depthFade;
            if((flags&32)!=0) baseA *= 0.24;""",
    )
    switch(
        "gl.uniform1f(edgeLoc.uAlphaScale, hdrEnabled ? 0.095 : 0.068);",
        """gl.uniform1f(edgeLoc.uAlphaScale,document.getElementById('links').value==='train'?0.13:0.48);""",
    )
    switch(
        "    <script>\n      (() => {",
        '    <script type="application/json" id="experiment">'
        + payload
        + "</script>\n<script>\n"
        + (src / "adapter.js").read_text()
        + "\n      (() => {",
    )
    dest = folder.parent / "GYEOL-arXiv.html"
    # Standalone arXiv builds can link to the optional adjacent OpenAlex viewer.
    link = '<a class="pill-btn" id="transfer-link" href="openalex.html" style="color:#72e6ce;text-decoration:none">O0~O7 · 1.2만 편</a>'
    if not (folder.parent / "openalex.html").is_file():
        switch(link, "")
    if not (folder.parent / "predictive-space.html").is_file():
        switch('<a class="pill-btn" id="predictive-space-link" href="predictive-space.html" style="color:#72e6ce;text-decoration:none">4만 편 · 논문우주</a>', "")
    if not (folder.parent / "reproduction.html").is_file():
        switch('<a class="pill-btn" id="reproduction-link" href="reproduction.html" style="color:#72e6ce;text-decoration:none">T0~T7 · 4만 편</a>', "")
    if not (folder.parent / "states.html").is_file():
        switch('<a class="pill-btn" id="states-link" href="states.html" style="color:#72e6ce;text-decoration:none">S0~S7 · 4만 편</a>', "")
    if not (folder.parent / "adaptive.html").is_file():
        switch('<a class="pill-btn" id="adaptive-link" href="adaptive.html" style="color:#72e6ce;text-decoration:none">R0~R7 · 4만 편</a>', "")
    if not (folder.parent / "coding.html").is_file():
        switch('<a class="pill-btn" id="coding-link" href="coding.html" style="color:#72e6ce;text-decoration:none">Q0~Q7 · 4만 편</a>', "")
    if not (folder.parent / "repositories.html").is_file():
        switch('<a class="pill-btn" id="source-link" href="repositories.html" style="color:#72e6ce;text-decoration:none">P0~P7 · 4만 편</a>', "")
    dest.write_text(html)
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
