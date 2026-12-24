"""Optional Playwright test. Pass the viewer directory after generating the HTML."""

import json
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

path = Path(sys.argv[1]).resolve()
legacy = json.loads((path / "map.json").read_text())
extra = path / "tensor.json"
tensors = json.loads(extra.read_text()) if extra.exists() else {}
movement = path / "motion.json"
motion = json.loads(movement.read_text()) if movement.exists() else {}
extra_i = path / "constraint.json"
constraints = json.loads(extra_i.read_text()) if extra_i.exists() else {}
extra_j = path / "intrinsic.json"
intrinsic = json.loads(extra_j.read_text()) if extra_j.exists() else {}
extra_k = path / "relative.json"
relative = json.loads(extra_k.read_text()) if extra_k.exists() else {}
extra_l = path / "refinement.json"
refinement = json.loads(extra_l.read_text()) if extra_l.exists() else {}
extra_m = path / "activation.json"
activation = json.loads(extra_m.read_text()) if extra_m.exists() else {}
extra_n = path / "emergence.json"
emergence = json.loads(extra_n.read_text()) if extra_n.exists() else {}
errors = []

with sync_playwright() as pw:
    browser = pw.chromium.launch(
        headless=True,
        args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"],
    )
    page = browser.new_page(viewport={"width": 1280, "height": 850})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: errors.append(r.url[:80]) if r.url.startswith("http") else None)
    page.goto((path.parent / "GYEOL-arXiv.html").as_uri())

    def check():
        page.wait_for_function("document.body.dataset.ready==='yes'", timeout=15000)
        assert not errors, errors

    def change(id, value):
        page.evaluate(
            """([id,value]) => {
          const el=document.getElementById(id);el.value=value;
          el.dispatchEvent(new Event('change'));
        }""",
            [id, value],
        )
        check()

    def click(selector):
        page.locator(selector).evaluate("el=>el.click()")
        check()

    check()
    version = (Path(__file__).resolve().parents[3] / "VERSION").read_text().strip()
    assert f"v{version}" in page.title() and f"v{version}" in page.inner_text("#lab h1")
    if emergence:
        assert page.input_value("#series") == "emergence"
        assert page.inner_text("#shape").startswith("N2")
        assert "1,533" in page.inner_text("#legend")
        click("#evidence summary")
        assert "1,440" in page.inner_text("#evidence")
        click("#evidence summary")
        change("links", "test")
        change("series", "activation")
    if activation:
        assert page.input_value("#series") == "activation"
        assert page.inner_text("#shape").startswith("M7")
        click("#evidence summary")
        page.locator("#evidence input").fill("0")
        assert "2017년 10월" in page.inner_text("#evidence")
        click("#evidence summary")
        click("#effects summary")
        click("#effects button:nth-of-type(1)")
        assert page.input_value("#baseline") == "M5" and page.inner_text("#shape").startswith("M6")
        click("#effects summary")
        change("series", "refinement")
    if refinement:
        assert page.input_value("#series") == "refinement"
        assert page.inner_text("#shape").startswith("L7")
        click("#evidence summary")
        page.locator("#evidence input").fill("0")
        assert "2017년 10월" in page.inner_text("#evidence")
        click("#evidence summary")
        click("#effects summary")
        click("#effects button:nth-of-type(1)")
        assert page.input_value("#baseline") == "L3" and page.inner_text("#shape").startswith("L4")
        click("#effects summary")
        change("series", "relative")
    if relative:
        assert page.input_value("#series") == "relative"
        assert page.inner_text("#shape").startswith("K7")
        click("#evidence summary")
        assert page.locator("#evidence tr").count() == 5
        page.locator("#evidence input").fill("0")
        assert "2017년 10월" in page.inner_text("#evidence")
        click("#evidence summary")
        click("#effects summary")
        click("#effects button:nth-of-type(1)")
        assert page.input_value("#baseline") == "K1" and page.inner_text("#shape").startswith("K3")
        click("#effects summary")
        change("series", "intrinsic")
    if intrinsic:
        assert page.input_value("#series") == "intrinsic"
        assert page.inner_text("#shape").startswith("J7")
        for j in range(len(intrinsic["strict"]["frames"])):
            change("vintage", str(j))
        assert "사후" in page.inner_text("#month")
        change("vintage", "0")
        click("#effects summary")
        click("#effects button:nth-of-type(4)")
        assert page.input_value("#baseline") == "J3" and not page.is_visible("#timeline")
        click("#effects summary")
        change("series", "constraint")
    if constraints:
        assert page.input_value("#series") == "constraint"
        assert page.inner_text("#shape").startswith("I7")
        click("#sharing summary")
        assert "I6 → I7" in page.inner_text("#sharing")
        click("#sharing summary")
        click("#effects summary")
        click("#effects button:nth-of-type(5)")
        assert page.input_value("#baseline") == "I5"
        click("#effects summary")
        click("#example")
        page.wait_for_selector(".components summary")
        click(".components summary")
        assert page.locator(".components strong").count() == 4
        click("#ic-close")
        click("#split [data-key=random]")
        change("series", "motion")
    if motion:
        assert page.locator("#choices button").count() == 8
        click("#effects summary")
        click("#effects button:nth-child(4)")
        assert page.input_value("#baseline") == "H3"
        click("#effects summary")
        change("links", "gain")
        click("#example")
        page.wait_for_selector(".trajectory summary")
        click(".trajectory summary")
        page.locator(".trajectory input").fill("0")
        assert "25.0%" in page.inner_text(".trajectory")
        click("#ic-close")
        change("links", "test")
        change("series", "tensor")
    if tensors:
        assert page.inner_text("#r10") == "44.76%"
        click("#split [data-key=strict]")
        assert page.inner_text("#r10") == "16.10%" and "+86 B" in page.inner_text("#cost")
        for metric in ["net_B", "gpu_ms", "event_bits", "r10"]:
            change("metric", metric)
        for mode in ("train", "test", "hit", "miss", "drop", "gain"):
            change("links", mode)
        click("#example")
        page.wait_for_selector("#compare b")
        assert page.locator("#compare b").count() == 7
        click("#compare summary")
        assert page.locator("#compare details button").count() == 10
        click("#compare details button:first-of-type")
        click("#ic-close")
        change("links", "top")
        assert "2,730" in page.inner_text("#legend")
        click("#example")
        page.wait_for_selector("#compare b")
        click("#ic-close")
        change("links", "test")
    seen = 0
    for split in list(tensors) or ["random", "time"]:
        click("#split [data-key=" + split + "]")
        for seed in ("42", "43", "44"):
            change("seed", seed)
            tested = set()
            groups = ["tensor", "ablation"] if tensors else []
            if motion:
                groups.append("motion")
            if constraints:
                groups.append("constraint")
            if intrinsic:
                groups.append("intrinsic")
            if relative:
                groups.append("relative")
            if refinement:
                groups.append("refinement")
            if activation:
                groups.append("activation")
            if emergence and split == "strict":
                groups.append("emergence")
            if split != "strict":
                groups.append("classic")
            for mode in groups:
                if tensors:
                    change("series", mode)
                ds = {"classic": legacy, "motion": motion, "constraint": constraints}.get(
                    mode, tensors
                )
                keys = page.locator("#choices button").evaluate_all("a=>a.map(b=>b.dataset.key)")
                for key in keys:
                    if key in tested:
                        continue
                    click('#choices [data-key="' + key + '"]')
                    if mode == "emergence":
                        run = emergence["runs"][key]
                    elif mode == "activation":
                        run = activation[split]["runs"][key]
                    elif mode == "refinement":
                        run = refinement[split]["runs"][key]
                    elif mode == "relative":
                        run = (
                            constraints[split]["seeds"][seed]["I0"]
                            if key == "K0"
                            else relative[split]["runs"][key]
                        )
                    elif mode == "intrinsic":
                        ref = {"J0": "I0", "J1": "I7"}.get(key)
                        run = (
                            constraints[split]["seeds"][seed][ref]
                            if ref
                            else intrinsic[split]["runs"][key]
                        )
                    else:
                        run = ds[split]["seeds"][seed][key]
                    assert f'{run["r10"]:.2%}' in page.inner_text("#desc"), (split, key, seed)
                    assert (
                        page.evaluate(
                            "document.querySelector('canvas').getContext('webgl2').getError()"
                        )
                        == 0
                    )
                    tested.add(key)
                    seen += 1
            expected = set(legacy[split]["seeds"][seed]) if split != "strict" else set()
            if tensors:
                expected.update(tensors[split]["seeds"][seed])
            if motion:
                expected.update(motion[split]["seeds"][seed])
            if constraints:
                expected.update(constraints[split]["seeds"][seed])
            if intrinsic:
                expected.update(intrinsic[split]["scores"])
            if relative:
                expected.update(relative[split]["scores"])
            if refinement:
                expected.update(refinement[split]["scores"])
            if activation:
                expected.update(activation[split]["scores"])
            if emergence and split == "strict":
                expected.update(emergence["rows"])
            assert tested == expected, (tested, expected)
            print(split, seed, len(tested), "OK", flush=True)
    change("display", "exact")
    click("#axis-comm")
    page.fill("#search-input", "1710.06333")
    page.click(".search-item")
    page.wait_for_selector('a[href="https://arxiv.org/abs/1710.06333"]')
    click("#ic-close")
    page.set_viewport_size({"width": 390, "height": 780})
    page.reload()
    check()
    assert page.locator("#lab.collapsed").count() == 1
    page.click("#fold")
    assert page.evaluate("document.getElementById('lab').getBoundingClientRect().right<innerWidth")
    page.click("#example")
    page.wait_for_selector("#compare b")
    assert not errors, errors
    print("PASS", seen, "model/split/seed combinations", flush=True)
    browser.close()
