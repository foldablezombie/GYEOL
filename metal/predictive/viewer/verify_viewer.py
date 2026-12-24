"""Optional Chromium integration check. Run with Playwright and the bundle directory."""

import sys
from playwright.sync_api import sync_playwright
from pathlib import Path
import json

path = Path(sys.argv[1]).resolve()
data = json.loads((path / "map.json").read_text())
errors = []
with sync_playwright() as pw:
    browser = pw.chromium.launch(
        headless=True,
        args=["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"],
    )
    page = browser.new_page(viewport={"width": 820, "height": 700})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: errors.append(r.url[:80]) if r.url.startswith("http") else None)
    page.goto((path.parent / "ArithField-arXiv.html").as_uri())

    def check():
        page.wait_for_function("document.body.dataset.ready==='yes'", timeout=15000)
        page.evaluate("()=>new Promise(r=>requestAnimationFrame(()=>r(true)))")
        assert not errors, errors

    check()
    for split in ("random", "time"):
        page.locator("#split [data-key=" + split + "]").evaluate("el=>el.click()")
        check()
        for seed in ("42", "43", "44"):
            page.select_option("#seed", seed)
            check()
            for k, run in data[split]["seeds"][seed].items():
                page.locator("#choices [data-key=" + k + "]").evaluate("el=>el.click()")
                check()
                assert f'{run["r10"]:.2%}' in page.inner_text("#desc"), k
                assert (
                    page.evaluate(
                        "document.querySelector('canvas').getContext('webgl2').getError()"
                    )
                    == 0
                )
            print(split, seed, "OK", flush=True)
    page.select_option("#display", "exact")
    for mode in ("test", "hit", "miss", "train"):
        page.select_option("#links", mode)
        check()
        print(page.inner_text("#legend"), flush=True)
    page.select_option("#links", "test")
    page.locator("#example").evaluate("el=>el.click()")
    page.wait_for_selector("#compare b")
    assert page.locator("#compare b").count() == 8
    page.locator("#ic-close").evaluate("el=>el.click()")
    page.locator("#axis-comm").evaluate("el=>el.click()")
    page.fill("#search-input", "1710.06333")
    page.click(".search-item")
    page.wait_for_selector('a[href="https://arxiv.org/abs/1710.06333"]')
    assert not errors, errors
    print("PASS", page.inner_text("#ic-title"))
    browser.close()
