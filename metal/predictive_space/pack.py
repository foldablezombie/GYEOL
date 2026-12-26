"""Bundle only the assets and downloads used by the AA paper map."""

import base64
import re
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = root / "data-local/experiments/arxiv-pred"
page = (root / "predictive-space.html").read_text()


def inline_script(match):
    text = (root / match[1]).read_text()
    assert "</script" not in text.lower()
    return f"<script>{text}</script>"


page = re.sub(
    r'<link rel="stylesheet" href="(metal/[^"]+\.css)">',
    lambda m: f"<style>{(root / m[1]).read_text()}</style>",
    page,
)
page = re.sub(
    r'href="(metal/[^"]+\.csv)"',
    lambda m: 'href="data:text/csv;base64,'
    + base64.b64encode((root / m[1]).read_bytes()).decode()
    + '"',
    page,
)
page = page.replace('href="index.html"', 'href="https://github.com/foldablezombie/GYEOL"')
page = re.sub(r'<script src="(metal/[^"]+\.js)"></script>', inline_script, page)
assert 'href="metal/' not in page and 'src="metal/' not in page
out.mkdir(exist_ok=True, parents=True)
(out / "predictive-space.html").write_text(page)
