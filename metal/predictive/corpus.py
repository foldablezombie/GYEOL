"""Rebuild the masked bodies and recover directed IDs before making new splits."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arithmetic"))
import prepare, content, tree

if __name__ == "__main__":
    src, d = map(Path, sys.argv[1:])
    prepare.main(src, d, directed=True)
    content.main(d)
    tree.build(d)
