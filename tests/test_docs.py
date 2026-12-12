"""Run fenced Python in page order. Each page starts with a clean namespace."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).parents[1] / "docs"
PAGES = sorted(p for p in DOCS.rglob("*.mdx") if "```python" in p.read_text())


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page(page, tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_HOME", str(tmp_path))
    namespace = {"__name__": "docs_example"}
    for block in re.findall(r"```python\n(.*?)\n```", page.read_text(), flags=re.S):
        exec(compile(block, str(page), "exec"), namespace)
