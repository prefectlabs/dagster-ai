"""The reader should be able to run each Python example in a fresh interpreter."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
EXAMPLES = re.compile(
    r"^```python(?P<meta>[^\n]*)\n(?P<code>.*?)\n```"
    r"(?:\n\n```text Output\n(?P<output>.*?)\n```)?",
    flags=re.S | re.M,
)
PAGES = sorted(DOCS.rglob("*.mdx"))


def examples():
    for page in PAGES:
        for n, match in enumerate(EXAMPLES.finditer(page.read_text()), 1):
            yield pytest.param(page, match, id=f"{page.stem}-{n}")


@pytest.mark.parametrize(("page", "match"), list(examples()))
def test_example(page, match, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONTEXT_HOME", str(tmp_path))
    home = tmp_path / "home"
    home.mkdir()
    (home / "dagster.yaml").write_text("telemetry:\n  enabled: false\n")
    monkeypatch.setenv("DAGSTER_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    code = match["code"]
    for line in re.findall(r"\d+", match["meta"]):
        assert code.splitlines()[int(line) - 1].strip(), "Highlight an actual line"
    padded = "\n" * page.read_text().count("\n", 0, match.start("code")) + code
    exec(compile(padded, str(page), "exec"), {"__name__": "__main__"})
    if match["output"] is not None:
        assert capsys.readouterr().out.rstrip() == match["output"]


def test_quickstart_matches_file():
    quickstart = (DOCS / "start/extraction.mdx").read_text()
    code = list(EXAMPLES.finditer(quickstart))[-1]["code"]
    script = (ROOT / "example/quickstart.py").read_text()
    assert ast.dump(ast.parse(code)) == ast.dump(ast.parse(script))
    welcome = EXAMPLES.search((DOCS / "welcome.mdx").read_text())["code"]
    definitions = ast.parse(script)
    definitions.body.pop()
    definitions.body.pop(2)  # The introduction shows only the downstream asset.
    assert ast.dump(ast.parse(welcome)) == ast.dump(definitions)


def test_all_python_examples_collected():
    assert sum(1 for _ in examples()) == sum(p.read_text().count("```python") for p in PAGES)


def test_all_documentation_images_are_local_and_used():
    paths = {
        DOCS / name.lstrip("/")
        for page in PAGES
        for name in re.findall(r"!\[.+?\]\(([^)]+)\)", page.read_text())
    }
    assert paths == set((DOCS / "images").glob("*.png"))
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in paths)
