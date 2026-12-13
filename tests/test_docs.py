"""The reader should be able to run each Python example in a fresh interpreter."""

import ast
import json
import re
import runpy
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import dagster as dg
import pytest

from dagster_ai import AI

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
    monkeypatch.chdir(tmp_path)
    code = match["code"]
    for line in re.findall(r"\d+", match["meta"]):
        assert code.splitlines()[int(line) - 1].strip(), "Highlight an actual line"
    padded = "\n" * page.read_text().count("\n", 0, match.start("code")) + code
    exec(compile(padded, str(page), "exec"), {"__name__": "__main__"})
    if match["output"] is not None:
        assert capsys.readouterr().out.rstrip() == match["output"]


def test_daily_schedule_selects_the_previous_day():
    guide = (DOCS / "dagster/automation.mdx").read_text()
    namespace = {}
    exec(EXAMPLES.search(guide)["code"], namespace)
    schedule = namespace["defs"].resolve_schedule_def("daily_topics_schedule")
    assert schedule.cron_schedule == "0 1 * * *"
    context = dg.build_schedule_context(
        scheduled_execution_time=datetime(2025, 1, 3, 1, tzinfo=UTC)
    )
    tick = schedule.evaluate_tick(context)
    assert [request.partition_key for request in tick.run_requests] == ["2025-01-02"]


def test_partitioned_component_uses_documented_registry(tmp_path, monkeypatch):
    """Load the published registry and YAML the same way a Dagster project does."""
    from importlib import import_module

    guide = (DOCS / "dagster/partitions.mdx").read_text()
    registry = list(EXAMPLES.finditer(guide))[-1]["code"]
    component = re.search(r"```yaml[^\n]*\n(.*?)```", guide, re.S)[1]
    package = tmp_path / "partition_example"
    folder = package / "defs" / "topics"
    folder.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "defs" / "__init__.py").touch()
    (package / "dagster_ai_registry.py").write_text(registry)
    (folder / "defs.yaml").write_text(component)
    monkeypatch.syspath_prepend(str(tmp_path))
    definitions = import_module("partition_example.defs")
    accounts = import_module("partition_example.dagster_ai_registry").accounts
    tree = dg.ComponentTree.from_module(definitions, project_root=package)

    @dg.asset(partitions_def=accounts)
    def tickets(context):
        return [{"question": "Billing", "id": context.partition_key}]

    run = dg.materialize_to_memory(
        [tickets, *tree.build_defs().assets],
        resources={"ai": AI(decision_model="fixture:decisions-v1")},
        partition_key="juniper",
    )
    assert run.output_for_node("ticket_topics") == [
        {"question": "Billing", "id": "juniper", "topics": ["billing"]}
    ]


def test_quickstart_matches_file():
    quickstart = (DOCS / "start/extraction.mdx").read_text()
    code = list(EXAMPLES.finditer(quickstart))[-1]["code"]
    script = (ROOT / "example/quickstart.py").read_text()
    assert ast.dump(ast.parse(code)) == ast.dump(ast.parse(script))


@pytest.mark.parametrize(
    "page", [DOCS / "welcome.mdx", ROOT / "README.md"], ids=["welcome", "readme"]
)
def test_first_example_with_an_existing_asset(page):
    """Run the published example exactly as a reader adding assets to a project would."""
    namespace = {}
    code = EXAMPLES.search(page.read_text())["code"]
    exec(compile(code, str(page), "exec"), namespace)

    @dg.asset
    def tickets():
        return ["Does pricing include a security review?", "Where is my billing history?"]

    ai = AI(decision_model="fixture:decisions-v1", embedding_model="fixture:tickets-v1")
    result = dg.materialize_to_memory(
        [tickets, namespace["ticket_topics"], namespace["ticket_embeddings"]],
        resources={"ai": ai},
    )
    assert result.output_for_node("ticket_topics") == [["pricing", "security"], ["billing"]]
    vectors = result.output_for_node("ticket_embeddings")
    query = ai.embed("past invoices", input_type="query")
    assert vectors[1].similarity(query) > vectors[0].similarity(query)
    for name in ("ticket_topics", "ticket_embeddings"):
        metadata = result.asset_materializations_for_node(name)[0].metadata
        assert metadata["ai/model_calls"].value == 2
        assert metadata["ai/generation_calls"].value == 0


def test_readme_paths_resolve():
    readme = (ROOT / "README.md").read_text()
    for url in re.findall(r"\]\(([^)]+)\)", readme):
        if not url.startswith("http"):
            assert (ROOT / url.split("#")[0]).is_file(), url


def test_all_python_examples_collected():
    assert sum(1 for _ in examples()) == sum(p.read_text().count("```python") for p in PAGES)


def test_all_documentation_images_are_local_and_used():
    paths = {
        DOCS / name.lstrip("/")
        for page in PAGES
        for name in re.findall(r"!\[.+?\]\(([^)]+)\)", page.read_text())
    }
    assert paths == {p for p in (DOCS / "images").iterdir() if p.suffix in {".png", ".svg"}}
    for path in paths:
        if path.suffix == ".svg":
            assert ET.parse(path).getroot().tag == "{http://www.w3.org/2000/svg}svg"
        else:
            assert path.read_bytes().startswith(b"\x89PNG")


def test_ai_operation_navigation_matches_alphabetical_overview():
    config = json.loads((DOCS / "docs.json").read_text())
    groups = config["navigation"]["anchors"][0]["groups"]
    pages = next(g["pages"] for g in groups if g["group"] == "AI operations")
    overview = (DOCS / "functions/overview.mdx").read_text()
    links = re.findall(r"^\| \[`(\w+)`\]\(/([^)]+)\)", overview, re.M)
    assert links == sorted(links)
    assert pages == ["functions/overview", *(path for _, path in links)]
    for page in pages:
        frontmatter = (DOCS / f"{page}.mdx").read_text().split("---")[1]
        assert "icon:" in frontmatter, page


def test_operation_guides_and_indexes_agree_on_model_requirements():
    overview = (DOCS / "functions/overview.mdx").read_text()
    readme = (ROOT / "README.md").read_text()
    roles = {"llm", "decision model", "embedding model", "local rules"}

    def model_roles(text):
        return {role for role in roles if role in text.lower()}

    links = re.findall(r"^\| \[`(\w+)`\]\(/([^)]+)\)", overview, re.M)
    assert links
    for name, path in links:
        page = (DOCS / f"{path}.mdx").read_text()
        badges = " ".join(re.findall(r"<Badge [^>]+>([^<]+)</Badge>", page))
        expected = model_roles(badges)
        assert expected, name
        for index in (overview, readme):
            row = next(line for line in index.splitlines() if line.startswith(f"| [`{name}`]"))
            assert model_roles(row.split("|")[-2]) == expected, name


def test_incident_brief_demo_matches_documented_output(capsys):
    demo = runpy.run_path(str(ROOT / "example/incident_brief.py"), run_name="__main__")
    dg.Definitions.validate_loadable(demo["defs"])
    guide = (DOCS / "functions/prompt.mdx").read_text()
    assert f"```text Output\n{capsys.readouterr().out}```" in guide


def test_generated_ticket_demo_matches_guide(capsys):
    demo = runpy.run_path(str(ROOT / "example/synthetic_tickets.py"), run_name="__main__")
    dg.Definitions.validate_loadable(demo["defs"])
    guide = (DOCS / "functions/generate.mdx").read_text()
    assert f"```text Output\n{capsys.readouterr().out}```" in guide
