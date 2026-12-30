"""The reader should be able to run each Python example in a fresh interpreter."""

import ast
import inspect
import json
import re
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

import dagster as dg
import pytest
from model_doubles import Specialists, TicketEmbedder
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from dagster_ai import AI
from dagster_ai.adapters import PydanticEmbedder
from dagster_ai.models.remote import Remote
from dagster_ai.routing import ANTHROPIC, EMBEDDING, OPENAI

pytestmark = pytest.mark.usefixtures("test_bindings", "example_provider")


ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
EXAMPLES = re.compile(
    r"^```python(?P<meta>[^\n]*)\n(?P<code>.*?)\n```"
    r"(?:\n\n```text Output\n(?P<output>.*?)\n```)?",
    flags=re.S | re.M,
)
PAGES = sorted(DOCS.rglob("*.mdx"))
OPERATION_LINK = re.compile(r"^\| \[`(\w+)`\]\(/([^)]+)\)", re.M)


async def prompt_example(messages, info):
    """Exercise the actual functions and return types in the prompt guide offline."""
    if info.function_tools and info.function_tools[0].name == "lookup_project":
        assert any(t.kind == "web_search" for t in info.model_request_parameters.native_tools)
        last = messages[-1].parts[0]
        if isinstance(last, ToolReturnPart):
            part = ToolCallPart(info.output_tools[0].name, {"response": [last.content]})
        else:
            part = ToolCallPart("lookup_project", {"name": "Dagster"})
    elif info.function_tools:
        last = messages[-1].parts[0]
        if isinstance(last, ToolReturnPart):
            part = ToolCallPart(
                info.output_tools[0].name, {"scheduled": last.content, "message": "On its way"}
            )
        else:
            part = ToolCallPart("ship_date", {"order_id": "A102"})
    elif info.output_tools:
        content = messages[0].parts[0].content
        # A task without separate input names the project in its instructions.
        project = json.loads(content)["text"] if content.startswith("{") else "Dagster"
        slug = project.lower().replace(" ", "-")
        topics = {
            "dagster": ["release", "guide", "assets", "testing", "schedules"],
            "prefect": [],
            "fastmcp": ["news", "tips"],
        }
        posts = [
            dict(
                title=f"{project} {topic}",
                url=f"https://example.org/{slug}/{topic}",
                published="2026-05-03",
                summary=topic,
            )
            for topic in topics[slug]
        ]
        part = ToolCallPart(info.output_tools[0].name, {"response": posts})
    else:
        return ModelResponse(parts=[TextPart("1.0.0")])
    return ModelResponse(parts=[part])


def expected_output(match):
    """Short examples show the result alongside print(). Longer ones use an Output block."""
    if match["output"] is not None:
        return match["output"]
    inline = re.search(r"^ *print\(.*\)  # (.+)$", match["code"], re.M)
    return inline[1] if inline else None


def examples():
    for page in PAGES:
        for n, match in enumerate(EXAMPLES.finditer(page.read_text()), 1):
            yield pytest.param(page, match, id=f"{page.stem}-{n}")


@pytest.mark.parametrize(("page", "match"), list(examples()))
def test_example(page, match, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = match["code"]
    if page.stem in {"basics", "prompt"}:
        infer = models.infer_model

        def local(model, *args, **kwargs):
            if model == OPENAI:
                return FunctionModel(prompt_example)
            return infer(model, *args, **kwargs)

        monkeypatch.setattr(models, "infer_model", local)
    highlights = re.findall(r"\{([0-9, -]+)\}", match["meta"])
    for line in re.findall(r"\d+", " ".join(highlights)):
        assert code.splitlines()[int(line) - 1].strip(), "Highlight an actual line"
    padded = "\n" * page.read_text().count("\n", 0, match.start("code")) + code
    namespace = {"__name__": "__main__"}
    exec(compile(padded, str(page), "exec"), namespace)
    if page.stem == "prompt" and "packages" in namespace:
        assert namespace["packages"] == ["dagster"]
    if page.stem == "prompt" and "ShippingReply" in namespace:
        assert namespace["reply"].scheduled.isoformat() == "2026-06-18"
    if page.stem == "prompt" and "announcements" in namespace:
        run = dg.materialize_to_memory(
            [namespace["projects"], namespace["posts"], namespace["announcements"]],
            resources={"ai": namespace["ai"]},
        )
        posts = run.output_for_node("posts")
        assert len(posts) == 7
        assert posts.inputs() == ["Dagster"] * 5 + ["FastMCP"] * 2
        assert all(isinstance(post, namespace["Post"]) for post in posts.outputs())
        decisions = run.output_for_node("announcements")
        assert decisions.inputs() == posts.outputs()
        assert all(isinstance(answer, bool) for answer in decisions.outputs())
        assert [str(post.url) for post in decisions.inputs()] == [
            "https://example.org/dagster/release",
            "https://example.org/dagster/guide",
            "https://example.org/dagster/assets",
            "https://example.org/dagster/testing",
            "https://example.org/dagster/schedules",
            "https://example.org/fastmcp/news",
            "https://example.org/fastmcp/tips",
        ]
    if "local_embedder" in namespace:
        calls = []

        def encode(texts):
            calls.append(texts)
            return [[float(len(t))] for t in texts]

        class LocalAI(AI):
            def adapters(self):
                return {"local": namespace["local_embedder"](encode, "v1")}

        ai = LocalAI(models=["local"], concurrency=1)
        inputs = ["one", "two"]
        assert len(ai.embed.map(inputs)) == 2
        assert len(ai.embed.map(inputs, input_type="query")) == 2
        assert calls == [inputs, ["one"], ["two"]]
    if "parcel_masks" in namespace or "count_frames" in namespace:
        frame = tmp_path / "parcel.jpg"
        frame.write_bytes(b"encoded photo")
        ai = AI(models=["fixture:specialists-v1"])
        if "parcel_masks" in namespace:
            namespace["parcel_masks"](ai, frame)
        else:
            namespace["count_frames"](ai, [frame, frame])
    output = expected_output(match)
    if output is not None:
        assert capsys.readouterr().out.rstrip() == output


def test_documentation_navigation():
    config = json.loads((DOCS / "docs.json").read_text())

    def flatten(pages):
        for entry in pages:
            if isinstance(entry, str):
                source = (DOCS / f"{entry}.mdx").read_text()
                assert re.search(r"^icon: .+", source.split("---")[1], re.M), entry
                yield entry
            else:
                assert entry["icon"]
                yield from flatten(entry["pages"])

    sections = config["navigation"]["groups"]
    assert all("icon" not in section for section in sections)
    pages = [page for section in sections for page in flatten(section["pages"])]
    expected = [
        path.relative_to(DOCS).with_suffix("").as_posix()
        for path in PAGES
        if not path.is_relative_to(DOCS / "snippets")
    ]
    assert sorted(pages) == sorted(expected)

    for redirect in config["redirects"]:
        assert redirect["source"].lstrip("/") not in pages
        path, _, anchor = redirect["destination"].lstrip("/").partition("#")
        assert path in pages, redirect
        if anchor:
            source = (DOCS / f"{path}.mdx").read_text()
            headings = re.findall(r"^#+ (.+)$", source, re.M)
            assert anchor in {h.lower().replace(" ", "-") for h in headings}, redirect


def test_partitioned_component_uses_documented_registry(tmp_path, monkeypatch):
    """Load the published registry and YAML the same way a Dagster project does."""
    from importlib import import_module

    guide = (DOCS / "dagster/catalog.mdx").read_text().split("## Account partitions")[1]
    registry = EXAMPLES.search(guide)["code"]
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


def test_welcome_pipeline_matches_python_operations():
    page = DOCS / "welcome.mdx"
    assert "Component" not in page.read_text()
    operations, pipeline = EXAMPLES.finditer(page.read_text())
    eager, dagster = {}, {}
    exec(compile(operations["code"], str(page), "exec"), eager)
    exec(compile(pipeline["code"], str(page), "exec"), dagster)
    run = dagster["defs"].resolve_implicit_global_asset_job_def().execute_in_process()
    assert "sam@example.com" not in eager["redacted"]
    assert eager["orders"] == [4821]
    assert eager["team"] == "Billing"
    assert eager["summary"] == "Duplicate charge"
    for name, operation in (
        ("redact", "redact"),
        ("team", "classify"),
        ("orders", "extract"),
        ("summary", "summarize"),
    ):
        assert run.output_for_node(name) == eager["redacted" if name == "redact" else name]
        assert dagster[name].dependency_keys == {
            dg.AssetKey("email" if name == "redact" else "redact")
        }
        event = run.asset_materializations_for_node(name)[0]
        assert event.metadata["ai/operations"].value == operation
    assert dagster["support_ticket"].dependency_keys == {
        dg.AssetKey(key) for key in ("team", "orders", "summary")
    }
    assert run.output_for_node("support_ticket") == eager["support_ticket"]


@pytest.mark.parametrize(
    ("operation", "input_name", "outputs"),
    [
        ("sentiment", "review", ["tone", "rating"]),
        ("rank", "titles", ["best_matches"]),
        ("estimate", "invoice", ["days"]),
        ("forecast", "orders", ["next_days"]),
        ("locate", "terms", ["matches"]),
        ("parse", "pdf", ["document"]),
        ("segment", "photo", ["masks"]),
        ("track", "frames", ["tracks"]),
    ],
)
def test_operation_asset_examples(operation, input_name, outputs, tmp_path, monkeypatch):
    """Compare the Python, asset, and Component examples in each guide."""
    import yaml

    import dagster_ai
    from dagster_ai import Image

    monkeypatch.chdir(tmp_path)
    page = DOCS / f"functions/{operation}.mdx"
    standalone, shortcut, direct = EXAMPLES.finditer(page.read_text().split("</Tabs>", 1)[0])
    ns = {}
    exec(compile(standalone["code"], str(page), "exec"), ns)
    if operation in {"segment", "track"}:
        ai = AI(models=["fixture:specialists-v1"])
        photo = Image(b"encoded photo")
        sample = photo if operation == "segment" else [photo, photo]
        expected = [getattr(ai, operation)(sample, "parcel")]
    else:
        ai, sample = ns["ai"], ns[input_name]
        expected = [ns[key] for key in outputs]

    @dg.asset(name=input_name)
    def upstream():
        return sample

    for example in (shortcut, direct):
        definitions = {}
        exec(compile(example["code"], str(page), "exec"), definitions)
        assets = [definitions[key] for key in outputs]
        assert all(asset.dependency_keys == {upstream.key} for asset in assets)
        run = dg.materialize_to_memory([upstream, *assets], resources={"ai": ai})
        assert [run.output_for_node(key) for key in outputs] == expected

    tabs = page.read_text().split("</Tabs>", 1)[0]
    spec = yaml.safe_load(re.search(r"```yaml inline\n(.*?)```", tabs, re.S)[1])
    cls = getattr(dagster_ai, spec["type"].removeprefix("dagster_ai."))
    component = cls.resolve_from_dict(spec["attributes"])
    column = getattr(component, "input_column", None)
    if operation == "rank":
        sample = [{column: title} for title in sample]
        expected = [[{column: title} for title in expected[0]]]
    elif column:
        sample = [{column: sample}]

    @dg.asset(key=component.upstream_asset_key)
    def source():
        return sample

    [asset] = component.build_defs(dg.ComponentTree.for_test().load_context).assets
    run = dg.materialize_to_memory([source, asset], resources={"ai": ai})
    result = run.output_for_node(asset.op.name)
    if operation == "sentiment":
        assert result[0]["tone"] == expected[0]
    elif operation == "estimate":
        days = expected[0]
        assert result == [
            {column: ns[input_name], "days": days.median, "p10": days.p10, "p90": days.p90}
        ]
    else:
        assert result == expected[0]


def test_match_guide_tabs():
    """Compare the Python, asset, and Component examples, which read two inputs."""
    import yaml

    from dagster_ai import MatchComponent

    page = (DOCS / "functions/match.mdx").read_text().split("</Tabs>", 1)[0]
    standalone, shortcut, direct = EXAMPLES.finditer(page)
    ns = {}
    exec(standalone["code"], ns)
    assert ns["vendor"] == "Amazon Web Services"

    @dg.asset
    def charge():
        return ns["charge"]

    @dg.asset
    def vendors():
        return ns["vendors"]

    for example in (shortcut, direct):
        definitions = {}
        exec(example["code"], definitions)
        matched = definitions["vendor"]
        assert matched.dependency_keys == {charge.key, vendors.key}
        run = dg.materialize_to_memory([charge, vendors, matched], resources={"ai": AI()})
        assert run.output_for_node("vendor") == ns["vendor"]

    spec = yaml.safe_load(re.search(r"```yaml inline\n(.*?)```", page, re.S)[1])
    component = MatchComponent.resolve_from_dict(spec["attributes"])
    assets = component.build_defs(dg.ComponentTree.for_test().load_context).assets

    @dg.asset(name="charges")
    def charge_rows():
        return [{"memo": ns["charge"]}]

    @dg.asset(name="vendors")
    def vendor_rows():
        return [{"name": text} for text in ns["vendors"]]

    run = dg.materialize_to_memory([charge_rows, vendor_rows, *assets], resources={"ai": AI()})
    [row] = run.output_for_node("matched_charges")
    assert row["vendor"] == ns["vendor"]


def readme_example(heading):
    section = (ROOT / "README.md").read_text().split(f"{heading}\n")[1]
    match = EXAMPLES.search(section)
    assert match
    return match["code"]


def test_readme_python_operations(capsys):
    page = ROOT / "README.md"
    text = page.read_text()
    example = EXAMPLES.search(text)
    namespace = {}
    exec(compile(example["code"], str(page), "exec"), namespace)
    assert "sam@example.com" not in namespace["redacted"]
    assert namespace["support_ticket"] == {
        "team": "Billing",
        "orders": [4821],
        "summary": "Duplicate charge",
    }
    assert f"```text\n{capsys.readouterr().out}```" in text


@pytest.mark.parametrize("filename", ["ticket.py", "shortcut.py"])
def test_asset_guide_standalone_examples(filename):
    page = DOCS / "dagster/assets.mdx"
    code = next(m["code"] for m in EXAMPLES.finditer(page.read_text()) if filename in m["meta"])
    namespace = {}
    exec(compile(code, filename, "exec"), namespace)
    run = namespace["defs"].resolve_implicit_global_asset_job_def().execute_in_process()
    assert run.output_for_node("ticket_owner") == "billing"
    assert namespace["ticket_owner"].dependency_keys == {dg.AssetKey("ticket")}
    events = run.get_asset_materialization_events()
    assert [event.asset_key for event in events] == [
        dg.AssetKey("ticket"),
        dg.AssetKey("ticket_owner"),
    ]
    event = run.asset_materializations_for_node("ticket_owner")[0]
    expected = "classify" if filename == "shortcut.py" else "classify, redact"
    assert event.metadata["ai/operations"].value == expected
    kinds = next(iter(namespace["ticket_owner"].specs)).kinds
    assert kinds == ({"AI"} if filename == "shortcut.py" else set())


def test_readme_agent_example(monkeypatch):
    posts = [
        {"title": f"Post {n}", "url": f"https://example.org/{n}", "published": "2026-05-03"}
        for n in range(5)
    ]

    async def respond(messages, info):
        assert any(t.kind == "web_search" for t in info.model_request_parameters.native_tools)
        assert "official Dagster blog" in str(messages[0])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"response": posts})])

    monkeypatch.setattr(models, "infer_model", lambda *_, **__: FunctionModel(respond))
    code = readme_example("## Agents and research")
    namespace = {"__name__": "__main__"}
    exec(compile(code, "README.md", "exec"), namespace)
    assert len(namespace["posts"]) == 5
    assert all(isinstance(post, namespace["Post"]) for post in namespace["posts"])


def test_readme_dagster_example():
    namespace = {}
    exec(compile(readme_example("## Native Dagster support"), "README.md", "exec"), namespace)
    run = namespace["defs"].resolve_implicit_global_asset_job_def().execute_in_process()
    assert run.output_for_node("support_ticket") == {
        "team": "Billing",
        "orders": [4821],
        "summary": "Duplicate charge",
    }


def test_mapped_assets_with_an_existing_asset():
    """Mapped shortcuts can refer to an asset defined elsewhere by its key."""
    key = dg.AssetKey("tickets")
    ticket_topics = AI.asset.label.map(
        key, ["billing", "pricing", "security"], name="ticket_topics"
    )
    ticket_embeddings = AI.asset.embed.map(key, name="ticket_embeddings")

    @dg.asset
    def tickets():
        return ["Does pricing include a security review?", "Where is my billing history?"]

    ai = AI(decision_model="fixture:decisions-v1", embedding_model="fixture:tickets-v1")
    result = dg.materialize_to_memory(
        [tickets, ticket_topics, ticket_embeddings],
        resources={"ai": ai},
    )
    assert result.output_for_node("ticket_topics").outputs() == [
        ["pricing", "security"],
        ["billing"],
    ]
    vectors = result.output_for_node("ticket_embeddings").outputs()
    query = ai.embed("past invoices", input_type="query")
    assert vectors[1].similarity(query) > vectors[0].similarity(query)
    for name in ("ticket_topics", "ticket_embeddings"):
        metadata = result.asset_materializations_for_node(name)[0].metadata
        assert metadata["ai/model_calls"].value == 2
        assert metadata["ai/generation_calls"].value == 0


def test_readme_links_work_outside_the_repository():
    """PyPI shows the README, so every link is absolute and points at a real file."""
    sources = {
        "https://dagster-ai.mintlify.site/": ("docs/", ".mdx"),
        "https://github.com/prefectlabs/dagster-ai/blob/main/": ("", ""),
        "https://raw.githubusercontent.com/prefectlabs/dagster-ai/main/": ("", ""),
    }
    for url in re.findall(r"\]\(([^)]+)\)", (ROOT / "README.md").read_text()):
        assert url.startswith(("https://", "http://localhost")), url
        address, _, anchor = url.partition("#")
        for site, (folder, suffix) in sources.items():
            if address.startswith(site):
                target = ROOT / f"{folder}{address.removeprefix(site)}{suffix}"
                assert target.is_file(), url
                if anchor:
                    headings = re.findall(r"^#+ (.+)$", target.read_text(), re.M)
                    assert anchor in {h.lower().replace(" ", "-") for h in headings}, url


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


def sidebar():
    groups = json.loads((DOCS / "docs.json").read_text())["navigation"]["groups"]
    return {group["group"]: group["pages"] for group in groups}


def test_operation_families_match_sidebar_and_readme():
    from dagster_ai.routing import OPERATIONS

    overview = (DOCS / "functions/overview.mdx").read_text()
    readme = (ROOT / "README.md").read_text()
    seen = []
    index, prompt, *families = sidebar()["Operations"]
    assert index == "functions/overview"
    assert prompt == "functions/prompt"
    sections = [("Prompt", [prompt]), *((f["group"], f["pages"]) for f in families)]
    for title, sidebar_pages in sections:
        section = overview.split(f"## {title}\n")[1].split("\n## ")[0]
        links = OPERATION_LINK.findall(section)
        pages = [path for _, path in links]
        if title == "Specialized operations":
            from dagster_ai.routing import SPECIALISTS

            # Embeddings require a dedicated model even when the client selects it by default.
            assert {name for name, _ in links} == SPECIALISTS | {"embed"}
        row = next(line for line in readme.splitlines() if line.startswith(f"| {title} |"))
        assert pages == sidebar_pages, title
        for name, path in links:
            assert f"[`{name}`](https://dagster-ai.mintlify.site/{path})" in row
            assert callable(getattr(AI, name).map)
            seen.append(name)
    assert sorted(seen) == sorted(OPERATIONS)


@pytest.mark.parametrize(
    ("name", "page"), OPERATION_LINK.findall((DOCS / "functions/overview.mdx").read_text())
)
def test_operation_guide_layout(name, page):
    guide = (DOCS / f"{page}.mdx").read_text()
    frontmatter = guide.split("---")[1]
    assert "icon:" in frontmatter
    assert f'title: "{name.capitalize()}"' in frontmatter
    assert "description:" not in frontmatter
    intro = guide.split("## How it works")[0]
    example = EXAMPLES.search(intro)
    assert example and expected_output(example)
    assert example["meta"].strip().startswith("inline ")
    illustration = re.search(r'import \{ (\w+).*? \} from "/(snippets/[\w-]+.mdx)"', intro)
    assert illustration
    assert f"export const {illustration[1]} " in (DOCS / illustration[2]).read_text()
    content = re.sub(r"^import .*", "", intro.split("---", 2)[2], flags=re.M).strip()
    assert content.startswith(f"<{illustration[1]}")
    explanation = content.split("/>", 1)[1].split("<Tabs", 1)[0].strip()
    assert explanation.startswith(f"`ai.{name}`")

    assert 'import { OperationCard, PythonParameters } from "/snippets/operation.mdx"' in intro
    assert "<Tabs sync={false}>" in intro
    tabs = re.findall(r'<Tab title="([^"]+)">', intro)
    assert tabs[:2] == ["Python", "Dagster asset"]
    asset_tab = intro.split('<Tab title="Dagster asset">', 1)[1].split("</Tab>", 1)[0]
    assert "<Accordion" not in asset_tab
    shortcut, direct = EXAMPLES.finditer(asset_tab)
    assert shortcut["meta"].strip() == "The asset shortcut"
    assert direct["meta"].strip() == "Using the AI resource directly"
    assert f"AI.asset.{name}(" in shortcut["code"]
    assert "@dg.asset" in direct["code"] and "ai: AI" in direct["code"]
    assert f"ai.{name}(" in direct["code"]
    assert "Component" in explanation
    assert tabs == ["Python", "Dagster asset", "Dagster Component"]
    assert f'<ComponentKeys operation="{name}" />' in intro

    card = intro.split("## API reference", 1)[1].strip()
    assert "<PythonParameters>" in card
    factory = inspect.signature(getattr(AI.asset, name))
    # Generative operations take data only when mapped, so their card describes context.
    over = vars(AI)[name].over
    input_key = over if over in factory.parameters else "context"
    optional = factory.parameters[input_key].default is None
    has_description = "description" not in inspect.signature(getattr(AI, name)).parameters
    assert (
        f'<AssetParameters operation="{name}" input="{input_key}" '
        f"optional={{{str(optional).lower()}}} hasDescription={{{str(has_description).lower()}}} />"
    ) in card
    assert card.startswith("<OperationCard") and card.endswith("</OperationCard>")
    assert re.search(r'model="[^"]+"', card)
    signatures = re.findall(r'(?:signature|alternate)="([^"]+) → ([^"]+)"', card)
    assert len(signatures) == 1 + card.count("alternate=")
    for inputs, result in signatures:
        # The card shows composable types. Argument names and defaults belong in Parameters.
        assert not re.search(r"[()=:]", inputs + result)
        ast.parse(inputs, mode="eval")
        ast.parse(result, mode="eval")
    lines = example["code"].splitlines()
    calls = [
        node
        for node in ast.walk(ast.parse(example["code"]))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == f"ai.{name}"
    ]
    assert calls
    first = min(call.lineno for call in calls)
    assert first > 1 and not lines[first - 2].strip(), "Set the operation apart from setup"
    highlighted = {
        i
        for start, end in re.findall(r"(\d+)(?:-(\d+))?", example["meta"])
        for i in range(int(start), int(end or start) + 1)
    }
    assert highlighted == {i for call in calls for i in range(call.lineno, call.end_lineno + 1)}, (
        "Highlight each complete operation call"
    )
    sections = re.findall(r"^## (.*)$", guide, re.M)
    expected = ["API reference", "How it works"]
    if name == "prompt":
        expected.append("Tools")
    expected.extend(["Mapping", "Configuration and compatible models"])
    assert sections[: len(expected)] == expected
    mechanics, mapping = guide.split("## How it works")[1].split("## Mapping")
    assert ".map" not in mechanics
    mapping = mapping.split("\n## ")[0]
    assert f"ai.{name}.map" in mapping and "](/modeling/collections" in mapping
    config = guide.split("## Configuration and compatible models\n")[1].split("\n## ")[0]
    assert "](/" in config and "`" in config
    if "Specialized models" in sections:
        assert "](#specialized-models)" in config
        assert sections[-1] == "Specialized models"


@pytest.mark.parametrize(
    ("name", "page"), OPERATION_LINK.findall((DOCS / "functions/overview.mdx").read_text())
)
def test_operation_parameters(name, page):
    from dagster_ai.plan import compile_plan

    guide = (DOCS / f"{page}.mdx").read_text()
    card = guide.split("<OperationCard")[1].split("</OperationCard>")[0]
    parameters = dict(inspect.signature(getattr(AI, name)).parameters)
    if name in {"cast", "extract"}:
        # These operations forward the public record settings to the planner.
        parameters.pop("kwargs")
        plan = inspect.signature(compile_plan).parameters
        for key in ("field_models", "field_inputs", "questions", "decision_model"):
            parameters[key] = plan[key]
        parameters["llm"] = plan["generator"]
    assert_parameter_fields(card, parameters)


def assert_parameter_fields(section, parameters):
    fields = re.findall(
        r'<ParamField body="(\w+)" type="[^"]+" (required|default="[^"]+")>(.*?)</ParamField>',
        section,
        re.S,
    )
    assert len(fields) == section.count("<ParamField")
    assert all(description.strip() for _, _, description in fields)
    documented = {key: setting for key, setting, _ in fields}
    assert len(documented) == len(fields)
    assert documented.keys() == parameters.keys()
    for key, parameter in parameters.items():
        default = parameter.default
        if default is inspect.Parameter.empty:
            assert documented[key] == "required"
        else:
            value = "str" if default is str else repr(default)
            assert documented[key] == f'default="{value}"'


def test_operation_card():
    card = (DOCS / "snippets/operation.mdx").read_text()
    assert re.findall(r"<dt>(.*?)</dt>", card) == ["Signature", "Model"]
    assert 'href="#configuration-and-compatible-models"' in card
    assert "<summary>Python parameters</summary>" in card and "{children}" in card
    from dagster_ai.asset_factories import _Options

    assets = (DOCS / "snippets/asset-parameters.mdx").read_text()
    assert "<summary>Dagster asset parameters</summary>" in assets
    assert 'href="/dagster/assets#the-asset-shortcut"' in assets
    assert set(re.findall(r'\["(\w+)",', assets)) == {"name", *_Options.__annotations__}


def test_illustrations_repeat_without_user_input():
    css = (DOCS / "style.css").read_text()
    animations = re.findall(r"animation:\s*(ai-[\w-]+)\s+([^;]+);", css)
    assert {name for name, _ in animations} >= {"ai-draw", "ai-reveal"}
    for name, settings in animations:
        assert "infinite" in settings and "var(--cycle)" in settings, name


@pytest.mark.parametrize("diagram", ["overview", "operations"])
def test_welcome_diagrams_loop_and_support_reduced_motion(diagram):
    svg = (DOCS / "images" / f"{diagram}.svg").read_text()
    animations = re.findall(r"animation:\s*([^;]+);", svg)
    assert "none" in animations  # The #still target disables motion.
    loops = [animation for animation in animations if animation != "none"]
    assert loops and all("infinite" in loop for loop in loops)
    assert "prefers-reduced-motion: no-preference" in svg
    assert f"{diagram}.svg?motion=off#still" in (DOCS / "style.css").read_text()
    assert ET.fromstring(svg).get("id") == "still"


def test_first_operations_link_to_their_guides():
    groups = sidebar()
    assert list(groups)[:3] == ["Get started", "Dagster", "Operations"]
    assert groups["Get started"][:2] == ["welcome", "start/install"]
    basics, mapping, pipeline = groups["Get started"][2:]
    assert pipeline == "start/pipeline"
    assert (basics, mapping) == ("functions/basics", "modeling/collections")
    assert "operations/configuration" in groups["Models and providers"]
    assert "/start/pipeline" in (DOCS / "welcome.mdx").read_text()
    assert groups["Dagster"][:2] == ["dagster/assets", "dagster/catalog"]
    # The basics table starts with the desired result and links the operation last.
    intro = re.findall(
        r"\| \[`(\w+)`\]\(/([^)]+)\) \|$", (DOCS / f"{basics}.mdx").read_text(), re.M
    )
    directory = OPERATION_LINK.findall((DOCS / "functions/overview.mdx").read_text())
    assert [name for name, _ in intro] == [
        "decide",
        "classify",
        "label",
        "cast",
        "extract",
        "prompt",
        "sample",
    ]
    assert set(intro) <= set(directory)
    pipelines = {group["group"]: group["pages"] for group in groups["Production"]}
    assert "dagster/testing" in pipelines["Testing and debugging"]
    assert "dagster/component-settings" in groups["Dagster"]


def test_every_recipe_is_discoverable_from_the_index():
    index, *groups = sidebar()["Recipes"]
    assert index == "recipes"
    content = (DOCS / "recipes.mdx").read_text()
    assert re.findall(r"^## (.+)$", content, re.M) == [group["group"] for group in groups]
    for group in groups:
        section = content.split(f"## {group['group']}\n")[1].split("\n## ")[0]
        links = set(re.findall(r"\]\(/([^#)]+)(?:#[^)]+)?\)", section))
        assert set(group["pages"]) <= links


def test_incident_brief_demo_matches_documented_output(capsys):
    demo = runpy.run_path(str(ROOT / "example/incident_brief.py"), run_name="__main__")
    dg.Definitions.validate_loadable(demo["defs"])
    guide = (DOCS / "dagster/metadata.mdx").read_text()
    assert f"```text Output\n{capsys.readouterr().out}```" in guide


def test_generated_ticket_demo_matches_guide(capsys):
    demo = runpy.run_path(str(ROOT / "example/synthetic_tickets.py"), run_name="__main__")
    dg.Definitions.validate_loadable(demo["defs"])
    guide = (DOCS / "functions/sample.mdx").read_text()
    assert f"```text Output\n{capsys.readouterr().out}```" in guide


@pytest.fixture
def lineage_example():
    page = DOCS / "dagster/assets.mdx"
    code = next(
        match["code"]
        for match in EXAMPLES.finditer(page.read_text())
        if "def ticket_triage(" in match["code"]
    )
    namespace = {}
    exec(compile(code, str(page), "exec"), namespace)
    return namespace


def test_lineage_example_materializes_all_four_assets(lineage_example):
    job = lineage_example["defs"].resolve_implicit_global_asset_job_def()
    result = job.execute_in_process()
    rows = result.output_for_node("ticket_triage")
    assert [(row["topics"], row["owner"]) for row in rows] == [
        (["billing"], "billing"),
        (["pricing", "security"], "security"),
    ]


def test_lineage_reuses_owners_by_revision_across_materializations(lineage_example, tmp_path):
    inbox = lineage_example["tickets"]()

    @dg.asset
    def tickets():
        return inbox

    downstream = [
        lineage_example[name] for name in ("ticket_topics", "ticket_owners", "ticket_triage")
    ]

    def run(*selection):
        return dg.materialize(
            [tickets, *downstream],
            resources={
                "ai": AI(),
                "io_manager": dg.FilesystemIOManager(base_dir=str(tmp_path)),
            },
            selection=list(selection) or None,
        )

    run()
    inbox = dict(reversed(inbox.items()))
    partial = ("tickets", "ticket_topics", "ticket_triage")
    rows = run(*partial).output_for_node("ticket_triage")
    assert [(row["id"], row["owner"]) for row in rows] == [(42, "security"), (41, "billing")]

    del inbox[41, 1]
    inbox[41, 2] = "Security review"
    with pytest.raises(ValueError, match="Refresh ticket_owners"):
        run(*partial)


@pytest.fixture(autouse=True)
def document_requests(monkeypatch, tmp_path):
    """Model outputs in guides are illustrative. Run snippets without provider traffic."""
    monkeypatch.setenv("LLM_MODEL", ANTHROPIC)
    monkeypatch.setenv("CLASSIFIER_MODEL", OPENAI)
    monkeypatch.setenv("FALLBACK_MODEL", ANTHROPIC)
    for key in [
        "MISTRAL_API_KEY",
        "COHERE_API_KEY",
        "PERPLEXITY_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "ANTHROPIC_API_KEY",
    ]:
        monkeypatch.setenv(key, "offline")
    (tmp_path / "invoice.pdf").write_bytes(b"%PDF-sample")
    monkeypatch.setattr(
        Remote, "invoke", lambda self, request: Specialists(self.revision).invoke(request)
    )

    def embed(self, request):
        reply = TicketEmbedder(self.revision).invoke(request)
        batch = "texts" in request.state
        vectors = reply.value if batch else [reply.value]
        padded = [v + [0.0] * (3072 - len(v)) for v in vectors]
        return reply.model_copy(update={"value": padded if batch else padded[0]})

    monkeypatch.setattr(PydanticEmbedder, "invoke", embed)


def test_configuration_matches_runtime_defaults():
    config = (DOCS / "operations/configuration.mdx").read_text()
    install = (DOCS / "start/install.mdx").read_text()
    assert_parameter_fields(config, inspect.signature(AI).parameters)
    for identifier in (OPENAI, ANTHROPIC, EMBEDDING):
        assert f"`{identifier}`" in config
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        assert key in config and key in install
    assert "](/operations/configuration#default-models)" in install


def test_examples_do_not_pin_default_llm_versions():
    for page in PAGES:
        for example in EXAMPLES.finditer(page.read_text()):
            for identifier in (OPENAI, ANTHROPIC):
                assert identifier not in example[0], page


def test_no_bundled_models_in_examples():
    for page in [
        *PAGES,
        ROOT / "README.md",
        *(ROOT / "example").glob("*.py"),
        *(ROOT / "example/src").rglob("*.py"),
    ]:
        assert "fixture:" not in page.read_text(), page
