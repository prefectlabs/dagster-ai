import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]


def run(home, *args):
    env = dict(
        os.environ,
        DAGSTER_HOME=str(home),
        PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT / "example/src")]),
    )
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/model_doubles.py"),
            "-m",
            "customer_intelligence.catalog",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout


def test_stored_vectors_are_searchable_in_another_process(tmp_path):
    (tmp_path / "dagster.yaml").write_text("telemetry:\n  enabled: false\n")
    run(tmp_path)
    assert "billing history" in run(tmp_path, "--search", "past invoices")
    assert "No match" in run(tmp_path, "--search", "unrelated")
    refresh = run(tmp_path, "--asset", "searchable_tickets")
    assert "'ai/cache_hits': 2" in refresh
    assert "'ai/model_calls': 0" in refresh
