"""Each graph test gets its own disposable local checkpoint and report databases."""
import pytest


@pytest.fixture(autouse=True)
def temporary_graph_memory(request, monkeypatch):
    if request.module.__name__.split(".")[-1] in {"test_agent", "test_synthesis", "test_approval", "test_recovery", "test_development", "test_ui"}:
        from siteselect import memory
        folder = request.getfixturevalue("tmp_path") / "runtime"
        monkeypatch.setattr(memory, "runtime", lambda: folder)
