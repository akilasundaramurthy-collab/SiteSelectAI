"""Offline contract tests. Never open credentials or initialize live SDK clients."""
import json
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pinecone.models.indexes.schema import DenseVectorField, IndexSchema, SparseVectorField

from siteselect import manifest
from siteselect.config import ROOT, settings
from siteselect.mock_providers import MockEmbeddings, prepare
from siteselect.providers import (AdapterError, EmbeddingSpec, GeminiAdapter, PineconeAdapter,
                                  smoke)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def prohibited(*args, **kwargs):
        pytest.fail("network attempted")
    monkeypatch.setattr(socket.socket, "connect", prohibited)
    monkeypatch.setattr(socket, "getaddrinfo", prohibited)


@pytest.fixture
def setup():
    return prepare(settings({}))


def test_mock_smoke_and_query(setup):
    plan, clients = setup
    result = smoke(*clients)
    assert set(result) == {"gemini", "mistral", "pinecone"}
    assert all(r["status"] == "mock_pass" and r["elapsed_ms"] >= 0 for r in result.values())
    assert result["gemini"]["vector_length"] == 1536
    assert result["mistral"]["structured_status"] == "ok"
    gemini, _, pine = clients
    assert pine.client.last_query is None
    assert pine.retrieve(gemini, "test") == []
    call = pine.client.last_query
    assert call["namespace"] == plan["namespace"]
    assert call["filter"]["status"] == {"$eq": "released"}
    assert call["filter"]["version"] == {"$eq": "1.0"}
    assert gemini.document_vectors(["test"]) == [call["vector"]]


@pytest.mark.parametrize("field,value,code", [
    ("PROVIDER_MODE", "LIVE", "live_disabled"),
    ("GEMINI_EMBEDDING_MODEL", "", "missing_embedding_model"),
    ("PINECONE_NAMESPACE", "week2", "namespace_mismatch"),
    ("PINECONE_INDEX", "unsafe/index", "invalid_index"),
    ("MISTRAL_CHAT_MODEL", "bad\nmodel", "invalid_model"),
    ("GEMINI_CHAT_MODEL", "sk-synthetic", "invalid_model"),
])
def test_invalid_config(field, value, code):
    with pytest.raises(AdapterError, match=code):
        prepare(settings({field: value}))


def test_release_and_manifest(setup):
    plan, _ = setup
    assert plan == prepare(settings({}))[0]
    body = plan.copy()
    assert body.pop("manifest_sha256") == manifest.digest(body)
    assert plan["namespace"].startswith("siteselect-week4-")
    assert plan["namespace"] != prepare(settings({"GEMINI_EMBEDDING_MODEL": "gemini-alternate"}))[0]["namespace"]
    original = json.loads((ROOT / manifest.SOURCE).read_text())["sections"]
    results = manifest.released_records()
    assert len({r["metadata"]["document_id"] for r in results}) == 15
    assert len(results) == len(plan["entries"]) == 45
    assert [r["metadata"] for r in results] == sorted(original, key=lambda s: s["chunk_id"])
    for row, entry in zip(results, plan["entries"], strict=True):
        assert row["id"] == entry["chunk_id"] and manifest.digest(row) == entry["record_sha256"]
        assert "text" not in entry and entry["status"] == "released"


def test_single_input_only(tmp_path, monkeypatch):
    source = tmp_path / manifest.SOURCE
    source.parent.mkdir()
    source.write_bytes((ROOT / manifest.SOURCE).read_bytes())
    monkeypatch.setattr(manifest, "ROOT", tmp_path)
    assert len(manifest.released_records()) == 45
    source.write_bytes(source.read_bytes().replace(b"released", b"retired", 1))
    with pytest.raises(ValueError, match="unapproved"):
        manifest.released_records()


def test_plan_cannot_redirect_to_other_namespace(setup):
    plan, (_, _, pine) = setup
    with pytest.raises(AdapterError, match="invalid_manifest"):
        PineconeAdapter(pine.client, "mock", plan | {"namespace": "week2"})


@pytest.mark.parametrize("field,code", [
    (DenseVectorField(dimension=3, metric="cosine"), "dimension_mismatch"),
    (DenseVectorField(dimension=1536, metric="dotproduct"), "metric_mismatch"),
    (SparseVectorField(), "incompatible_schema"),
])
def test_index_rejected_before_query(setup, field, code):
    _, clients = setup
    gemini, _, pine = clients
    pine.client.schema = IndexSchema(fields={"vector": field})
    assert smoke(*clients)["pinecone"]["error"] == code
    with pytest.raises(AdapterError, match=code):
        pine.retrieve(gemini, "test")
    assert pine.client.last_query is None


def test_readiness_and_collision(setup):
    _, (_, _, pine) = setup
    pine.client.ready = False
    with pytest.raises(AdapterError, match="index_not_ready"):
        pine.inspect()
    pine.client.ready = True
    pine.client.namespaces = {"week2": 45, pine.namespace: 0}
    with pytest.raises(AdapterError, match="namespace_occupied"):
        pine.inspect()


def test_embedding_model_and_width(setup):
    _, (gemini, _, pine) = setup
    other = EmbeddingSpec("alternate", 1536)
    with pytest.raises(AdapterError, match="embedding_model_mismatch"):
        GeminiAdapter(None, MockEmbeddings(other), gemini.spec)
    with pytest.raises(AdapterError, match="embedding_spec_mismatch"):
        pine.retrieve(GeminiAdapter(None, MockEmbeddings(other), other), "test")
    gemini.embeddings.dimension = 2
    with pytest.raises(AdapterError, match="invalid_vector"):
        gemini.document_vectors(["test"])
    with pytest.raises(AdapterError, match="invalid_vector"):
        pine.retrieve(gemini, "test")
    assert pine.client.last_query is None


def test_sanitized_errors_and_failed_structured_output(setup):
    _, clients = setup
    gemini, mistral, _ = clients
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic-private-header")
    gemini.chat.bind_tools = fail
    mistral.chat.with_structured_output = lambda *a, **k: SimpleNamespace(
        invoke=lambda prompt: {"status": "ok", "extra": "synthetic-private-header"})
    result = smoke(*clients)
    assert result["gemini"]["status"] == result["mistral"]["status"] == "mock_fail"
    assert "synthetic-private-header" not in json.dumps(result)
    assert result["pinecone"]["status"] == "mock_pass"


def test_cli_refuses_live(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "scripts/provider_smoke.py")],
                         env={"PROVIDER_MODE": "LIVE", "HOME": str(tmp_path)},
                         cwd=tmp_path, text=True, capture_output=True)
    assert out.returncode == 1 and json.loads(out.stdout)["error"] == "live_disabled"


def test_installed_signatures_accept_mock_calls(setup):
    """Check SDK call shapes without constructing SDK clients."""
    from inspect import signature
    from langchain_google_genai import ChatGoogleGenerativeAI
    from google.genai.models import Models
    from langchain_mistralai import ChatMistralAI
    from pinecone import Index, Pinecone
    from pinecone.client.indexes import Indexes
    from siteselect.providers import Confirmation, PROBE

    _, (gemini, _, pine) = setup
    pine.retrieve(gemini, "shape check")
    signature(ChatGoogleGenerativeAI.bind_tools).bind(None, [PROBE], tool_choice="confirm")
    signature(Models.embed_content).bind(None, model=gemini.spec.model, contents="test")
    signature(ChatMistralAI.with_structured_output).bind(None, Confirmation, method="json_schema")
    signature(Indexes.describe).bind(None, pine.name)
    signature(Pinecone.index).bind(None, host="mock.invalid")
    signature(Index.describe_index_stats).bind(None, timeout=5)
    signature(Index.query).bind(None, **pine.client.last_query)


@pytest.mark.parametrize("sparse_first", [False, True])
def test_week2_combined_schema_queries_dense_only(setup, sparse_first):
    plan, (gemini, _, pine) = setup
    fields = [("_values", DenseVectorField(dimension=1536, metric="cosine")),
              ("_sparse_values", SparseVectorField())]
    pine.client.schema = IndexSchema(fields=dict(reversed(fields) if sparse_first else fields))
    pine.client.namespaces = {"week2": 45}
    assert pine.inspect() == "compatible_mock_only"
    assert pine.retrieve(gemini, "test") == []
    query = pine.client.last_query
    assert query["namespace"] == plan["namespace"]
    assert len(query["vector"]) == 1536 and "sparse_vector" not in query
    assert pine.client.namespaces == {"week2": 45}
    pine.client.namespaces[pine.namespace] = 1
    with pytest.raises(AdapterError, match="namespace_occupied"):
        pine.inspect()


@pytest.mark.parametrize("dense,extra,code", [
    (DenseVectorField(dimension=768, metric="cosine"), {}, "dimension_mismatch"),
    (DenseVectorField(dimension=1536, metric="dotproduct"), {}, "metric_mismatch"),
    (DenseVectorField(dimension=1536, metric="cosine"),
     {"other": DenseVectorField(dimension=1536, metric="cosine")}, "incompatible_schema"),
    (DenseVectorField(dimension=1536, metric="cosine"),
     {"other": SparseVectorField()}, "incompatible_schema"),
])
def test_sparse_companion_does_not_bypass_checks(setup, dense, extra, code):
    _, (gemini, _, pine) = setup
    pine.client.schema = IndexSchema(fields={"dense": dense, "sparse": SparseVectorField(), **extra})
    with pytest.raises(AdapterError, match=code):
        pine.retrieve(gemini, "test")
    assert pine.client.last_query is None
