"""Exercise the gated path with synthetic IDs and no network."""
import json
import socket
from types import SimpleNamespace as NS

import pytest

from siteselect.config import settings
from siteselect.live import Clients, verify
from siteselect.mock_providers import MockEmbeddings, MockPinecone, MockPlanner, MockSynthesis
from siteselect.providers import AdapterError, EmbeddingSpec


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected network access")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture
def env():
    return dict(PROVIDER_MODE="LIVE", GEMINI_API_KEY="synthetic-a",
                MISTRAL_API_KEY="synthetic-b", PINECONE_API_KEY="synthetic-c",
                GEMINI_CHAT_MODEL="gemini-planner-test", GEMINI_EMBEDDING_MODEL="gemini-vector-test",
                MISTRAL_CHAT_MODEL="writer-test", PINECONE_INDEX="demo-index")


def fake(width=1536):
    def catalog(*ids):
        return NS(models=NS(list=lambda **kw: NS(data=[NS(id=i) for i in ids])))
    models = [NS(name="models/gemini-planner-test", supported_actions=["generateContent"]),
              NS(name="models/gemini-vector-test", supported_actions=["embedContent"])]
    return Clients(NS(models=NS(list=lambda **kwargs: NS(page=models))), catalog("writer-test"),
                   MockPinecone(width), lambda: (MockPlanner(),
                   MockEmbeddings(EmbeddingSpec("gemini-vector-test", 1536)), MockSynthesis()))


def test_discovery_no_inference(env):
    clients = fake()
    clients.make_inference = lambda: pytest.fail("paid path")
    report, plan = verify(settings(env), env, "discovery", factory=lambda *_: clients)
    assert report["checks"]["gemini_models"]["available_ids"] == ["gemini-planner-test", "gemini-vector-test"]
    assert plan is None and not report["live_verified"]
    assert "synthetic-" not in json.dumps(report)


@pytest.mark.parametrize("changes,approval,code", [
    ({}, None, "approval_required"),
    ({"PROVIDER_MODE": "MOCK"}, "smoke", "approval_required"),
    ({"MISTRAL_API_KEY": ""}, "smoke", "missing_credentials"),
    ({"PINECONE_INDEX": ""}, "discovery", "missing_index"),
    ({"GEMINI_CHAT_MODEL": ""}, "smoke", "missing_chat_models"),
])
def test_gates_before_clients(env, changes, approval, code):
    env.update(changes)
    with pytest.raises(AdapterError, match=code):
        verify(settings(env), env, approval, factory=lambda *_: pytest.fail("client created"))


def test_no_unlisted_model_calls(env):
    env["MISTRAL_CHAT_MODEL"] = "unlisted"
    clients = fake()
    clients.make_inference = lambda: pytest.fail("paid path")
    report, _ = verify(settings(env), env, "smoke", factory=lambda *_: clients)
    assert report["checks"]["inference"]["error"] == "model_not_listed"


def test_measured_width_used(env):
    clients = fake()
    report, plan = verify(settings(env), env, "smoke", factory=lambda *_: clients)
    assert report["live_verified"] and plan["embedding_plan"]["dimension"] == 1536
    assert plan["embedding_plan"]["model"] == "gemini-vector-test"
    assert report["checks"]["gemini_embedding"]["vector_length"] == 1536
    assert clients.pinecone.last_query is None
    assert report["recommendation"].startswith("conditional_reuse")
    env["WEEK2_NAMESPACE"] = plan["namespace"]
    report, _ = verify(settings(env), env, "smoke", factory=lambda *_: clients)
    assert not report["live_verified"]
    assert report["checks"]["pinecone_namespace"]["error"] == "namespace_mismatch"


def test_incompatible_live_shape(env):
    report, _ = verify(settings(env), env, "smoke", factory=lambda *_: fake(8))
    assert report["checks"]["embedding_compatibility"]["error"] == "dimension_mismatch"
    assert report["recommendation"] == "propose_separate_dense_cosine_index"


def test_sanitized_discovery_failure(env):
    clients = fake()
    def denied(**kwargs):
        error = RuntimeError("private synthetic header")
        error.status_code = 403
        raise error
    clients.gemini.models.list = denied
    report, _ = verify(settings(env), env, "smoke", factory=lambda *_: clients)
    assert report["checks"]["gemini_models"]["error"] == "access_denied"
    assert "private" not in json.dumps(report)


def test_real_langchain_payloads_over_local_transport(env, monkeypatch):
    import httpx
    from siteselect.live import sdk_clients

    from langsmith import tracing_context
    import httpx2
    calls = []

    def google_response(self, request, **kwargs):
        assert request.url.host == "generativelanguage.googleapis.com"
        path = request.url.path
        calls.append(path)
        payload = json.loads(request.content) if request.content else {}
        if path.endswith("/models"):
            data = {"models": [
                {"name": "models/gemini-planner-test", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-vector-test", "supportedGenerationMethods": ["embedContent"]}]}
        elif path.endswith("gemini-vector-test:batchEmbedContents"):
            assert len(payload["requests"]) == 1
            item = payload["requests"][0]
            assert item["outputDimensionality"] == 1536
            assert item["content"]["parts"][0]["text"] == "task: question answering | query: test"
            data = {"embeddings": [{"values": [0.25] * 1536}]}
        elif path.endswith("gemini-planner-test:generateContent"):
            config = payload["toolConfig"]["functionCallingConfig"]
            assert config["mode"] == "ANY" and config["allowedFunctionNames"] == ["confirm"]
            data = {"candidates": [{"content": {"role": "model", "parts": [
                {"functionCall": {"name": "confirm", "args": {}}}]}, "finishReason": "STOP"}]}
        else:
            pytest.fail("unexpected Google endpoint: " + path)
        return httpx2.Response(200, json=data, request=request)

    def respond(self, request, **kwargs):
        assert request.url.host == "api.mistral.ai"
        path = request.url.path
        calls.append(path)
        if path == "/v1/models":
            body = {"object": "list", "data": [{"id": "writer-test", "object": "model",
                    "type": "base", "capabilities": {"completion_chat": True}}]}
        elif path == "/v1/chat/completions":
            payload = json.loads(request.content)
            assert payload["model"] == "writer-test"
            assert payload["response_format"]["type"] == "json_schema"
            body = {"id": "mock", "object": "chat.completion", "created": 1, "model": "writer-test",
                    "choices": [{"message": {"role": "assistant", "content": '{"status":"ok"}'},
                                 "finish_reason": "stop", "index": 0}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        else:
            pytest.fail("unexpected endpoint")
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.Client, "send", respond)
    monkeypatch.setattr(httpx2.Client, "send", google_response)
    def local(cfg, env):
        clients = sdk_clients(cfg, env)
        clients.pinecone = MockPinecone(1536)
        return clients
    with tracing_context(enabled=False):
        result, _ = verify(settings(env), env, "smoke", factory=local)
    assert result["live_verified"], result["checks"]
    assert len(calls) == 5


def test_week2_discovery_describes_dense_field_without_inference(env):
    from pinecone.models.indexes.schema import DenseVectorField, IndexSchema, SparseVectorField

    clients = fake()
    clients.pinecone.schema = IndexSchema(fields={
        "_sparse_values": SparseVectorField(),
        "_values": DenseVectorField(dimension=1536, metric="cosine"),
    })
    clients.make_inference = lambda: pytest.fail("inference attempted")
    clients.pinecone.index = lambda **kwargs: pytest.fail("data-plane access attempted")
    result, plan = verify(settings(env), env, "discovery", factory=lambda *_: clients)
    schema = result["checks"]["pinecone_schema"]
    assert schema["status"] == "pass"
    assert (schema["type"], schema["dimension"], schema["metric"]) == ("dense", 1536, "cosine")
    assert schema["sparse_field_present"] is True
    assert result["external_writes"] == 0 and plan is None and not result["live_verified"]


@pytest.mark.parametrize("reason,expected", [
    ("QUOTA_EXCEEDED", "insufficient_quota"),
    ("BILLING_DISABLED", "insufficient_quota"),
    ("RATE_LIMIT_EXCEEDED", "rate_limited"),
    ("OTHER", "unclassified_429"),
])
def test_gemini_429_independent_namespace(env, reason, expected):
    from google.genai.errors import ClientError

    clients = fake()
    chat, embed, synthesis = clients.make_inference()
    attempts = []

    def limited(text):
        attempts.append(text)
        raise ClientError(429, {"error": {"message": "private header", "status": "RESOURCE_EXHAUSTED",
                                          "details": [{"reason": reason}]}})

    embed.embed_query = limited
    chat.bind_tools = lambda *a, **k: pytest.fail("chat must stop after embedding failure")
    clients.make_inference = lambda: (chat, embed, synthesis)
    result, plan = verify(settings(env), env, "smoke", factory=lambda *_: clients)
    checks = result["checks"]
    assert checks["gemini_embedding"]["error"] == expected
    assert checks["gemini_chat"]["status"] == "blocked"
    assert checks["pinecone_namespace"]["result"] == "absent_from_stats"
    assert "private header" not in json.dumps(result)
    assert len(attempts) == 1 and plan is None and not result["live_verified"]


def test_gemini_only(env):
    clients = fake()
    clients.mistral = clients.pinecone = None
    chat, embed, _ = clients.make_inference()
    clients.make_inference = lambda: (chat, embed, None)

    def factory(cfg, credentials):
        assert set(credentials) == {"GEMINI_API_KEY"}
        assert not cfg.synthesis and not cfg.index
        return clients

    for key in ("MISTRAL_API_KEY", "PINECONE_API_KEY", "MISTRAL_CHAT_MODEL", "PINECONE_INDEX"):
        env.pop(key)
    result, plan = verify(settings(env), env, "gemini", factory=factory)
    assert set(result["checks"]) == {"gemini_models", "gemini_embedding", "gemini_chat"}
    assert all(check["status"] == "pass" for check in result["checks"].values())
    assert plan["dimension_verified_live"] and not result["live_verified"]


@pytest.mark.parametrize("occupied", [True, False])
def test_pinecone_alone(env, occupied):
    from siteselect.manifest import dry_run

    cfg = settings({"PROVIDER_MODE": "LIVE", "PINECONE_INDEX": "demo-index"})
    namespace = dry_run(cfg.embedding, 1536)["namespace"]
    pine = MockPinecone(1536)
    pine.namespaces = {"week2": 45}
    if occupied:
        pine.namespaces[namespace] = 0

    def factory(config, credentials):
        assert set(credentials) == {"PINECONE_API_KEY"}
        return Clients(None, None, pine, None)

    result, plan = verify(cfg, {"PINECONE_API_KEY": "synthetic"}, "pinecone", factory=factory)
    assert set(result["checks"]) == {"pinecone_description", "pinecone_schema", "pinecone_namespace"}
    status = result["checks"]["pinecone_namespace"]
    if occupied:
        assert status["error"] == "namespace_occupied"
    else:
        assert status["namespace"] == namespace and status["result"] == "absent_from_stats"
    assert not result["live_verified"] and plan is None and pine.last_query is None


@pytest.mark.parametrize("scope,key", [("gemini", "GEMINI_API_KEY"), ("pinecone", "PINECONE_API_KEY")])
def test_retry_scopes_require_explicit_live_and_credentials(env, scope, key):
    factory = lambda *_: pytest.fail("client created without permission")
    with pytest.raises(AdapterError, match="approval_required"):
        verify(settings({}), env, scope, factory=factory)
    env.pop(key)
    with pytest.raises(AdapterError, match="missing_credentials"):
        verify(settings(env), env, scope, factory=factory)


def test_scoped_sdk_clients(env, monkeypatch):
    from siteselect.live import sdk_clients
    import mistralai.client
    import pinecone
    from google import genai

    def forbidden(*a, **k):
        pytest.fail("unrelated client created")

    with monkeypatch.context() as m:
        m.setattr(mistralai.client, "Mistral", forbidden)
        m.setattr(pinecone, "Pinecone", forbidden)
        clients = sdk_clients(settings(env), {"GEMINI_API_KEY": "synthetic"})
        assert clients.mistral is clients.pinecone is None
        assert clients.make_inference()[2] is None
    monkeypatch.setattr(genai, "Client", forbidden)
    monkeypatch.setattr(mistralai.client, "Mistral", forbidden)
    clients = sdk_clients(settings(env), {"PINECONE_API_KEY": "synthetic"})
    assert clients.gemini is clients.mistral is clients.make_inference is None


@pytest.mark.parametrize("flags,expected", [
    (["--authorize-gemini-only"], "missing_credentials"),
    (["--authorize-pinecone-only"], "missing_index"),
    (["--authorize-gemini-only", "--authorize-pinecone-only"], None),
    (["--authorize-gemini-only", "--manifest"], None),
    (["--authorize-pinecone-only", "--manifest"], None),
])
def test_cli_scoped_guards(tmp_path, flags, expected):
    import subprocess
    import sys
    from siteselect.config import ROOT

    proc = subprocess.run([sys.executable, "-IB", str(ROOT / "scripts/provider_smoke.py"), *flags],
                          env={"HOME": str(tmp_path), "PROVIDER_MODE": "LIVE"}, cwd=tmp_path,
                          text=True, capture_output=True)
    if expected:
        assert proc.returncode == 1 and json.loads(proc.stdout)["error"] == expected
    else:
        assert proc.returncode == 2


def test_namespace_available_even_if_gemini_discovery_is_limited(env):
    clients = fake()
    def limited(**kwargs):
        error = RuntimeError("private")
        error.status_code = 429
        error.details = {"error": {"details": [{"reason": "QUOTA_EXCEEDED"}]}}
        raise error
    clients.gemini.models.list = limited
    clients.make_inference = lambda: pytest.fail("unexpected inference")
    result, _ = verify(settings(env), env, "smoke", factory=lambda *_: clients)
    assert result["checks"]["gemini_models"]["error"] == "insufficient_quota"
    assert result["checks"]["pinecone_namespace"]["result"] == "absent_from_stats"
    assert not result["live_verified"]


def test_gemini_document_and_query_format():
    from siteselect.live import GeminiEmbeddings
    requests = []

    def encode(*, model, contents, config):
        requests.append((model, contents, config.output_dimensionality))
        return NS(embeddings=[NS(values=[0.1] * 1536)])

    embed = GeminiEmbeddings(NS(models=NS(embed_content=encode)), "gemini-vector-test")
    assert len(embed.embed_documents(["first", "second"])) == 2
    assert len(embed.embed_query("why?")) == 1536
    assert requests == [
        ("gemini-vector-test", "title: none | text: first", 1536),
        ("gemini-vector-test", "title: none | text: second", 1536),
        ("gemini-vector-test", "task: question answering | query: why?", 1536),
    ]


@pytest.mark.parametrize("width", [0, 768, 3072])
def test_gemini_rejects_wrong_width(width):
    from siteselect.live import GeminiEmbeddings
    def encode(**kwargs):
        return NS(embeddings=[NS(values=[0.1] * width)])
    embed = GeminiEmbeddings(NS(models=NS(embed_content=encode)), "gemini-vector-test")
    with pytest.raises(AdapterError, match="invalid_vector"):
        embed.embed_query("test")


@pytest.mark.parametrize("position", [0, 1])
def test_model_action_required_before_inference(env, position):
    clients = fake()
    clients.gemini.models.list().page[position].supported_actions = ["countTokens"]
    clients.make_inference = lambda: pytest.fail("inference attempted")
    report, _ = verify(settings(env), env, "gemini", factory=lambda *_: clients)
    assert report["checks"]["inference"]["error"] == "model_not_listed"


def test_previous_namespace_cannot_be_reused(env):
    env["PINECONE_NAMESPACE"] = "siteselect-week4-84717344342956b6235e"
    with pytest.raises(AdapterError, match="namespace_mismatch"):
        verify(settings(env), env, "smoke", factory=lambda *_: pytest.fail("stale namespace"))
