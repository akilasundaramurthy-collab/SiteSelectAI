"""Local doubles with no credentials, sockets, provider constructors or remote state."""
from hashlib import sha256
from types import SimpleNamespace

from langchain_core.messages import AIMessage
from pinecone.models.indexes.schema import DenseVectorField, IndexSchema

from .config import EMBEDDING_DIMENSION
from .manifest import dry_run
from .providers import (AdapterError, EmbeddingSpec, MistralAdapter, GeminiAdapter,
                        PineconeAdapter, validate_config)


class MockPlanner:
    def bind_tools(self, tools, *, tool_choice):
        if [t["name"] for t in tools] != [tool_choice]:
            raise AdapterError("unexpected_tool_call")
        message = AIMessage(content="", tool_calls=[{"name": tool_choice, "args": {}, "id": "mock"}])
        return SimpleNamespace(invoke=lambda prompt: message)


class MockEmbeddings:
    def __init__(self, spec):
        self.model, self.dimension = spec.model, spec.dimension

    def embed_query(self, text):
        # A deterministic shape test, never a semantic representation.
        seed = sha256(text.encode()).digest()
        return [(seed[i % len(seed)] - 127.5) / 128 for i in range(self.dimension)]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class MockSynthesis:
    def with_structured_output(self, schema, *, method):
        if method != "json_schema":
            raise AdapterError("invalid_method")
        return SimpleNamespace(invoke=lambda prompt: schema.model_validate({"status": "ok"}))


class MockPinecone:
    def __init__(self, dimension):
        self.schema = IndexSchema(fields={
            "vector": DenseVectorField(dimension=dimension, metric="cosine")})
        self.indexes = SimpleNamespace(describe=self.describe)
        self.namespaces = {}
        self.ready = True
        self.last_query = None

    def describe(self, name):
        return SimpleNamespace(status=SimpleNamespace(ready=self.ready), host="mock.invalid",
                               schema=self.schema)

    def index(self, *, host):
        return self

    def describe_index_stats(self, *, timeout):
        return SimpleNamespace(namespaces=self.namespaces)

    def query(self, **kwargs):
        self.last_query = kwargs
        return SimpleNamespace(matches=[])


def prepare(cfg):
    validate_config(cfg)
    # Width is simulated for every configuration. Never infer account capabilities.
    spec = EmbeddingSpec(cfg.embedding, EMBEDDING_DIMENSION)
    plan = dry_run(spec.model, spec.dimension)
    if cfg.namespace and cfg.namespace != plan["namespace"]:
        raise AdapterError("namespace_mismatch")
    adapters = (GeminiAdapter(MockPlanner(), MockEmbeddings(spec), spec),
                MistralAdapter(MockSynthesis()),
                PineconeAdapter(MockPinecone(spec.dimension), cfg.index or "mock-index", plan))
    return plan, adapters
