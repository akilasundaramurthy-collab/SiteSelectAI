"""Injected clients for offline checks or explicitly scoped live verification."""
import math
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .config import Settings
from .manifest import dry_run

PROBE = {"name": "confirm", "description": "Confirm the offline capability check.",
         "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok"]


class AdapterError(Exception):
    """Only fixed codes may reach the command output."""


def validate_config(cfg: Settings) -> None:
    if cfg.mode != "MOCK":
        raise AdapterError("live_disabled")
    validate_identifiers(cfg)


def validate_identifiers(cfg: Settings) -> None:
    for model in (cfg.embedding, cfg.planner, cfg.synthesis):
        if model and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,99}", model)
                      or model.lower().startswith(("sk-", "key-", "pcsk_", "aiza"))):
            raise AdapterError("invalid_model")
    if any(model and not model.startswith("gemini-") for model in (cfg.embedding, cfg.planner)):
        raise AdapterError("invalid_model")
    if not cfg.embedding:
        raise AdapterError("missing_embedding_model")
    if cfg.index and not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?", cfg.index):
        raise AdapterError("invalid_index")


@dataclass(frozen=True)
class EmbeddingSpec:
    model: str
    dimension: int

    def check(self, vector):
        if len(vector) != self.dimension or not all(
            type(x) in (int, float) and math.isfinite(x) for x in vector
        ) or not any(vector):
            raise AdapterError("invalid_vector")
        return vector


class GeminiAdapter:
    def __init__(self, chat, embeddings, spec: EmbeddingSpec):
        if embeddings.model != spec.model:
            raise AdapterError("embedding_model_mismatch")
        self.chat, self.embeddings, self.spec = chat, embeddings, spec

    def call_tool(self, prompt, tool):
        message = self.chat.bind_tools([tool], tool_choice=tool["name"]).invoke(prompt)
        if (message.invalid_tool_calls or len(message.tool_calls) != 1
                or message.tool_calls[0]["name"] != tool["name"]):
            raise AdapterError("unexpected_tool_call")
        return message.tool_calls[0]["args"]

    def query_vector(self, text):
        return self.spec.check(self.embeddings.embed_query(text))

    def document_vectors(self, texts):
        vectors = self.embeddings.embed_documents(texts)
        if len(vectors) != len(texts):
            raise AdapterError("embedding_count_mismatch")
        return [self.spec.check(v) for v in vectors]


class MistralAdapter:
    def __init__(self, chat):
        self.chat = chat

    def structured(self, prompt, schema):
        response = self.chat.with_structured_output(schema, method="json_schema").invoke(prompt)
        return schema.model_validate(response, strict=True)


class PineconeAdapter:
    def __init__(self, client, name, plan):
        self.client, self.name = client, name
        spec = plan["embedding_plan"]
        self.measured = plan["mode"] == "LIVE"
        if plan != dry_run(spec["model"], spec["dimension"], measured=self.measured):
            raise AdapterError("invalid_manifest")
        self.namespace = plan["namespace"]
        self.spec = EmbeddingSpec(spec["model"], spec["dimension"])

    @staticmethod
    def inspect_schema(info):
        if not info.status.ready or not info.host:
            raise AdapterError("index_not_ready")
        fields = info.schema.to_dict()["fields"]
        dense = [field for field in fields.values() if field.get("type") == "dense_vector"]
        # A companion sparse field does not require a hybrid query. Only the
        # single dense field supplies the metric and width for our vectors.
        sparse_count = sum(f.get("type") == "sparse_vector" for f in fields.values())
        if len(dense) != 1 or sparse_count > 1 or any(
            f.get("type") == "semantic_text" or f.get("embed") is not None
            or f.get("sparse_embed") is not None or f.get("full_text_search") is not None
            for f in fields.values()
        ):
            raise AdapterError("incompatible_schema")
        if any(key in fields and not fields[key].get("filterable") for key in ("status", "version")):
            raise AdapterError("metadata_not_filterable")
        return {**dense[0], "sparse_field_present": sparse_count == 1}

    def _checked_index(self, info=None):
        if info is None:
            info = self.client.indexes.describe(self.name)
        field = self.inspect_schema(info)
        if field["metric"] != "cosine":
            raise AdapterError("metric_mismatch")
        if field["dimension"] != self.spec.dimension:
            raise AdapterError("dimension_mismatch")
        return self.client.index(host=info.host)

    def inspect(self, info=None):
        index = self._checked_index(info)
        stats = index.describe_index_stats(timeout=5)
        if self.namespace in stats.namespaces:
            raise AdapterError("namespace_occupied")
        return "reuse_candidate" if self.measured else "compatible_mock_only"

    def retrieve(self, embeddings: GeminiAdapter, question, top_k=5):
        if embeddings.spec != self.spec:
            raise AdapterError("embedding_spec_mismatch")
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise AdapterError("invalid_top_k")
        index = self._checked_index()
        return self.search(index, embeddings.query_vector(question), top_k)

    def search(self, index, vector, top_k):
        return index.query(
            vector=self.spec.check(vector), namespace=self.namespace,
            top_k=top_k, include_metadata=True, include_values=False,
            filter={"status": {"$eq": "released"}, "version": {"$eq": "1.0"}},
            timeout=5,
        ).matches


def smoke(gemini, mistral, pinecone):
    def probe_gemini():
        if gemini.call_tool("Call confirm.", PROBE) != {}:
            raise AdapterError("invalid_tool_arguments")
        return {"vector_length": len(gemini.query_vector("test")), "tool": "confirm"}

    def probe_mistral():
        return {"structured_status": mistral.structured("Return status ok.", Confirmation).status}

    results = {}
    for name, action in (("gemini", probe_gemini), ("mistral", probe_mistral),
                         ("pinecone", lambda: {"schema": pinecone.inspect()})):
        start = perf_counter()
        try:
            result = {"status": "mock_pass", **action()}
        except AdapterError as error:
            result = {"status": "mock_fail", "error": safe_code(error)}
        except Exception:
            result = {"status": "mock_fail", "error": "adapter_failure"}
        result["elapsed_ms"] = round((perf_counter() - start) * 1000, 3)
        results[name] = result
    return results


def safe_code(error):
    allowed = {"approval_required", "missing_credentials", "missing_chat_models", "missing_index",
               "model_not_listed", "metadata_not_filterable", "invalid_manifest",
               "missing_week2_namespace", "invalid_discovery_response", "live_disabled", "invalid_model", "invalid_index", "missing_embedding_model",
               "namespace_mismatch", "embedding_model_mismatch", "invalid_vector",
               "unexpected_tool_call", "invalid_tool_arguments", "index_not_ready",
               "incompatible_schema", "metric_mismatch", "dimension_mismatch", "namespace_occupied"}
    return str(error) if str(error) in allowed else "adapter_failure"
