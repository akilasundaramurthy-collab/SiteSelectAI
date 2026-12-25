"""Bounded provider checks. No provision, upload, deletion or retrieval during smoke."""
import re
from dataclasses import dataclass, replace
from time import perf_counter

from .config import EMBEDDING_DIMENSION
from .manifest import dry_run, released_records
from .providers import (PROBE, AdapterError, Confirmation, EmbeddingSpec, MistralAdapter,
                        GeminiAdapter, PineconeAdapter, safe_code, validate_identifiers)


@dataclass(repr=False)
class Clients:
    gemini: object
    mistral: object
    pinecone: object
    make_inference: object


def mistral_chat(cfg, api_key, *, max_tokens=32):
    from langchain_mistralai import ChatMistralAI
    return ChatMistralAI(api_key=api_key, model_name=cfg.synthesis,
                         base_url="https://api.mistral.ai/v1", timeout=15,
                         max_tokens=max_tokens, max_retries=0, temperature=0)


def sdk_clients(cfg, env):
    # Imports and credential access occur only after both approval gates.
    gemini = mistral = pinecone = None
    if "GEMINI_API_KEY" in env:
        from google import genai
        from google.genai import types
        gemini = genai.Client(
            api_key=env["GEMINI_API_KEY"], vertexai=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com", timeout=15000,
                retry_options=types.HttpRetryOptions(attempts=1)))
    if "MISTRAL_API_KEY" in env:
        from mistralai.client import Mistral
        mistral = Mistral(api_key=env["MISTRAL_API_KEY"], server_url="https://api.mistral.ai",
                          timeout_ms=15000)
    if "PINECONE_API_KEY" in env:
        from pinecone import Pinecone, RetryConfig
        pinecone = Pinecone(api_key=env["PINECONE_API_KEY"], host="https://api.pinecone.io",
                            timeout=15, retry_config=RetryConfig(max_retries=0))

    def inference():
        from langchain_google_genai import ChatGoogleGenerativeAI
        chat = ChatGoogleGenerativeAI(
            api_key=env["GEMINI_API_KEY"], model=cfg.planner, vertexai=False,
            client_options={"api_endpoint": "https://generativelanguage.googleapis.com"},
            use_interactions_api=False, retries=1, request_timeout=15, max_tokens=128)
        embeddings = GeminiEmbeddings(gemini, cfg.embedding)
        synthesis = None
        if mistral is not None:
            synthesis = mistral_chat(cfg, env["MISTRAL_API_KEY"])
        return chat, embeddings, synthesis

    return Clients(gemini, mistral, pinecone, inference if gemini is not None else None)


class GeminiEmbeddings:
    """One output per input, with the Week 2 question-answering text formats."""
    def __init__(self, client, model):
        self.client, self.model = client, model

    def _embed(self, content):
        from google.genai import types
        response = self.client.models.embed_content(
            model=self.model, contents=content,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION))
        vectors = response.embeddings or []
        if len(vectors) != 1 or not vectors[0].values:
            raise AdapterError("invalid_vector")
        return EmbeddingSpec(self.model, EMBEDDING_DIMENSION).check(vectors[0].values)

    def embed_sections(self, sections):
        """Keep one Gemini content object per released section, even for multimodal models."""
        from google.genai import types
        contents = [types.Content(parts=[types.Part.from_text(
            text=f"title: {s['title']} | text: {s['text']}")]) for s in sections]
        response = self.client.models.embed_content(
            model=self.model, contents=contents,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION))
        vectors = response.embeddings or []
        if len(vectors) != len(sections):
            raise AdapterError("embedding_count_mismatch")
        spec = EmbeddingSpec(self.model, EMBEDDING_DIMENSION)
        return [spec.check(v.values or []) for v in vectors]

    def embed_query(self, text):
        return self._embed(f"task: question answering | query: {text}")

    def embed_documents(self, texts):
        return [self._embed(f"title: none | text: {text}") for text in texts]


def _error(exc, *, gemini=False):
    if isinstance(exc, AdapterError):
        return safe_code(exc)
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if gemini:
        status = getattr(exc, "code", None) or status
        if status == 429:
            # RESOURCE_EXHAUSTED alone does not establish whether a retry will help.
            details = getattr(exc, "details", None)
            error = details.get("error", details) if isinstance(details, dict) else {}
            reasons = {str(d.get("reason", "")) for d in (error.get("details") or [])
                       if isinstance(d, dict)} if isinstance(error, dict) else set()
            if reasons & {"QUOTA_EXCEEDED", "BILLING_DISABLED"}:
                return "insufficient_quota"
            if "RATE_LIMIT_EXCEEDED" in reasons:
                return "rate_limited"
            return "unclassified_429"
    return {401: "authentication_failed", 403: "access_denied", 404: "not_found",
            429: "rate_limited", 400: "request_rejected"}.get(status, "provider_failure")


def _gemini_catalog(client):
    # Inspect only the first bounded page. Never infer availability from a name alone.
    page = client.models.list(config={"page_size": 1000})
    catalog = {}
    for model in page.page:
        name = (model.name or "").removeprefix("models/")
        if re.fullmatch(r"gemini-[A-Za-z0-9._-]{1,92}", name):
            catalog[name] = set(model.supported_actions or [])
    if not catalog:
        raise AdapterError("invalid_discovery_response")
    return catalog


def _mistral_models(response):
    ids = set()
    for model in response.data or ():
        capabilities = getattr(model, "capabilities", None)
        if getattr(capabilities, "completion_chat", None) is False:
            continue
        for name in (getattr(model, "id", None), *(getattr(model, "aliases", None) or [])):
            if (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,99}", name)
                    and not name.lower().startswith(("sk-", "pcsk_", "key-"))):
                ids.add(name)
    if not ids:
        raise AdapterError("invalid_discovery_response")
    return sorted(ids)


def verify(cfg, env, approval, *, factory=sdk_clients):
    if cfg.mode != "LIVE" or approval not in ("discovery", "smoke", "gemini", "pinecone"):
        raise AdapterError("approval_required")
    keys = ("GEMINI_API_KEY", "MISTRAL_API_KEY", "PINECONE_API_KEY")
    if approval == "gemini":
        keys = ("GEMINI_API_KEY",)
        cfg = replace(cfg, index="", namespace="", synthesis="")
    elif approval == "pinecone":
        keys = ("PINECONE_API_KEY",)
        cfg = replace(cfg, planner="", synthesis="")
    validate_identifiers(cfg)
    if approval != "gemini" and not cfg.index:
        raise AdapterError("missing_index")
    if (approval in ("smoke", "gemini") and not cfg.planner) or (
            approval == "smoke" and not cfg.synthesis):
        raise AdapterError("missing_chat_models")
    credentials = {key: env.get(key, "") for key in keys}
    if not all(value.strip() for value in credentials.values()):
        raise AdapterError("missing_credentials")
    if cfg.namespace and (cfg.namespace != dry_run(cfg.embedding, EMBEDDING_DIMENSION)["namespace"]
                          or cfg.namespace == env.get("WEEK2_NAMESPACE")):
        raise AdapterError("namespace_mismatch")
    released_records()
    clients = factory(cfg, credentials)
    checks = {}
    report = {"mode": "LIVE", "scope": approval, "external_writes": 0,
              "models_requested": {"gemini_chat": cfg.planner or None, "embedding": cfg.embedding,
                                   "mistral_chat": cfg.synthesis or None},
              "checks": checks, "live_verified": False, "recommendation": "defer"}
    plan = None

    def check(name, action, describe):
        start = perf_counter()
        try:
            value = action()
            checks[name] = {"status": "pass", **describe(value)}
            return value
        except Exception as exc:
            checks[name] = {"status": "fail", "error": _error(exc, gemini=name.startswith("gemini_"))}
            return None
        finally:
            checks[name]["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)

    # Never send provider messages, headers, the host or raw metadata to stdout.
    field = None
    if approval != "gemini":
        info = check("pinecone_description", lambda: clients.pinecone.indexes.describe(cfg.index),
                     lambda i: {"ready": bool(i.status.ready)})
        if info is not None:
            field = check("pinecone_schema", lambda: PineconeAdapter.inspect_schema(info),
                          lambda f: {"type": "dense", "dimension": int(f["dimension"]),
                                     "sparse_field_present": f["sparse_field_present"],
                                     "metric": f["metric"] if f["metric"] in
                                     ("cosine", "euclidean", "dotproduct") else "unknown"})
        if approval in ("pinecone", "smoke") and field:
            # Derive the namespace from the planned Gemini width. This is
            # independent of inference and never certifies the embedding width.
            candidate = dry_run(cfg.embedding, EMBEDDING_DIMENSION)
            namespace = candidate["namespace"]
            if (cfg.namespace and cfg.namespace != namespace) or namespace == env.get("WEEK2_NAMESPACE"):
                checks["pinecone_namespace"] = {"status": "blocked", "error": "namespace_mismatch"}
            else:
                pine = PineconeAdapter(clients.pinecone, cfg.index, candidate)
                check("pinecone_namespace", lambda: pine.inspect(info),
                      lambda _: {"namespace": namespace, "result": "absent_from_stats"})
        if approval == "pinecone":
            return report, None

    def model_summary(ids):
        return {"available_ids": ids} if approval == "discovery" else {"listed_count": len(ids)}

    catalog = check("gemini_models", lambda: _gemini_catalog(clients.gemini),
                    lambda c: {**model_summary(sorted(c)),
                               "chat_listed": "generateContent" in c.get(cfg.planner, ()),
                               "embedding_listed": "embedContent" in c.get(cfg.embedding, ())})
    if approval != "gemini":
        mi = check("mistral_models",
                   lambda: _mistral_models(clients.mistral.models.list(retries=None)),
                   model_summary)
    if approval == "discovery":
        return report, None
    if (not catalog or "generateContent" not in catalog.get(cfg.planner, ()) or
            "embedContent" not in catalog.get(cfg.embedding, ()) or
            (approval == "smoke" and (not mi or cfg.synthesis not in mi))):
        checks["inference"] = {"status": "blocked", "error": "model_not_listed"}
        return report, None

    chat, embed, synthesis = clients.make_inference()

    def embedding():
        if embed.model != cfg.embedding:
            raise AdapterError("embedding_model_mismatch")
        vector = embed.embed_query("test")
        spec = EmbeddingSpec(cfg.embedding, EMBEDDING_DIMENSION)
        spec.check(vector)
        return spec

    spec = check("gemini_embedding", embedding, lambda s: {"vector_length": s.dimension})
    if spec:
        plan = dry_run(spec.model, spec.dimension, measured=True)
        report["dry_run"] = {k: v for k, v in plan.items() if k != "entries"}
        if approval == "smoke" and field:
            if spec.dimension != field["dimension"]:
                checks["embedding_compatibility"] = {"status": "fail", "error": "dimension_mismatch"}
            elif checks["pinecone_namespace"]["status"] == "pass":
                report["recommendation"] = "conditional_reuse_verify_week2_and_vector_api"
        errors = {v.get("error") for k, v in checks.items()
                  if k.startswith("pinecone") or k == "embedding_compatibility"}
        if errors & {"incompatible_schema", "metric_mismatch", "dimension_mismatch",
                     "metadata_not_filterable", "not_found"}:
            report["recommendation"] = "propose_separate_dense_cosine_index"
        elif "namespace_occupied" in errors:
            report["recommendation"] = "stop_choose_unused_namespace"

        def tool():
            if GeminiAdapter(chat, embed, spec).call_tool("Call confirm.", PROBE) != {}:
                raise AdapterError("invalid_tool_arguments")
            return "confirm"

        check("gemini_chat", tool, lambda name: {"tool": name})
    else:
        checks["gemini_chat"] = {"status": "blocked", "error": "embedding_unverified"}
    if approval == "smoke":
        check("mistral_chat", lambda: MistralAdapter(synthesis).structured("Return status ok.", Confirmation),
              lambda result: {"structured_status": result.status})
        report["live_verified"] = all(c["status"] == "pass" for c in checks.values())
    return report, plan
