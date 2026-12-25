"""One approved release only. No provisioning, namespace changes or deletions."""
import json
import math
from time import sleep

from pinecone.errors.exceptions import NotFoundError

from .guidance import (MANIFEST, NAMESPACE, Retry, checked_index, clients_for, guard_alias,
                       plan_for, provenance, require, transient)
from .manifest import digest, released_records
from .providers import AdapterError


def _ready(pine):
    for attempt in range(5):
        try:
            return Retry().call(lambda: checked_index(pine))
        except AdapterError as exc:
            if str(exc) != "index_not_ready" or attempt == 4:
                raise
            sleep(2)


def _count(index):
    stats = index.describe_index_stats(timeout=7)
    if NAMESPACE not in stats.namespaces:
        return None
    return stats.namespaces[NAMESPACE].vector_count


def _empty(index):
    guard_alias(index)
    require(_count(index) is None, "namespace_conflict")
    try:
        index.namespaces.describe(name=NAMESPACE, timeout=5)
    except NotFoundError:
        return
    raise AdapterError("namespace_conflict")


def _verify(index, records, spec, expected=None):
    ids = [r["id"] for r in records]
    for attempt in range(7):
        guard_alias(index)
        count = Retry().call(lambda: _count(index))
        require(count is None or count <= len(ids), "namespace_conflict")
        if count == len(ids):
            found = Retry().call(lambda: index.fetch(ids=ids, namespace=NAMESPACE, timeout=12)).vectors
            if set(found) == set(ids):
                for r in records:
                    key = r["id"]
                    item = found[key]
                    require(item.id == key and item.metadata == r["metadata"], "invalid_metadata")
                    vector = spec.check(item.values)
                    if expected is not None:
                        require(all(math.isclose(x, y, abs_tol=1e-6, rel_tol=1e-5)
                                    for x, y in zip(vector, expected[key], strict=True)),
                                "unverified_write")
                return count
        if attempt < 6:
            sleep(2)
    raise AdapterError("visibility_timeout")


def _batch(cache, offset, rows, embed, spec):
    path = cache / f"{MANIFEST}-{offset}.json"
    key = digest([MANIFEST, rows, "title-and-text-v1"])
    if path.exists():
        require(not path.is_symlink(), "invalid_cache")
        entry = json.loads(path.read_text(encoding="utf-8"))
        vectors = entry["vectors"]
        require(entry["digest"] == digest([key, vectors]), "invalid_cache")
    else:
        vectors = Retry().call(lambda: embed.embed_sections([r["metadata"] for r in rows]))
        require(len(vectors) == len(rows), "embedding_count_mismatch")
        for vector in vectors:
            spec.check(vector)
        cache.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump({"digest": digest([key, vectors]), "vectors": vectors}, stream)
    require(len(vectors) == len(rows), "invalid_cache")
    return [spec.check(v) for v in vectors]


def publish(cfg, *, authorized=False):
    require(authorized is True and cfg.mode == "LIVE" and cfg.namespace == NAMESPACE,
            "approval_required")
    plan = plan_for(cfg)
    records = released_records()
    require(len(records) == plan["sections"] == 45, "invalid_source")
    pine, embed = clients_for(cfg, plan)
    index = _ready(pine)
    before = Retry().call(lambda: _count(index))
    if before is not None:
        # A replay may verify the exact release, but can never overwrite an existing namespace.
        require(before == 45, "namespace_conflict")
        count = _verify(index, records, pine.spec)
        return {**provenance(cfg), "status": "verified_existing", "verified": count, "upserted": 0}
    _empty(index)
    cache = cfg.runtime / "guidance-vectors"
    require(not cache.is_symlink(), "invalid_cache")
    values = []
    for offset in range(0, 45, 15):
        values.extend(_batch(cache, offset, records[offset:offset+15], embed, pine.spec))
    vectors = [{**r, "values": v} for r, v in zip(records, values, strict=True)]
    require(plan_for(cfg) == plan and released_records() == records, "invalid_source")
    _empty(index)
    try:
        response = index.upsert(vectors=vectors, namespace=NAMESPACE, timeout=20)
        require(response.upserted_count == 45, "unexpected_count")
    except Exception as exc:
        if not transient(exc):
            raise
        # Uncertain write outcome: reconcile by reading, never resend a blind write.
    count = _verify(index, records, pine.spec, {r["id"]: r["values"] for r in vectors})
    return {**provenance(cfg), "status": "verified", "verified": count, "upserted": count}
