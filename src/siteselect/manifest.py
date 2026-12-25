"""Build a reproducible local plan. Only the pinned section JSON supplies records."""
import hashlib
import json
from collections import Counter

from .config import RELEASE, ROOT, inside
from .validate import require

SOURCE = "knowledge/corpus_sections.json"
SOURCE_SHA256 = "87ff2fcf23189552f13dd0e3ab39f590e8b11897edfedaea37a5124cace47fcf"
FIELDS = set(("chunk_id document_id title version section section_title status release_date "
              "source_file citation text").split())


def digest(value) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def released_records() -> list[dict]:
    raw = inside(ROOT, SOURCE).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, "unapproved corpus revision")
    payload = json.loads(raw)
    require(set(payload) == {"sections"} and len(payload["sections"]) == 45, "section count")
    docs, records = Counter(), {}
    for section in payload["sections"]:
        require(set(section) == FIELDS and all(isinstance(v, str) and v.strip()
                                               for v in section.values()), "section fields")
        doc, number, key = section["document_id"], section["section"], section["chunk_id"]
        require(number in {"1", "2", "3"} and key == f"{doc}-S{number}" and key not in records,
                "section identity")
        require((section["status"], section["version"], section["release_date"])
                == ("released", "1.0", RELEASE), "release metadata")
        require(section["citation"] == f"[{doc} v1.0 §{number}]"
                and section["text"].startswith(section["citation"]), "citation")
        docs[doc] += 1
        records[key] = {"id": key, "metadata": section}
    require(len(docs) == 15 and set(docs.values()) == {3}, "document coverage")
    return [records[k] for k in sorted(records)]


def dry_run(embedding: str, dimension: int, *, measured=False) -> dict:
    """Use measured=True only for the width returned by an authorized live embedding."""
    records = released_records()
    spec = {"model": embedding, "dimension": dimension, "metric": "cosine", "type": "dense"}
    namespace = "siteselect-week4-" + digest([SOURCE_SHA256, spec])[:20]
    entries = []
    for record in records:
        metadata = record["metadata"].copy()
        text = metadata.pop("text")
        entries.append({**metadata, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "record_sha256": digest(record)})
    plan = {"mode": "LIVE" if measured else "MOCK", "operation": "dry_run", "source": SOURCE,
            "source_sha256": SOURCE_SHA256, "namespace": namespace,
            "embedding_plan": spec, "dimension_verified_live": measured,
            "index_check": "see_smoke_result" if measured else "pending_live_authorization", "writes": 0,
            "documents": len({e["document_id"] for e in entries}),
            "sections": len(entries), "entries": entries}
    return {**plan, "manifest_sha256": digest(plan)}
