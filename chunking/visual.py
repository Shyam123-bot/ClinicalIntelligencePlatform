"""Chunk saved visual text and report unavailable visual regions."""

from collections.abc import Iterator

from ingestion.contracts import ChunkOccurrence

from .context import SourceSpan, section_prefix, source_text
from .schema import DocumentMetadata, build_occurrence
from .text import paragraph_parts
from .tokenizer import ChunkTokenizer


def visual_issue(element: dict) -> dict | None:
    info = element.get("visual") or {}
    status = info.get("status")
    order = element["order"]
    if element["content_type"] == "scanned_page":
        return {"order": order, "status": "unsupported", "reason": "Scanned pages are outside chunking scope"}
    if status == "skipped" and info.get("reason"):
        return {"order": order, "status": status, "reason": info["reason"]}
    if status not in {"verified", "unverified"} or not info.get("model") or not source_text(element, "visual.text").strip():
        return {"order": order, "status": "invalid_skipped" if status == "skipped" else status,
                "reason": "Visual extraction is incomplete or missing description/model"}
    return None


def chunk_field(document: DocumentMetadata, tokenizer: ChunkTokenizer, element: dict, span: SourceSpan, *,
                content_type: str, verification: dict | None = None) -> Iterator[ChunkOccurrence]:
    section = element.get("section")
    text = source_text(element, span.field)[span.start:span.end]
    prefix = section_prefix(section, tokenizer) if text.strip() != (section or "").strip() else ""
    if verification:
        label = "Unverified visual description" if verification["status"] == "unverified" else "Visual description"
        prefix = prefix + label + "\n\n"
        if tokenizer.count(prefix, add_special_tokens=True) >= tokenizer.config.target_tokens:
            prefix = label + "\n\n"
    start, group = span.start, ""
    for part in paragraph_parts(text, tokenizer, prefix):
        if group and tokenizer.count(prefix + group + part, add_special_tokens=True) > tokenizer.config.max_tokens:
            yield _field_occurrence(document, tokenizer, element, span, start, group, content_type, prefix, verification)
            start += len(group)
            group = ""
        group += part
    if group:
        yield _field_occurrence(document, tokenizer, element, span, start, group, content_type, prefix, verification)


def _field_occurrence(document, tokenizer, element, span, start, text, kind, prefix, verification) -> ChunkOccurrence:
    chunk = build_occurrence(document, tokenizer, text, elements=[element], ordinal=0,
                             content_type=kind, section=element.get("section"), prefix=prefix,
                             visual_verification=verification)
    chunk.provenance["source_text_spans"] = [
        SourceSpan(span.element_order, span.field, start, start + len(text))._asdict()
    ]
    return chunk


def chunk_visual(document: DocumentMetadata, tokenizer: ChunkTokenizer, element: dict) -> Iterator[ChunkOccurrence]:
    if issue := visual_issue(element):
        if issue["status"] in {"skipped", "unsupported"}:
            return
        raise ValueError(issue["reason"])
    info = element["visual"]
    span = SourceSpan(element["order"], "visual.text", 0, len(info["text"]))
    yield from chunk_field(document, tokenizer, element, span, content_type=element["content_type"],
                           verification={key: info[key] for key in ("status", "model")})
