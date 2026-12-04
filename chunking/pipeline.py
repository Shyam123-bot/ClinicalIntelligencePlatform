"""Turn a unified extraction bundle into a validated document chunk set."""

from dataclasses import asdict
from hashlib import sha256
from itertools import groupby

from .context import NOTES, STRUCTURAL, VISUAL_TYPES, SourceSpan, represented, resolve_context, source_text, spans
from .schema import DocumentMetadata, _canonical, build_occurrence
from .table import OversizedTableRow, chunk_table
from .text import TEXT_TYPES, chunk_text
from .validate import validate_chunks
from .visual import chunk_field, chunk_visual, visual_issue


def input_fingerprint(extracted: dict) -> str:
    return sha256(_canonical(extracted).encode("utf-8")).hexdigest()


def _base_chunks(document, tokenizer, elements, exclusions, errors):
    for narrative, group in groupby(elements, key=lambda e: e["content_type"] in TEXT_TYPES):
        if narrative:
            yield from chunk_text(document, tokenizer, group)
            continue
        for element in group:
            kind, order = element["content_type"], element["order"]
            if kind == "table":
                try:
                    yield from chunk_table(document, tokenizer, element)
                except OversizedTableRow as error:
                    errors.append({"order": order, "code": "oversized_table_row", "row": error.row,
                                   "tokens": error.token_count, "maximum": error.max_tokens, "message": str(error)})
            elif kind in VISUAL_TYPES or kind == "scanned_page":
                if issue := visual_issue(element):
                    issue["source_location"] = element["source_location"]
                    if issue["status"] in {"skipped", "unsupported"}:
                        exclusions.append(issue)
                    else:
                        errors.append({"code": "incomplete_visual", "message": issue["reason"], **issue})
                else:
                    yield from chunk_visual(document, tokenizer, element)
            elif kind not in NOTES | STRUCTURAL:
                errors.append({"order": order, "code": "unsupported_element", "message": kind})


def _contextualize(chunk, candidates, by_order, covered, tokenizer):
    prefix = chunk.provenance["embedding_prefix"]
    body = chunk.text[len(prefix):]
    attached = []
    for span in dict.fromkeys(candidates):
        source = by_order[span.element_order]
        if span in covered and source["content_type"] not in STRUCTURAL:
            continue
        text = source_text(source, span.field)[span.start:span.end]
        if not represented(text, prefix + body):
            if span.field == "visual.native_text" and represented(text, source_text(source, "visual.text")):
                # Prefer recording this label where it already appears in a later description slice.
                continue
            candidate = prefix + text + "\n\n"
            if tokenizer.count(candidate + body, add_special_tokens=True) > tokenizer.config.max_tokens:
                continue
            prefix = candidate
        attached.append(span)
        covered.add(span)
    return chunk, prefix, attached


def _final_chunks(document, tokenizer, elements, base, excluded):
    by_order = {element["order"]: element for element in elements}
    contexts = resolve_context(elements, document.title)
    covered = set()
    prepared = []
    for chunk in base:
        primary = chunk.provenance["source_element_orders"]
        candidates = [span for order in primary for span in contexts.get(order, [])]
        prepared.append(_contextualize(chunk, candidates, by_order, covered, tokenizer))

    for element in elements:
        order, kind = element["order"], element["content_type"]
        pending = [(span, kind) for span in spans(element) if kind in NOTES | STRUCTURAL]
        if order not in excluded:
            pending.extend((span, kind) for field, kind in (("caption", "caption"), ("visual.native_text", "native_label"))
                           for span in spans(element, field))
        for span, content_type in pending:
            if span not in covered:
                for chunk in chunk_field(document, tokenizer, element, span, content_type=content_type):
                    prepared.append((chunk, chunk.provenance["embedding_prefix"], []))

    prepared.sort(key=lambda item: item[0].provenance["source_element_orders"][0])
    for ordinal, (chunk, prefix, attached) in enumerate(prepared):
        p = chunk.provenance
        primary = p["source_element_orders"]
        orders = sorted(set(primary) | {span.element_order for span in attached})
        body = chunk.text[len(p["embedding_prefix"]):]
        result = build_occurrence(document, tokenizer, body, elements=[by_order[order] for order in orders],
                                  ordinal=ordinal, content_type=p["content_type"], section=p["section"], prefix=prefix,
                                  table_rows=p.get("table_rows"), visual_verification=p.get("visual_verification"))
        result.provenance.update({**p, **result.provenance, "primary_element_orders": primary,
                                  "context_spans": [span._asdict() for span in attached]})
        yield asdict(result)


def chunk_document(extracted: dict, record: dict, tokenizer, *, revision_fingerprint: str | None = None) -> dict:
    document = DocumentMetadata.from_extraction(extracted, record, revision_fingerprint=revision_fingerprint)
    elements = extracted["elements"]
    result = {"schema_version": 1, "document": asdict(document), "input_sha256": input_fingerprint(extracted),
              "chunking_config_fingerprint": tokenizer.config.fingerprint, "chunks": [], "exclusions": []}
    errors = []
    if extracted.get("schema_version") != 1 or not elements or [e["order"] for e in elements] != list(range(1, len(elements) + 1)):
        errors.append({"code": "invalid_extraction", "message": "Expected schema 1 and contiguous source element orders"})
    else:
        if extracted.get("status") != "complete" or extracted.get("issues") or extracted.get("pending_visuals"):
            errors.append({"code": "incomplete_extraction", "message": "Extraction has outstanding issues"})
        try:
            base = list(_base_chunks(document, tokenizer, elements, result["exclusions"], errors))
            if not errors:
                excluded = {item["order"] for item in result["exclusions"]}
                result["chunks"] = list(_final_chunks(document, tokenizer, elements, base, excluded))
        except (KeyError, TypeError, ValueError) as error:
            errors.append({"code": "chunking_failed", "message": str(error)})
    if errors:
        warnings = [{"code": "unverified_visual", "order": element["order"]} for element in elements
                    if element["content_type"] in VISUAL_TYPES and not visual_issue(element)
                    and element["visual"]["status"] == "unverified"]
        warnings.extend({"code": "excluded_visual", **exclusion} for exclusion in result["exclusions"])
        result["validation"] = {"errors": errors, "warnings": warnings, "coverage": {}}
    else:
        result["validation"] = validate_chunks(result, extracted, document, tokenizer)
    result["status"] = "failed" if result["validation"]["errors"] else "complete"
    if result["status"] == "failed":
        result["chunks"] = []
    return result
