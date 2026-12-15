"""Check published chunk candidates against their unified extraction sources."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
import re

from .context import NOTES, STRUCTURAL, VISUAL_TYPES, SourceSpan, represented, resolve_context, source_text, spans
from .schema import occurrence_id
from .table import _grid, _markdown, _markdown_rows, _sheet_range
from .text import SEPARATOR, TEXT_TYPES
from .visual import visual_issue


def _slice(by_order: dict, span: SourceSpan) -> str:
    if span.field not in {"text", "caption", "visual.text", "visual.native_text"}:
        raise ValueError(f"Unknown source field {span.field!r}")
    text = source_text(by_order[span.element_order], span.field)
    if not 0 <= span.start < span.end <= len(text):
        raise ValueError(f"Source span is outside element {span.element_order} field {span.field}")
    return text[span.start:span.end]


def _covered(required: SourceSpan, found: list[tuple[int, int]]) -> bool:
    cursor = required.start
    for start, end in sorted(found):
        if start > cursor:
            break
        cursor = max(cursor, end)
    return cursor >= required.end


def valid_source_location(location: dict, fmt: str) -> bool:
    if fmt == "pdf":
        box = location.get("bbox")
        return (type(location.get("page")) is int and location["page"] > 0 and isinstance(box, list)
                and len(box) == 4 and all(type(value) in (int, float) and isfinite(value) for value in box)
                and box[0] < box[2] and box[1] < box[3]
                and location.get("coordinate_system") == "top_left_points")
    if fmt == "docx":
        return all(type(location.get(key)) is int and location[key] > 0 for key in ("block", "authored_page"))
    sheet, address = location.get("sheet"), location.get("range") or location.get("cell")
    return (fmt == "xlsx" and isinstance(sheet, str) and bool(sheet.strip()) and isinstance(address, str)
            and bool(re.fullmatch(r"[A-Z]+[1-9]\d*(?::[A-Z]+[1-9]\d*)?", address)))


def _table_source(element: dict):
    table = element["table"]
    grid = _grid(table)
    headers = {cell["row"] for cell in table["cells"] if cell.get("column_header")}
    location = element["source_location"]
    if "sheet" in location:
        full_range = _sheet_range(location, 0, len(grid))
        if full_range != location["range"] and full_range != f"{location['range']}:{location['range']}":
            raise ValueError("Worksheet range does not match table row count")
        left, right = re.findall(r"([A-Z]+)[0-9]+", full_range)
        def column(letters):
            result = 0
            for letter in letters:
                result = result * 26 + ord(letter) - ord("A") + 1
            return result
        if column(right) - column(left) + 1 != table["columns"]:
            raise ValueError("Worksheet range does not match table column count")
        top = int(re.search(r"\d+", full_range).group())
        for cell in table["cells"]:
            address = re.fullmatch(r"([A-Z]+)([1-9]\d*)", cell.get("cell", ""))
            if (not address or column(address[1]) != column(left) + cell["column"] - 1
                    or int(address[2]) != top + cell["row"] - 1):
                raise ValueError("Excel cell address does not match its table position")
    return grid, _markdown_rows(grid), headers


def _check_table(element, table_source, provenance, body):
    grid, lines, headers = table_source
    first, last = provenance["table_rows"]
    levels = provenance["table_header_rows"]
    if (not 1 <= first <= last <= len(grid) or levels != sorted(set(levels)) or not set(levels) <= headers):
        raise ValueError("Invalid table row or header bounds")
    group = set(range(first, last + 1))
    if group == set(range(1, len(grid) + 1)):
        applicable = headers
    else:
        # A split group inherits the nearest preceding contiguous header block.
        applicable = group & headers
        if not applicable:
            end = max((row for row in headers if row < first), default=0)
            while end in headers:
                applicable.add(end)
                end -= 1
    if set(levels) != applicable:
        raise ValueError("Table group does not carry its applicable headers")
    rows = sorted(group | applicable)
    cells = {(cell["row"], cell["column"]): cell for row in rows for cell in grid[row - 1] if cell is not None}
    if provenance["table_cells"] != [cells[key] for key in sorted(cells)]:
        raise ValueError("Missing or changed source table cells")
    expected = _markdown([lines[row - 1] for row in rows], len(grid[0]), rows[0] in headers)
    if body != expected:
        raise ValueError("Markdown does not match the selected source rows and cells")
    location = element["source_location"]
    if "sheet" in location:
        expected_ranges = {"rows": _sheet_range(location, first - 1, last),
                           "headers": [_sheet_range(location, row - 1, row) for row in levels]}
        if provenance.get("worksheet_ranges") != expected_ranges:
            raise ValueError("Invalid worksheet chunk ranges")
    if provenance.get("table_continued_from") != element["table"].get("continued_from"):
        raise ValueError("Table continuation provenance differs from extraction")
    return rows, cells


def validate_chunks(bundle: dict, extracted: dict, document, tokenizer) -> dict:
    errors, warnings = [], []
    coverage = defaultdict(lambda: {"required": 0, "covered": 0})
    by_order = {e["order"]: e for e in extracted["elements"]}
    contexts = resolve_context(extracted["elements"], document.title)
    text_ranges, table_rows, table_cells = defaultdict(list), defaultdict(set), defaultdict(set)
    table_ends, field_ends = defaultdict(int), defaultdict(int)
    table_sources, ids = {}, set()
    metadata = asdict(document)
    config = tokenizer.config.fingerprint
    excluded = {}
    previous_order, previous_body = 0, ""
    narrative_end = (0, 0)

    def error(code, message, **details):
        errors.append({"code": code, "message": message, **details})

    def measured(kind, covered):
        coverage[kind]["required"] += 1
        coverage[kind]["covered"] += int(bool(covered))

    if bundle.get("document") != metadata or bundle.get("chunking_config_fingerprint") != config:
        error("metadata", "Document envelope metadata or configuration differs")
    if extracted.get("status") != "complete" or extracted.get("issues") or extracted.get("pending_visuals"):
        error("incomplete_extraction", "Extraction has outstanding issues")
    for item in bundle["exclusions"]:
        order = item["order"]
        if order in excluded:
            error("visual_exclusion", "Duplicate exclusion", order=order)
        excluded[order] = item
    for order, item in excluded.items():
        element = by_order.get(order)
        expected = visual_issue(element) if element and element["content_type"] in VISUAL_TYPES | {"scanned_page"} else None
        if (not expected or expected["status"] not in {"skipped", "unsupported"}
                or item != {**expected, "source_location": element["source_location"]}):
            error("visual_exclusion", "Exclusion does not match the source visual", order=order)

    for ordinal, chunk in enumerate(bundle["chunks"]):
        try:
            p = chunk["provenance"]
            primary, locations, identifier = p["primary_element_orders"], p["source_locations"], chunk["occurrence_id"]
            if not primary or primary != sorted(set(primary)) or primary[0] < previous_order:
                raise ValueError("Unordered or missing primary element references")
            previous_order = primary[0]
            if any(order in excluded for order in primary):
                raise ValueError("Excluded visual contributes to an embedding input")
            context = [SourceSpan(**span) for span in p["context_spans"]]
            allowed = {span for order in primary for span in contexts.get(order, [])}
            if not set(context) <= allowed or len(context) != len(set(context)):
                raise ValueError("Unresolved or duplicate context reference")
            orders = sorted(set(primary) | {span.element_order for span in context})
            expected_locations = []
            for order in orders:
                item = by_order[order]
                first = item["source_location"]
                expected_locations.extend({"element_order": order, **loc} for loc in
                                          [first, *(loc for loc in item.get("source_locations", []) if loc != first)])
            if p["source_element_orders"] != orders or locations != expected_locations:
                raise ValueError("Source locations or orders do not match the recorded extraction")
            if not all(valid_source_location(loc, document.source["format"]) for loc in locations):
                raise ValueError("Invalid source coordinates")
            if any(p.get(key) != value for key, value in metadata.items()) or p["chunking_config_fingerprint"] != config:
                raise ValueError("Chunk document metadata or configuration differs")
            if p["section"] != by_order[primary[0]].get("section"):
                raise ValueError("Chunk section differs from its primary source")
            expected_id = occurrence_id(document, config, locations, p.get("table_rows"), ordinal)
            if p["ordinal"] != ordinal or identifier in ids or identifier != expected_id:
                raise ValueError("Duplicate or nonreproducible occurrence ID or ordinal")
            ids.add(identifier)
            text, prefix = chunk["text"], p["embedding_prefix"]
            if not text.startswith(prefix) or tokenizer.validate_input(text) != p["token_count"]:
                raise ValueError("Embedding prefix or token count differs")
            if sha256(text.encode("utf-8")).hexdigest() != chunk["content_sha256"]:
                raise ValueError("Content SHA-256 differs from embedding input")
            body = text[len(prefix):]
            for span in context:
                if not represented(_slice(by_order, span), text):
                    raise ValueError("Attached context is missing from the embedding input")
                text_ranges[span.element_order, span.field].append((span.start, span.end))

            kind = p["content_type"]
            if kind == "table":
                order, = primary
                element = by_order[order]
                if order not in table_sources:
                    table_sources[order] = _table_source(element)
                rows, cells = _check_table(element, table_sources[order], p, body)
                first, last = p["table_rows"]
                if first <= table_ends[order]:
                    raise ValueError("Original table row groups are out of order or duplicated")
                table_ends[order] = last
                table_rows[order].update(rows)
                table_cells[order].update(cells)
            else:
                ranges = [SourceSpan(**{"field": "text", **span}) for span in p["source_text_spans"]]
                if [span.element_order for span in ranges] != primary:
                    raise ValueError("Text spans do not match the primary element references")
                expected = SEPARATOR.join(_slice(by_order, span) for span in ranges)
                if kind == "text":
                    start, stop = primary[0], primary[-1]
                    if any(e["content_type"] not in TEXT_TYPES or e.get("section") != p["section"]
                           for e in (by_order[order] for order in range(start, stop + 1))):
                        raise ValueError("Narrative chunk crosses an artifact or section boundary")
                    if body not in {lead + expected + tail for lead in ("", "\n", SEPARATOR)
                                    for tail in ("", "\n", SEPARATOR)}:
                        raise ValueError("Narrative body differs from recorded source spans")
                    overlap = p["overlap_chars"]
                    if not 0 <= overlap < len(body) or (overlap and not previous_body.endswith(body[:overlap])):
                        raise ValueError("Overlap is not an exact suffix of the previous narrative chunk")
                    if any(span.field != "text" for span in ranges):
                        raise ValueError("Narrative spans must refer to source text")
                    endpoint = ranges[-1].element_order, ranges[-1].end
                    if endpoint <= narrative_end:
                        raise ValueError("Narrative source spans do not advance in reading order")
                    narrative_end = endpoint
                else:
                    span, = ranges
                    source_kind = by_order[primary[0]]["content_type"]
                    expected_kind = {"caption": "caption", "visual.native_text": "native_label"}.get(span.field, source_kind)
                    if (body != expected or kind != expected_kind
                            or (span.field == "visual.text") != (kind in VISUAL_TYPES)):
                        raise ValueError("Artifact text or type differs from the recorded source span")
                    field = span.element_order, span.field
                    if span.start < field_ends[field]:
                        raise ValueError("Artifact source spans are out of order or duplicated")
                    field_ends[field] = span.end
                if kind in VISUAL_TYPES:
                    info = by_order[primary[0]]["visual"]
                    if p.get("visual_verification") != {key: info[key] for key in ("status", "model")}:
                        raise ValueError("Visual verification provenance differs from extraction")
                for span in ranges:
                    text_ranges[span.element_order, span.field].append((span.start, span.end))
            previous_body = body if kind == "text" else ""
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            error("invalid_chunk", str(exc), ordinal=ordinal)

    for order, element in by_order.items():
        kind = element["content_type"]
        if kind == "table":
            table = element["table"]
            for row in range(1, table["rows"] + 1):
                found = row in table_rows[order]
                measured("table_rows", found)
                if not found:
                    error("coverage", "Table row missing", order=order, row=row)
            for cell in table["cells"]:
                found = (cell["row"], cell["column"]) in table_cells[order]
                measured("table_cells", found)
                if not found:
                    error("coverage", "Table cell missing", order=order, row=cell["row"], column=cell["column"])
            if not any(cell.get("column_header") for cell in table["cells"]):
                warnings.append({"code": "missing_table_headers", "order": order})
        fields = [("caption", "caption")]
        if kind in TEXT_TYPES | NOTES | STRUCTURAL:
            fields.append(("text", "narrative" if kind in TEXT_TYPES else kind))
        if kind in VISUAL_TYPES | {"scanned_page"}:
            issue = visual_issue(element)
            if order in excluded:
                warnings.append({"code": "excluded_visual", **excluded[order]})
                continue
            if issue:
                error("visual_exclusion", "Visual is incomplete or its exclusion is missing", order=order)
            if (element.get("visual") or {}).get("status") == "unverified":
                warnings.append({"code": "unverified_visual", "order": order})
            fields.extend([("visual.text", "visual_description"), ("visual.native_text", "native_label")])
        for field, label in fields:
            for required in spans(element, field):
                found = _covered(required, text_ranges[order, field])
                measured(label, found)
                if not found:
                    error("coverage", f"Source {label} span missing", order=order, field=field)
    return {"errors": errors, "warnings": warnings, "coverage": dict(coverage)}
