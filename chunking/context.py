"""Resolve context from explicit links or corroborating source evidence."""

from collections import defaultdict
import re
from typing import NamedTuple


VISUAL_TYPES = {"image", "chart", "diagram"}
ARTIFACTS = VISUAL_TYPES | {"table"}
STRUCTURAL = {"heading", "title"}
NOTES = {"caption", "footnote"}


class SourceSpan(NamedTuple):
    element_order: int
    field: str
    start: int
    end: int


def source_text(element: dict, field: str = "text") -> str:
    if field.startswith("visual."):
        return (element.get("visual") or {}).get(field.split(".")[1]) or ""
    return element.get(field) or ""


def spans(element: dict, field: str = "text") -> list[SourceSpan]:
    text = source_text(element, field)
    if field == "visual.native_text":
        return [SourceSpan(element["order"], field, m.start(), m.end())
                for m in re.finditer(r"[^\r\n]+", text) if m.group().strip()]
    return [SourceSpan(element["order"], field, 0, len(text))] if text.strip() else []


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def represented(text: str, container: str) -> bool:
    return f" {normalize(text)} " in f" {normalize(container)} "


def section_prefix(section: str | None, tokenizer) -> str:
    prefix = f"{section}\n\n" if section else ""
    return prefix if tokenizer.count(prefix, add_special_tokens=True) < tokenizer.config.target_tokens else ""


def _caption_match(note: dict, artifact: dict) -> bool:
    text = source_text(note)
    if inline := artifact.get("caption"):
        if normalize(text) == normalize(inline):
            return True
    cue = re.match(r"^\s*(table|fig(?:ure)?\.?|chart|diagram|image|workflow)\b", text, re.IGNORECASE)
    if not cue or (cue[1].casefold() == "table") != (artifact["content_type"] == "table"):
        return False
    a, b = (item["source_location"].get("bbox") for item in (note, artifact))
    if not a or not b:
        return False
    gap = max(a[1] - b[3], b[1] - a[3], 0)
    return gap <= 36 and min(a[2], b[2]) > max(a[0], b[0])


def _note_target(note: dict, nearby: list[dict], explicit: set[int]) -> int | None:
    if explicit:
        return next(iter(explicit)) if len(explicit) == 1 else None
    kind = note["content_type"]
    source = note["source_location"]
    matches = []
    for artifact in nearby:
        if artifact["content_type"] not in ARTIFACTS:
            continue
        location = artifact["source_location"]
        if kind == "footnote" and source.get("note") is not None and source.get("block") == location.get("block"):
            matches.append(artifact["order"])
        elif source.get("page") is not None and source["page"] == location.get("page"):
            if kind == "caption" and _caption_match(note, artifact):
                matches.append(artifact["order"])
            if kind == "footnote" and note.get("section") == artifact.get("section"):
                marker = note.get("list_marker") or re.match(r"^\[\d+\]", source_text(note))
                marker = marker.group() if isinstance(marker, re.Match) else marker
                values = [str(c.get("text", c.get("value", ""))) for c in artifact.get("table", {}).get("cells", [])]
                values.append(source_text(artifact, "visual.native_text"))
                if marker and any(marker in value for value in values):
                    matches.append(artifact["order"])
    return matches[0] if len(matches) == 1 else None


def resolve_context(elements: list[dict], document_title: str | None) -> dict[int, list[SourceSpan]]:
    """Find reusable headings and uniquely supported caption or footnote links."""
    by_order = {e["order"]: e for e in elements}
    explicit = defaultdict(set)
    document_titles, sheet_titles, headings, result = [], {}, {}, defaultdict(list)
    for e in elements:
        if e["content_type"] in ARTIFACTS:
            for field in ("caption_order", "footnote_orders"):
                references = e.get("context", {}).get(field, [])
                for order in references if isinstance(references, list) else [references]:
                    if order in by_order and by_order[order]["content_type"] in NOTES:
                        explicit[order].add(e["order"])
        elif e["content_type"] in NOTES and e.get("target_order") in by_order:
            target = e["target_order"]
            if by_order[target]["content_type"] in ARTIFACTS:
                explicit[e["order"]].add(target)

    for i, e in enumerate(elements):
        order, kind = e["order"], e["content_type"]
        sheet = e["source_location"].get("sheet")
        section = e.get("section")
        if kind in STRUCTURAL:
            text = source_text(e)
            if text and document_title and normalize(text) == normalize(document_title):
                document_titles = spans(e)
            if kind == "title" and sheet:
                sheet_titles[sheet] = spans(e)
            if text:
                headings[sheet, normalize(text)] = spans(e)
        elif kind in NOTES:
            target = _note_target(e, elements[max(0, i - 4):i + 5], explicit[order])
            if target is not None:
                result[target].extend(spans(e))
        else:
            result[order].extend(headings.get((sheet, normalize(section or "")), []))
            result[order].extend(sheet_titles.get(sheet, document_titles))
            if kind in ARTIFACTS:
                result[order].extend(spans(e, "caption"))
            if kind in VISUAL_TYPES:
                result[order].extend(spans(e, "visual.native_text"))
    return result
