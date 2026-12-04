"""Audit saved extraction JSON against the source manifest and golden citations."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


VISUAL_TYPES = {"image", "chart", "diagram", "scanned_page"}
TEXT_TYPES = {"text", "title", "heading", "list_item", "caption", "footnote"}
METADATA = {"schema_version": None, "document_id": "document_id", "study_id": "study_id",
            "document_type": "kind", "version": "version", "effective_date": "effective_date",
            "title": "title", "access_scope": "access_scope"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive(value):
    return type(value) is int and value > 0


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def bounds(reference):
    """Return one-based column and row bounds of an A1 cell or range."""
    points = []
    for cell in str(reference).upper().split(":"):
        match = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", cell)
        if not match:
            return None
        letters, row = match.groups()
        column = 0
        for letter in letters:
            column = column * 26 + ord(letter) - ord("A") + 1
        points.append((column, int(row)))
    left, top = points[0]
    right, bottom = points[-1]
    if len(points) <= 2 and left <= right <= 16384 and top <= bottom <= 1048576:
        return left, top, right, bottom


def table_problem(table, region=None):
    if not isinstance(table, dict):
        return "table payload missing"
    rows, cols, cells = (table.get(key) for key in ("rows", "columns", "cells"))
    if not (positive(rows) and positive(cols) and isinstance(cells, list) and cells):
        return "invalid grid dimensions or empty cells"
    if region and (cols, rows) != (region[2] - region[0] + 1, region[3] - region[1] + 1):
        return "grid dimensions differ from worksheet range"
    occupied = set()
    for cell in cells:
        if not isinstance(cell, dict):
            return "invalid cell payload"
        row, col, height, width = (cell.get(key) for key in ("row", "column", "row_span", "column_span"))
        if not all(map(positive, (row, col, height, width))) or row + height - 1 > rows or col + width - 1 > cols:
            return "cell position or span exceeds grid"
        if type(cell.get("column_header")) is not bool:
            return "invalid column-header flag"
        if region:
            x, y = region[0] + col - 1, region[1] + row - 1
            if bounds(cell.get("cell")) != (x, y, x, y) or "value" not in cell:
                return "cell value or worksheet coordinate missing or invalid"
        elif not isinstance(cell.get("text"), str):
            return "missing cell text"
        area = {(r, c) for r in range(row, row + height) for c in range(col, col + width)}
        if occupied & area:
            return "overlapping cells"
        occupied.update(area)
    if not any(cell["column_header"] for cell in cells):
        return "no column headers identified"


def check_document(record, output, source_root, citations, report, totals):
    fmt = record["format"]
    declared_source = {key: record[key] for key in ("path", "format", "sha256")}
    source = (source_root / record["path"]).resolve()
    if not source.is_relative_to(source_root.resolve()):
        report("ERROR", "manifest source path escapes the corpus")
    else:
        try:
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
        except OSError as error:
            report("ERROR", f"source file unavailable ({error})")
        else:
            if digest != record["sha256"]:
                report("ERROR", "source SHA-256 differs from manifest")

    try:
        doc = read_json(output)
        if not isinstance(doc, dict):
            raise ValueError("expected a JSON object")
    except (OSError, ValueError) as error:
        report("ERROR", f"extraction unavailable ({error})")
        doc = {}
    else:
        totals[f"documents read ({fmt})"] += 1
        for field, manifest_field in METADATA.items():
            if doc.get(field) != (record.get(manifest_field) if manifest_field else 1):
                report("ERROR", f"{field} differs from expected metadata")
        if doc.get("source") != declared_source:
            report("ERROR", "extracted source path, format or SHA-256 differs from manifest")
        if doc.get("status") != "complete" or doc.get("issues") != []:
            report("ERROR", f"extraction status {doc.get('status')!r}, recorded issues {doc.get('issues')!r}")

    pages, sheets, visuals = defaultdict(list), defaultdict(list), Counter()
    page_count = record.get("page_count", 0)
    elements = doc.get("elements")
    if not isinstance(elements, list) or not elements:
        report("ERROR", "no extracted elements")
        elements = []
    for order, element in enumerate(elements, 1):
        if not isinstance(element, dict):
            report("ERROR", f"element {order} is not an object")
            continue
        kind = element.get("content_type")
        if (element.get("order") != order or "section" not in element
                or (element["section"] is not None and not nonempty(element["section"]))):
            report("ERROR", f"element {order} has invalid order or section")
        location = element.get("source_location")
        extra = element.get("source_locations", [])
        if not isinstance(extra, list) or (extra and extra[0] != location):
            report("ERROR", f"element {order} has inconsistent secondary locations")
            extra = []
        region = None
        for loc in [location, *extra[1:]]:
            if not isinstance(loc, dict):
                report("ERROR", f"element {order} is missing source location")
                continue
            if fmt == "xlsx":
                region = bounds(loc.get("range" if kind == "table" else "cell"))
                if region and nonempty(loc.get("sheet")):
                    sheets[loc["sheet"]].append(region)
                else:
                    report("ERROR", f"element {order} has invalid worksheet or cell range")
                continue
            page = loc.get("page" if fmt == "pdf" else "authored_page")
            if positive(page) and page <= page_count:
                pages[page].extend(value for value in (element.get("section"), element.get("text")) if nonempty(value))
            else:
                report("ERROR", f"element {order} points outside source pages ({page!r})")
            if fmt == "docx" and not positive(loc.get("block")):
                report("ERROR", f"element {order} has invalid Word block")
            if fmt == "pdf":
                box = loc.get("bbox")
                if not (loc.get("coordinate_system") == "top_left_points" and isinstance(box, list) and len(box) == 4
                        and all(type(n) in (float, int) and math.isfinite(n) for n in box)
                        and box[0] < box[2] and box[1] < box[3]):
                    report("ERROR", f"element {order} has invalid PDF bounding box")

        if kind == "table":
            if problem := table_problem(element.get("table"), region):
                report("WARNING" if problem == "no column headers identified" else "ERROR", f"table {order}: {problem}")
        elif kind in TEXT_TYPES:
            if not nonempty(element.get("text")):
                report("ERROR", f"{kind} element {order} is empty")
        elif kind in VISUAL_TYPES:
            visual = element.get("visual")
            status = visual.get("status") if isinstance(visual, dict) else None
            visuals[str(status)] += 1
            if status == "skipped":
                if not nonempty(visual.get("reason")):
                    report("ERROR", f"skipped visual {order} has no reason")
            elif status in {"verified", "unverified"}:
                if not nonempty(visual.get("text")) or not nonempty(visual.get("model")):
                    report("ERROR", f"visual {order} is missing description or model")
            else:
                report("ERROR", f"visual {order} has incomplete or unknown status {status!r}")
        else:
            report("ERROR", f"element {order} has unknown content type {kind!r}")

    if doc and doc.get("pending_visuals") != visuals["pending"]:
        report("ERROR", "pending visual count differs from saved elements")
    for status, count in visuals.items():
        totals[f"visuals {status}"] += count
        if status in {"unverified", "skipped"}:
            report("WARNING" if status == "unverified" else "INFO", f"{count} {status} visual region(s)")
    if fmt == "xlsx":
        expected = record["worksheet_count"]
        totals["worksheets represented"] += len(sheets)
        if len(sheets) != expected:
            report("ERROR", f"found {len(sheets)} of {expected} expected worksheets")
    else:
        totals[f"pages represented ({fmt})"] += len(pages)
        missing = sorted(set(range(1, page_count + 1)) - pages.keys())
        if missing:
            report("ERROR", f"pages without extracted elements {missing}")

    for case, location in citations:
        if "worksheet" in location:
            ranges = sheets.get(location["worksheet"], [])
            resolved = bool(location.get("ranges")) and all(
                covered(bounds(ref), ranges) for ref in location["ranges"])
        else:
            content = pages.get(location.get("page"))
            section = location.get("section")
            resolved = content is not None and (not section or normalize(section) in normalize(" ".join(content)))
        totals[f"citations {'resolved' if resolved else 'unresolved'}"] += 1
        if not resolved:
            report("ERROR", f"{case} citation not resolved {location}")


def covered(region, extracted):
    if not region:
        return False
    left, top, right, bottom = region
    return any(x <= left <= right <= xx and y <= top <= bottom <= yy for x, y, xx, yy in extracted)


def normalize(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def main():
    root = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=root / "documents" / "manifest.json")
    parser.add_argument("--extracted", type=Path, default=root / "extracted")
    parser.add_argument("--citations", type=Path, default=root / "eval_ground_truth" / "document_locations.json")
    args = parser.parse_args()
    try:
        records = read_json(args.manifest)["documents"]
        golden = read_json(args.citations)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot load validation inputs: {error}\n")

    issues, totals, citations = Counter(), Counter(), defaultdict(list)

    def report(severity, document, message):
        issues[severity] += 1
        print(f"{severity:<7} {document}  {message}")

    groups = list(golden["cases"].items())
    groups.extend((f"variant {i}", variant["locations"]) for i, variant in enumerate(golden["supplementary_variants"], 1))
    for case, documents in groups:
        for document, location in documents.items():
            citations[document].append((case, location))
    outputs, ids = set(), set()
    for record in records:
        document = record["document_id"]
        if document in ids:
            report("ERROR", document, "duplicate document ID in source manifest")
            continue
        ids.add(document)
        output = args.extracted / record["study_id"] / f"{document}.json"
        outputs.add(output)
        check_document(record, output, args.manifest.parent, citations.pop(document, []),
                       lambda severity, message: report(severity, document, message), totals)
    for document, references in sorted(citations.items()):
        totals["citations unresolved"] += len(references)
        report("ERROR", document, f"not in source manifest, cited by {', '.join(case for case, _ in references)}")
    for path in sorted(set(args.extracted.glob("*/*.json")) - outputs):
        report("WARNING", path.stem, f"extraction has no matching manifest entry ({path.parent.name})")

    print(f"\nManifest documents {len(records)} | Golden cases {len(golden['cases'])} | Supplementary variants {len(golden['supplementary_variants'])}")
    for label, count in sorted(totals.items()):
        print(f"{label}: {count}")
    print(" | ".join(f"{level} {issues[level]}" for level in ("ERROR", "WARNING", "INFO")))
    return int(bool(issues["ERROR"]))


if __name__ == "__main__":
    raise SystemExit(main())
