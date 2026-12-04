"""Combine native PDF layout and separate visual observations."""

from collections import defaultdict
import re

import fitz


def location(page, box):
    return {"page": page, "bbox": [round(n, 2) for n in box], "coordinate_system": "top_left_points"}


class Pdf:
    def __init__(self, vision, threads):
        self.vision, self.threads = vision, threads
        self.converter = None

    def native(self, path, issues):
        if self.converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions, TableFormerMode
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(do_ocr=False, do_table_structure=True,
                                         accelerator_options=AcceleratorOptions(num_threads=self.threads))
            options.table_structure_options.mode = TableFormerMode.ACCURATE
            self.converter = DocumentConverter(allowed_formats=[InputFormat.PDF],
                                               format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        result = self.converter.convert(path, raises_on_error=False)
        for error in result.errors:
            issues.append({"message": error.error_message, "stage": "docling"})
        if result.status.value != "success":
            issues.append({"message": f"Docling status: {result.status.value}", "stage": "docling"})
        document = result.document
        for item, level in document.iterate_items():
            positions = [location(p.page_no, (bbox.l, bbox.t, bbox.r, bbox.b))
                         for p in item.prov
                         for bbox in [p.bbox.to_top_left_origin(document.pages[p.page_no].size.height)]]
            if not positions:
                continue
            kind = item.label.value
            normalized = {"section_header": "heading", "paragraph": "text"}.get(kind, kind)
            element = {"source_location": positions[0], "content_type": normalized}
            if len(positions) > 1:
                element["source_locations"] = positions
            if kind == "table":
                cells = [{"row": c.start_row_offset_idx+1, "column": c.start_col_offset_idx+1,
                          "row_span": c.row_span, "column_span": c.col_span, "column_header": c.column_header,
                          "row_header": c.row_header, "row_section": c.row_section, "text": c.text}
                         for c in item.data.table_cells]
                element["table"] = {"rows": item.data.num_rows, "columns": item.data.num_cols, "cells": cells}
            elif kind != "picture":
                if not getattr(item, "text", "").strip():
                    continue
                element["text"] = item.text
                element["level"] = level
                marker = getattr(item, "marker", "")
                if marker:
                    element["list_marker"] = marker
                if kind in ("text", "paragraph", "list_item") and re.match(r"^\[\d+\](\s|$)", marker or item.text):
                    element["content_type"] = "footnote"
            if getattr(item, "captions", None):
                element["caption"] = item.caption_text(document)
            yield element

    def view(self, page, box, kind, issues):
        source = location(page.number + 1, box)
        result = {"content_type": kind, "source_location": source,
                  "visual": {"model": self.vision.name, "status": "pending"}}
        if kind != "scanned_page" and (labels := page.get_textbox(box).strip()):
            result["visual"]["native_text"] = labels
        if self.vision.name is None or self.vision.blocked:
            return result
        try:
            pixels = page.get_pixmap(dpi=144, clip=box, alpha=False)
            text, truncated = self.vision.describe(pixels.tobytes("png"), kind)
            if not text:
                raise ValueError("VLM returned no transcription")
            result["visual"].update(status="truncated" if truncated else "unverified", text=text)
            if truncated:
                issues.append({"source_location": source, "message": "VLM exceeded its output limit.", "stage": "vlm"})
        except Exception as error:
            result["visual"]["status"] = "failed"
            issues.append({"source_location": source, "message": str(error), "stage": "vlm"})
        return result

    def extract(self, path, record, issues):
        with fitz.open(path) as pdf:
            scan_pages = {page.number+1 for page in pdf if record.get("scan")
                          or (not page.get_text().strip() and page.get_image_info())}
            native = defaultdict(list)
            if len(scan_pages) != len(pdf):
                for element in self.native(path, issues):
                    native[element["source_location"]["page"]].append(element)
            section = None
            continued = None
            exhibit = record.get("visual_exhibit", {})
            for page in pdf:
                number = page.number + 1
                if number in scan_pages:
                    yield self.view(page, page.rect, "scanned_page", issues)
                    continue
                regions = visual_regions(page, record)
                recognized = regions[:]
                for element in native[number]:
                    if element["content_type"] == "picture":
                        box = fitz.Rect(element["source_location"]["bbox"])
                        if any(box.intersects(region) for region, _ in recognized):
                            continue
                        table = recover_table(page, box)
                        if table:
                            element.update(content_type="table", table=table, method="native_grid_recovery")
                        else:
                            recognized.append((box, "image"))
                            regions.append((box, "image"))
                            regions.sort(key=lambda region: region[0].y0)
                            continue
                    top = element["source_location"]["bbox"][1]
                    while regions and regions[0][0].y0 < top:
                        box, kind = regions.pop(0)
                        heading = element.get("text") if element["content_type"] in ("title", "heading") else None
                        yield {**self.view(page, box, kind, issues), "section": heading or section}
                    if element["content_type"] in ("title", "heading"):
                        section = element["text"]
                    if (element["content_type"] == "table" and exhibit.get("type") == "multi-page table"
                            and exhibit["first_page"] <= number <= exhibit["last_page"]):
                        table = element["table"]
                        for cell in table["cells"]:
                            cell["column_header"] = cell["row"] <= 3
                        if continued:
                            table["continued_from"] = continued
                        continued = element["source_location"]
                    yield {**element, "section": section}
                for box, kind in regions:
                    yield {**self.view(page, box, kind, issues), "section": section}

    def enrich(self, path, bundle, config, record):
        issues = [issue for issue in bundle["issues"] if issue.get("stage") != "vlm"]
        exhibit = record.get("visual_exhibit", {})
        continued = None
        with fitz.open(path) as pdf:
            for element in bundle["elements"]:
                source = element["source_location"]
                page = pdf[source["page"]-1]
                kind = element["content_type"]
                if kind == "section_header":
                    element["content_type"] = "heading"
                if kind == "table" and exhibit.get("type") == "multi-page table" and (
                        exhibit["first_page"] <= source["page"] <= exhibit["last_page"]):
                    for cell in element["table"]["cells"]:
                        cell["column_header"] = cell["row"] <= 3
                    if continued:
                        element["table"]["continued_from"] = continued
                    continued = source
                if kind == "list_item":
                    printed = page.get_textbox(fitz.Rect(source["bbox"]) + (-1, -1, 1, 1))
                    if match := re.match(r"^\s*(\[\d+\])\s", printed):
                        element.update(content_type="footnote", list_marker=match[1])
                if "visual" not in element:
                    continue
                if bundle.get("vision") == config and element["visual"]["status"] == "unverified":
                    continue
                box = fitz.Rect(source["bbox"])
                if kind == "image" and not any(box.intersects(info["bbox"]) for info in page.get_image_info()):
                    if table := recover_table(page, box):
                        element.pop("visual")
                        element.update(content_type="table", table=table, method="native_grid_recovery")
                        continue
                visual = self.view(page, box, kind, issues)
                element["visual"] = visual["visual"]
        pending = sum(element.get("visual", {}).get("status") == "pending" for element in bundle["elements"])
        bundle.update(vision=config, issues=issues, pending_visuals=pending, status="partial" if issues or pending else "complete")


def visual_regions(page, record):
    exhibit = record.get("visual_exhibit", {})
    if exhibit.get("first_page", 0) <= page.number+1 <= exhibit.get("last_page", 0):
        kind = exhibit["type"]
        if "chart" in kind or "workflow" in kind:
            return [(page.rect, "chart" if "chart" in kind else "diagram")]
    regions = [(fitz.Rect(i["bbox"]), "image") for i in page.get_image_info()]
    for title, kind, following in [
        ("by site (", "chart", "Custody checkpoints"),
        ("Custody checkpoints", "diagram", "Origin label example"),
    ]:
        hits, ends = page.search_for(title), page.search_for(following)
        if hits and ends and hits[0].y0 < ends[0].y0:
            regions.append((fitz.Rect(38, hits[0].y0-2, page.rect.width-38, ends[0].y0-2), kind))
    return sorted([(box & page.rect, kind) for box, kind in regions if not (box & page.rect).is_empty],
                  key=lambda item: (item[0].y0, item[0].x0))


def recover_table(page, box):
    # Docling occasionally labels alternating filled table rows as a picture.
    shaded = [d for d in page.get_drawings() if d.get("fill") and box.intersects(d["rect"])]
    if len(shaded) < 2 or not page.get_textbox(box).strip():
        return None
    for table in page.find_tables(clip=box, vertical_strategy="text", horizontal_strategy="text").tables:
        if table.col_count < 2:
            continue
        rows = []
        words = page.get_text("words", clip=box, sort=True)
        for row, values in zip(table.rows, table.extract()):
            if not any(value and value.strip() for value in values):
                continue
            if row.cells[-1] is not None:
                left, top, _, bottom = row.cells[-1]
                values[-1] = " ".join(w[4] for w in words
                                      if w[0] >= left - 1 and top <= (w[1]+w[3])/2 < bottom)
            rows.append([value or "" for value in values])
        if len(rows) > 1:
            cells = [{"row": row, "column": col, "row_span": 1, "column_span": 1,
                      "column_header": row == 1, "text": text}
                     for row, values in enumerate(rows, 1) for col, text in enumerate(values, 1)]
            return {"rows": len(rows), "columns": table.col_count, "cells": cells}
    return None
