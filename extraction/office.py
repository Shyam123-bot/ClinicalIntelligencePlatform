"""Read Word blocks and Excel worksheets in source order."""

from collections import Counter

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from lxml import etree
from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter, range_boundaries


def word(path, issues):
    doc = Document(path)
    notes = {}
    for relation in doc.part.rels.values():
        if relation.reltype.endswith(("/footnotes", "/endnotes")):
            for note in etree.fromstring(relation.target_part.blob):
                key = (etree.QName(note).localname, note.get(qn("w:id")))
                notes[key] = "\n".join(Paragraph(p, doc).text for p in note.findall(qn("w:p")))

    section = None
    page = 1
    for number, block in enumerate(doc.iter_inner_content(), 1):
        location = {"block": number, "authored_page": page}
        page += len(block._element.xpath(".//w:br[@w:type='page']"))
        if isinstance(block, Paragraph):
            style = block.style.name
            kind = {"Title": "title", "Caption": "caption", "Footnote Text": "footnote"}.get(style, "text")
            if style.startswith("Heading"):
                kind, section = "heading", block.text
            if block.text.strip():
                yield {"content_type": kind, "section": section, "source_location": location,
                       "text": block.text, "style": style}
        else:
            cells, seen = [], set()
            rows = [(row, row.cells) for row in block.rows]
            spans = Counter(xml for _, row_cells in rows for xml in {cell._tc for cell in row_cells})
            for row_index, (row, row_cells) in enumerate(rows, 1):
                for column, cell in enumerate(row_cells, row.grid_cols_before + 1):
                    if cell._tc in seen:
                        continue
                    seen.add(cell._tc)
                    cells.append({"row": row_index, "column": column, "column_span": cell.grid_span,
                                  "row_span": spans[cell._tc],
                                  "column_header": row_index == 1 or bool(row._tr.xpath("./w:trPr/w:tblHeader")),
                                  "text": cell.text})
            yield {"content_type": "table", "section": section, "source_location": location,
                   "table": {"rows": len(block.rows), "columns": len(block.columns), "cells": cells}}
        for tag in block._element.xpath(".//w:footnoteReference | .//w:endnoteReference"):
            key = (etree.QName(tag).localname.removesuffix("Reference"), tag.get(qn("w:id")))
            if key in notes:
                yield {"content_type": "footnote", "section": section,
                       "source_location": {**location, "note": key[1]}, "text": notes[key]}
        if block._element.xpath(".//w:drawing | .//w:pict"):
            issues.append({"source_location": location, "message": "Word drawing needs visual extraction."})


def spreadsheet(path):
    formulas = load_workbook(path)
    try:
        cached = load_workbook(path, data_only=True)
        try:
            for sheet in formulas:
                yield from worksheet(sheet, cached[sheet.title])
        finally:
            cached.close()
    finally:
        formulas.close()


def worksheet(sheet, cached):
    end = sheet.calculate_dimension()
    regions = list(dict.fromkeys([*(t.ref for t in sheet.tables.values()), sheet.auto_filter.ref]))
    regions = [ref for ref in regions if ref]
    if not regions:
        # Study workbooks put their table headers below the title and control metadata.
        header = 3 if sheet["A2"].data_type == "s" and sheet["A2"].value.startswith("OPS-") else 1
        regions = [f"A{header}:{end.split(':')[-1]}"] if sheet.max_row >= header else []
    bounds = [range_boundaries(ref) for ref in regions]
    tables = []
    for left, top, right, bottom in bounds:
        groups = [r for r in sheet.merged_cells.ranges
                  if r.max_row == top - 1 and left <= r.min_col < r.max_col <= right
                  and r.max_col - r.min_col < right - left]
        tables.append((left, top - 1 if groups else top, right, bottom, 2 if groups else 1))
    elements = []
    for row in sheet.iter_rows():
        for cell in row:
            if cell.value is None or any(x <= cell.column <= xx and y <= cell.row <= yy for x, y, xx, yy, _ in tables):
                continue
            element = {"content_type": "title" if cell.coordinate == "A1" else "text", "section": sheet.title,
                       "source_location": {"sheet": sheet.title, "cell": cell.coordinate}, "text": str(cell.value)}
            elements.append((cell.row, cell.column, element))
    for ref, (left, top, right, bottom, header_rows) in zip(regions, tables):
        merges = {(r.min_row, r.min_col): r for r in sheet.merged_cells.ranges}
        cells = []
        for row in sheet.iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right):
            for cell in row:
                if cell.value is None and cell.comment is None:
                    continue
                merge = merges.get((cell.row, cell.column))
                item = {"row": cell.row - top + 1, "column": cell.column - left + 1,
                        "cell": cell.coordinate, "column_header": cell.row < top + header_rows,
                        "row_span": merge.max_row - merge.min_row + 1 if merge else 1,
                        "column_span": merge.max_col - merge.min_col + 1 if merge else 1,
                        "number_format": cell.number_format, "value": cell.value}
                if cell.data_type == "f":
                    item.update(formula=cell.value, value=cached[cell.coordinate].value)
                if cell.comment:
                    item["comment"] = cell.comment.text
                cells.append(item)
        location = {"sheet": sheet.title, "range": f"{get_column_letter(left)}{top}:{ref.split(':')[-1]}"}
        element = {"content_type": "table", "section": sheet.title, "source_location": location,
                   "table": {"rows": bottom-top+1, "columns": right-left+1, "cells": cells}}
        elements.append((top, left, element))
    yield from (element for _, _, element in sorted(elements, key=lambda item: item[:2]))
