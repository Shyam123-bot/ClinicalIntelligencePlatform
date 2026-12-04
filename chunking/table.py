"""Chunk a single extracted table at source row boundaries."""

from collections.abc import Iterator
from copy import deepcopy
from html import escape
import re

from ingestion.contracts import ChunkOccurrence

from .context import section_prefix
from .schema import DocumentMetadata, build_occurrence
from .tokenizer import ChunkTokenizer


class OversizedTableRow(ValueError):
    """A complete row and its applicable context exceed the token budget."""

    def __init__(self, element_order: int, row: int, count: int, maximum: int):
        self.element_order = element_order
        self.row = row
        self.token_count = count
        self.max_tokens = maximum
        super().__init__(f"Table element {element_order}, row {row}: {count} tokens with context, maximum {maximum}")


def _grid(table: dict) -> list[list[dict | None]]:
    rows, columns = table["rows"], table["columns"]
    if type(rows) is not int or type(columns) is not int or min(rows, columns) < 1:
        raise ValueError("Table dimensions must be positive integers")
    grid = [[None] * columns for _ in range(rows)]
    for cell in table["cells"]:
        row, col = cell["row"], cell["column"]
        height, width = cell["row_span"], cell["column_span"]
        if (any(type(value) is not int or value < 1 for value in (row, col, height, width))
                or row + height - 1 > rows or col + width - 1 > columns):
            raise ValueError(f"Cell at row {row}, column {col} exceeds the table grid")
        for y in range(row - 1, row + height - 1):
            for x in range(col - 1, col + width - 1):
                if grid[y][x] is not None:
                    raise ValueError(f"Overlapping extracted cells at row {y + 1}, column {x + 1}")
                grid[y][x] = cell
    return grid


def _escape_cell(value) -> str:
    text = re.sub(r"([\\|`*_\[\]])", r"\\\1", escape(str(value), quote=False))
    return re.sub(r"\r\n|\r|\n", "<br>", text)


def _cell_text(cell: dict) -> str:
    value = cell.get("value", cell.get("text"))
    parts = [_escape_cell(value)] if value is not None and value != "" else []
    for key, label in (("formula", "Formula"), ("number_format", "Format"), ("comment", "Note")):
        if (detail := cell.get(key)) and (key != "number_format" or detail != "General"):
            parts.append(f"{label}: {_escape_cell(detail)}")
    return "<br>".join(parts)


def _markdown_rows(grid: list[list[dict | None]]) -> list[str]:
    lines = []
    for row in grid:
        values = []
        for column, cell in enumerate(row, 1):
            # Horizontal body merges occupy one visual cell. Vertical labels carry into each covered row.
            text = _cell_text(cell) if cell and (cell["column"] == column or cell.get("column_header")) else ""
            values.append(f"**{text}**" if text and cell.get("column_header") else text)
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _markdown(lines: list[str], columns: int, has_header: bool) -> str:
    separator = "| " + " | ".join(["---"] * columns) + " |"
    if has_header:
        return "\n".join([lines[0], separator, *lines[1:]])
    # A blank Markdown header is display syntax for a headerless source.
    return "\n".join(["| " + " | ".join([""] * columns) + " |", separator, *lines])


def _row_groups(lines: list[str], headers: set[int], columns: int, prefix: str,
                tokenizer: ChunkTokenizer, order: int) -> Iterator[tuple[int, int, list[int], str]]:
    config = tokenizer.config
    whole = _markdown(lines, columns, 0 in headers)
    if tokenizer.count(prefix + whole, add_special_tokens=True) <= config.max_tokens:
        yield 0, len(lines), sorted(headers), whole
        return

    start = 0
    active_headers = []
    while start < len(lines):
        if start in headers:
            header_start = start
            while start in headers:
                start += 1
            active_headers = list(range(header_start, start))
            if start == len(lines):
                header_only = _markdown(lines[header_start:start], columns, True)
                count = tokenizer.count(prefix + header_only, add_special_tokens=True)
                if count > config.max_tokens:
                    raise OversizedTableRow(order, header_start + 1, count, config.max_tokens)
                yield header_start, start, active_headers, header_only
                return

        header_lines = [lines[row] for row in active_headers]
        stop = start + 1
        markdown = _markdown(header_lines + lines[start:stop], columns, bool(header_lines))
        count = tokenizer.count(prefix + markdown, add_special_tokens=True)
        if count > config.max_tokens:
            raise OversizedTableRow(order, start + 1, count, config.max_tokens)
        while stop < len(lines) and stop not in headers and count < config.target_tokens:
            candidate = _markdown(header_lines + lines[start:stop + 1], columns, bool(header_lines))
            next_count = tokenizer.count(prefix + candidate, add_special_tokens=True)
            if next_count > config.max_tokens or next_count - config.target_tokens > config.target_tokens - count:
                break
            stop, markdown, count = stop + 1, candidate, next_count
        yield start, stop, active_headers, markdown
        start = stop


def _sheet_range(location: dict, start: int, stop: int) -> str:
    match = re.fullmatch(r"([A-Z]+)([1-9]\d*)(?::([A-Z]+)[1-9]\d*)?", location["range"])
    if match is None:
        raise ValueError(f"Invalid worksheet range: {location['range']!r}")
    left, top, right = match.groups()
    return f"{left}{int(top) + start}:{right or left}{int(top) + stop - 1}"


def chunk_table(document: DocumentMetadata, tokenizer: ChunkTokenizer, element: dict, *,
                ordinal: int = 0) -> list[ChunkOccurrence]:
    """Return whole-row chunks, or report the first complete row that cannot fit."""
    if element["content_type"] != "table":
        raise ValueError("Expected a table element")
    table = element["table"]
    grid = _grid(table)
    headers = {cell["row"] - 1 for cell in table["cells"] if cell.get("column_header")}
    section = element.get("section")
    prefix = section_prefix(section, tokenizer)
    location = element["source_location"]
    chunks = []
    for start, stop, levels, markdown in _row_groups(
        _markdown_rows(grid), headers, table["columns"], prefix, tokenizer, element["order"]
    ):
        chunk = build_occurrence(document, tokenizer, markdown, elements=[element], ordinal=ordinal + len(chunks),
                                 content_type="table", section=section, prefix=prefix, table_rows=(start + 1, stop))
        chunk.provenance["table_header_rows"] = [row + 1 for row in levels]
        cells = {(cell["row"], cell["column"]): cell for row in sorted(set(range(start, stop)) | set(levels))
                 for cell in grid[row] if cell is not None}
        chunk.provenance["table_cells"] = deepcopy([cells[key] for key in sorted(cells)])
        if "sheet" in location and "range" in location:
            chunk.provenance["worksheet_ranges"] = {"rows": _sheet_range(location, start, stop),
                                                   "headers": [_sheet_range(location, row, row + 1) for row in levels]}
        if "continued_from" in table:
            chunk.provenance["table_continued_from"] = deepcopy(table["continued_from"])
        chunks.append(chunk)
    return chunks
