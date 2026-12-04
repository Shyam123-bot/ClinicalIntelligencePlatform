"""Pack consecutive narrative elements with section context and source-span overlap."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
import re

from ingestion.contracts import ChunkOccurrence

from .context import section_prefix
from .schema import DocumentMetadata, build_occurrence
from .tokenizer import ChunkTokenizer


TEXT_TYPES = {"text", "list_item"}
SEPARATOR = "\n\n"
SENTENCE_END = re.compile(r"""[.!?]+["')\]\u2019\u201d]*(?:\s+|$)""")
ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|vs|fig|no|dr|mr|ms|mrs|prof|approx)\.$", re.IGNORECASE)


def _text_runs(elements: Iterable[dict]) -> Iterator[tuple[str | None, list[dict]]]:
    section, run = None, []
    for element in elements:
        next_section = element.get("section")
        is_text = element["content_type"] in TEXT_TYPES
        if run and (not is_text or next_section != section):
            yield section, run
            run = []
        if is_text:
            if not element["text"].strip():
                raise ValueError(f"Text element {element['order']} is blank")
            section = next_section
            run.append(element)
    if run:
        yield section, run


def paragraph_parts(paragraph: str, tokenizer: ChunkTokenizer, prefix: str) -> Iterator[str]:
    config = tokenizer.config
    if tokenizer.count(prefix + paragraph, add_special_tokens=True) <= config.max_tokens:
        yield paragraph
        return

    # Sentence matches consume trailing whitespace so the parts rejoin exactly.
    boundaries = [match.end() for match in SENTENCE_END.finditer(paragraph)
                  if not ABBREVIATION.search(paragraph[max(0, match.start() - 8):match.end()].rstrip())]
    if not boundaries or boundaries[-1] != len(paragraph):
        boundaries.append(len(paragraph))
    start = 0
    for end in boundaries:
        sentence = paragraph[start:end]
        start = end
        if tokenizer.count(prefix + sentence, add_special_tokens=True) <= config.max_tokens:
            yield sentence
            continue
        budget = config.target_tokens - config.overlap_tokens
        try:
            parts = tokenizer.split(sentence, prefix=prefix, budget=budget)
        except ValueError:
            # A long section heading or multi-token character can exhaust the target budget.
            parts = tokenizer.split(sentence, prefix=prefix, budget=config.max_tokens)
        yield from parts


def _overlap_start(text: str, previous_start: int, cursor: int, first_end: int,
                   tokenizer: ChunkTokenizer, prefix: str) -> int:
    size = tokenizer.config.overlap_tokens
    if not size or cursor == 0:
        return cursor
    offsets = tokenizer.token_offsets(text[previous_start:cursor])
    candidates = sorted({previous_start + left for left, right in offsets[-size:] if left < right})
    for start in candidates:
        if tokenizer.count(prefix + text[start:first_end], add_special_tokens=True) <= tokenizer.config.max_tokens:
            return start
    return cursor


def _pack_end(text: str, starts_at: int, ends: list[int], first: int,
              tokenizer: ChunkTokenizer, prefix: str) -> int:
    config = tokenizer.config
    chosen = first
    count = tokenizer.count(prefix + text[starts_at:ends[first]], add_special_tokens=True)
    for index in range(first + 1, len(ends)):
        if count >= config.target_tokens:
            break
        next_count = tokenizer.count(prefix + text[starts_at:ends[index]], add_special_tokens=True)
        if next_count > config.max_tokens or next_count - config.target_tokens > config.target_tokens - count:
            break
        chosen, count = index, next_count
    return chosen


def _chunk_run(document: DocumentMetadata, tokenizer: ChunkTokenizer, section: str | None,
               run: list[dict], ordinal: int) -> Iterator[ChunkOccurrence]:
    prefix = section_prefix(section, tokenizer)
    text = SEPARATOR.join(element["text"] for element in run)
    starts, stops, ends = [], [], []
    offset = 0
    for index, element in enumerate(run):
        paragraph = element["text"]
        starts.append(offset)
        stops.append(offset + len(paragraph))
        if index < len(run) - 1:
            paragraph += SEPARATOR
        for part in paragraph_parts(paragraph, tokenizer, prefix):
            offset += len(part)
            ends.append(offset)

    cursor, previous_start, first = 0, 0, 0
    while first < len(ends):
        start = _overlap_start(text, previous_start, cursor, ends[first], tokenizer, prefix)
        chosen = _pack_end(text, start, ends, first, tokenizer, prefix)
        end = ends[chosen]
        left, right = bisect_right(stops, start), bisect_left(starts, end)
        chunk = build_occurrence(document, tokenizer, text[start:end], elements=run[left:right],
                                 ordinal=ordinal, content_type="text", section=section, prefix=prefix)
        chunk.provenance["overlap_chars"] = cursor - start
        chunk.provenance["source_text_spans"] = [
            {"element_order": run[index]["order"], "start": max(start, starts[index]) - starts[index],
             "end": min(end, stops[index]) - starts[index]}
            for index in range(left, right)
        ]
        yield chunk
        ordinal += 1
        cursor, previous_start, first = end, start, chosen + 1


def chunk_text(document: DocumentMetadata, tokenizer: ChunkTokenizer,
               elements: Iterable[dict]) -> list[ChunkOccurrence]:
    """Chunk unified extraction elements in their existing source order."""
    chunks = []
    for section, run in _text_runs(elements):
        chunks.extend(_chunk_run(document, tokenizer, section, run, len(chunks)))
    return chunks
