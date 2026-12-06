"""Resolve printed line-end hyphens, then verify the whole passage with the course PDF locator."""
from __future__ import annotations

import re

import pdfplumber
from kdb_tools.agent import Chunk, Quote, evidence
from kdb_tools.locate import find_quote, norm
from pdfplumber.utils import extract_words
from pydantic_ai.capabilities import AbstractCapability

# A marker only used in the search index. The evidence always retains the PDF's actual glyph.
WRAP = "\uffff"
HYPHENS = {"-", "\u00ad", "\u2010"}


def character_orders(page):
    yield page.chars  # Many two-column PDFs draw one complete column at a time.
    midpoint = page.bbox[0] + page.width / 2
    for chars in (page.chars,
                  [c for c in page.chars if (c["x0"] + c["x1"]) / 2 < midpoint],
                  [c for c in page.chars if (c["x0"] + c["x1"]) / 2 >= midpoint]):
        words = extract_words(chars, return_chars=True, x_tolerance=1)
        yield [char for word in words for char in word["chars"]]


def wrap_index(chars):
    glyphs = [(ch, norm(ch["text"])) for ch in chars if ch["text"].strip()]
    text, wraps, offset = [], {}, 0
    for i, (ch, value) in enumerate(glyphs):
        if ch["text"] in HYPHENS and 0 < i < len(glyphs) - 1:
            prev, left = glyphs[i - 1]
            nxt, right = glyphs[i + 1]
            size = max(ch["size"], 1)
            # A word runs to a hyphen and resumes on the next line to its left.
            if (left[-1:].isalpha() and right[:1].isalpha()
                    and abs(prev["bottom"] - ch["bottom"]) <= size * 0.3
                    and -size * 0.3 <= ch["x0"] - prev["x1"] <= size * 0.5
                    and size * 0.45 <= nxt["bottom"] - ch["bottom"] <= size * 2
                    and nxt["x0"] < ch["x0"]):
                wraps[offset] = ch["text"]
                value = WRAP
        if offset not in wraps and WRAP in value:
            value = value.replace(WRAP, "\ufffd")
        text.append(value)
        offset += len(value)
    return "".join(text), wraps


def source_spelling(page, quote):
    """Return the original quote or its uniquely located PDF spelling. Never shorten an excerpt."""
    if find_quote(page, quote):
        return quote
    letters = [(c, i) for i, raw in enumerate(quote) for c in norm(raw)]
    if not letters or WRAP in quote:
        return None

    # A missing printed hyphen is possible only *within* a word. Spaces in the
    # candidate cannot turn two words into one at a hyphen. Inline PDF hyphens stay literal.
    pattern = []
    for i, (char, owner) in enumerate(letters):
        if i and char.isalpha() and letters[i - 1][0].isalpha() and owner == letters[i - 1][1] + 1:
            pattern.append(WRAP + "?")
        pattern.append(f"[-\u00ad{WRAP}]" if char in {"-", "\u00ad"} else re.escape(char))
    match_quote = re.compile("".join(pattern))

    spellings = set()
    for order in character_orders(page):
        stream, wraps = wrap_index(order)
        if not wraps:
            continue
        for match in match_quote.finditer(stream):
            pos, edits = 0, []
            for offset in range(match.start(), match.end()):
                char, owner = letters[pos]
                if offset in wraps:
                    present = char in {"-", "\u00ad"}
                    edits.append((owner, owner + int(present), wraps[offset]))
                    pos += int(present)
                else:
                    pos += 1
            candidate = quote
            for start, end, glyph in reversed(edits):
                candidate = candidate[:start] + glyph + candidate[end:]
            if candidate != quote:
                spellings.add(candidate)

    # The downstream writer, annotator and grader must all recognize the same evidence.
    verified = [s for s in spellings if len(find_quote(page, s)) == 1]
    return verified[0] if len(verified) == 1 else None


class PDFQuoteSpelling(AbstractCapability[Chunk]):
    """Use the page spelling before the course agent validates the typed evidence."""

    async def after_output_validate(self, ctx, *, output_context, output):
        quotes = [q for q in evidence(output) if isinstance(q, Quote) and q.page in ctx.deps.pages]
        if quotes:
            with pdfplumber.open(ctx.deps.document) as doc:
                memo = {}
                for q in quotes:
                    key = (q.page, q.quote)
                    if key not in memo:
                        memo[key] = source_spelling(doc.pages[q.page - 1], q.quote)
                    spelling = memo[key]
                    if spelling is not None and spelling != q.quote:
                        # Preserve each quote subtype's own constraints, including maximum length.
                        q.quote = type(q).model_validate({**q.model_dump(), "quote": spelling}).quote
        return output
