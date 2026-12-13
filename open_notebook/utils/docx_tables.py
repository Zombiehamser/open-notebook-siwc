"""Extract body text and table rows from uploads using the installed DOCX reader."""

from collections.abc import Iterator

from docx import Document
from docx.oxml.ns import qn
from docx.oxml.xmlchemy import BaseOxmlElement

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PARAGRAPH = qn("w:p")
_TABLE = qn("w:tbl")
_ROW = qn("w:tr")
_CELL = qn("w:tc")
_TEXT = qn("w:t")
_BREAKS = {qn("w:tab"), qn("w:br"), qn("w:cr")}
_WRAPPERS = {
    qn("w:sdt"),
    qn("w:sdtContent"),
    qn("w:customXml"),
    qn("w:ins"),
    qn("w:moveTo"),
}
_HIDDEN = {qn("w:del"), qn("w:moveFrom")}


def _children(element: BaseOxmlElement, *tags: str) -> Iterator[BaseOxmlElement]:
    for child in element:
        if child.tag in tags:
            yield child
        elif child.tag in _WRAPPERS:
            yield from _children(child, *tags)


def _text(element: BaseOxmlElement) -> Iterator[str]:
    if element.tag in _HIDDEN:
        return
    if element.tag == _TEXT:
        yield element.text or ""
    elif element.tag in _BREAKS:
        yield " "
    else:
        for child in element:
            yield from _text(child)


def _rows(table: BaseOxmlElement) -> Iterator[str]:
    for row in _children(table, _ROW):
        # Walk physical cells so merged values appear once, in document order.
        cells = []
        for cell in _children(row, _CELL):
            parts: list[str] = []
            for block in _children(cell, _PARAGRAPH, _TABLE):
                if block.tag == _TABLE:
                    parts.extend(f"[{nested}]" for nested in _rows(block))
                else:
                    parts.append("".join(_text(block)).strip())
            cells.append(" / ".join(part for part in parts if part))
        if cells:
            yield " | ".join(cells)


def extract_docx_with_tables(file_path: str) -> str | None:
    """Keep all body tables in order. Use the normal extractor for prose-only files."""
    body = Document(file_path).element.body
    blocks = list(_children(body, _PARAGRAPH, _TABLE))
    if not any(block.tag == _TABLE for block in blocks):
        return None

    content = []
    for block in blocks:
        if block.tag == _TABLE:
            content.append("\n".join(f"- {row}" for row in _rows(block)))
        else:
            content.append("".join(_text(block)).strip())
    return "\n\n".join(block for block in content if block)
