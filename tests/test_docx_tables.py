"""Exercise real DOCX extraction through the source graph's upload path."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from docx import Document
from docx.oxml import OxmlElement

from open_notebook.graphs import source


@pytest.mark.asyncio
async def test_docx_upload_preserves_tables_and_document_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = Document()
    document.add_paragraph("Introduction")
    table = document.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Requirement"
    table.rows[0].cells[1].text = "Owner"
    cell = table.rows[1].cells[0]
    cell.text = "Alpha"
    nested = cell.add_table(rows=1, cols=2)
    nested.rows[0].cells[0].text = "Nested item"
    nested.rows[0].cells[1].text = "Nested owner"
    table.rows[1].cells[1].text = "Team A"
    document.add_paragraph("After first table")
    second = document.add_table(rows=2, cols=2)
    second.cell(0, 0).merge(second.cell(0, 1)).text = "Merged heading"
    second.cell(1, 0).text = "Beta"
    second.cell(1, 1).text = "Team B"
    wrapper = OxmlElement("w:sdt")
    wrapper_content = OxmlElement("w:sdtContent")
    wrapper.append(wrapper_content)
    second._tbl.addprevious(wrapper)
    wrapper_content.append(second._tbl)
    path = tmp_path / "example.docx"
    document.save(str(path))

    monkeypatch.setattr(source, "UPLOADS_FOLDER", str(tmp_path))
    monkeypatch.setattr(
        source.ContentSettings,
        "get_instance",
        AsyncMock(
            return_value=SimpleNamespace(
                youtube_preferred_languages=None,
                default_content_processing_engine_url=None,
                default_content_processing_engine_doc="simple",
                docling_ocr=None,
                docling_formulas=None,
                docling_vision=None,
            )
        ),
    )
    monkeypatch.setattr(
        source.ModelManager,
        "get_defaults",
        AsyncMock(return_value=SimpleNamespace(default_speech_to_text_model=None)),
    )

    result = await source.content_process(
        {"content_state": {"file_path": str(path)}}  # type: ignore[typeddict-item]
    )

    text = result["extraction"].content
    assert text == (
        "Introduction\n\n- Requirement | Owner\n"
        "- Alpha / [Nested item | Nested owner] | Team A\n\n"
        "After first table\n\n- Merged heading\n- Beta | Team B"
    )
    assert path.is_file()
