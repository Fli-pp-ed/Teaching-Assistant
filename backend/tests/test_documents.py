import base64
from pathlib import Path

import pytest
from pptx import Presentation
from pptx.util import Inches

from app.documents import LegacyPowerPointError, load_document


ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "/x8AAusB9Y9Z4x8AAAAASUVORK5CYII="
)


def build_presentation(path: Path) -> None:
    presentation = Presentation()

    overview = presentation.slides.add_slide(presentation.slide_layouts[1])
    overview.shapes.title.text = "离散时间信号"
    overview.placeholders[1].text = "单位脉冲序列是数字信号处理中的基本序列。"
    overview.notes_slide.notes_text_frame.text = "课堂重点：掌握单位脉冲序列的定义。"

    comparison = presentation.slides.add_slide(presentation.slide_layouts[5])
    comparison.shapes.title.text = "系统性质对比"
    table = comparison.shapes.add_table(
        2, 2, Inches(1), Inches(2), Inches(6), Inches(1.5)
    ).table
    table.cell(0, 0).text = "性质"
    table.cell(0, 1).text = "判定条件"
    table.cell(1, 0).text = "稳定性"
    table.cell(1, 1).text = "冲激响应绝对可和"

    image_path = path.with_suffix(".png")
    image_path.write_bytes(ONE_PIXEL_PNG)
    image_slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    image_slide.shapes.add_picture(str(image_path), Inches(1), Inches(1))

    presentation.slides.add_slide(presentation.slide_layouts[6])
    presentation.save(path)


def test_pptx_extracts_slide_text_tables_notes_and_flags_image_only(tmp_path: Path):
    presentation_path = tmp_path / "signal_processing.pptx"
    build_presentation(presentation_path)

    pages = load_document(presentation_path)

    assert [page.page for page in pages] == [1, 2, 3]
    assert "离散时间信号" in pages[0].text
    assert "单位脉冲序列" in pages[0].text
    assert "课堂重点" in pages[0].text
    assert pages[0].metadata["content_type"] == "presentation"
    assert pages[0].metadata["slide_title"] == "离散时间信号"
    assert "性质 | 判定条件" in pages[1].text
    assert "稳定性 | 冲激响应绝对可和" in pages[1].text
    assert pages[2].metadata["needs_ocr"] == "true"
    assert "需要 OCR" in pages[2].text


def test_legacy_ppt_has_an_actionable_conversion_message(tmp_path: Path):
    legacy_path = tmp_path / "old_slides.ppt"
    legacy_path.write_bytes(b"legacy presentation")

    with pytest.raises(LegacyPowerPointError, match="另存为 .pptx"):
        load_document(legacy_path)
