import json
import xml.etree.ElementTree as ET
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import ChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

from app.documents import load_document
from app.visual_understanding import extract_omml_formulas, restore_formula


def test_complex_formula_is_restored_to_latex_mathml_and_variables():
    formula = restore_formula("H(z) = (1 + z^-1) / (1 - 0.5z^-1)")

    assert formula["original"] == "H(z) = (1 + z^-1) / (1 - 0.5z^-1)"
    assert "\\frac" in formula["latex"]
    assert "<math" in formula["mathml"]
    assert "<mfrac>" in formula["mathml"]
    assert set(formula["variables"]) >= {"H", "z"}
    assert formula["confidence"] > 0


def test_office_math_fraction_and_superscript_are_restored():
    node = ET.fromstring(
        '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        '<m:f><m:num><m:r><m:t>a</m:t></m:r></m:num>'
        '<m:den><m:r><m:t>b</m:t></m:r></m:den></m:f>'
        '<m:sSup><m:e><m:r><m:t>x</m:t></m:r></m:e>'
        '<m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup>'
        '</m:oMath>'
    )

    formulas = extract_omml_formulas(node)

    assert formulas[0]["latex"] == r"\frac{a}{b}x^{2}"
    assert "<mfrac>" in formulas[0]["mathml"]


def test_ppt_chart_is_converted_to_searchable_semantics(tmp_path: Path):
    path = tmp_path / "trend.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "班级成绩趋势"
    chart_data = ChartData()
    chart_data.categories = ["第一次", "第二次", "第三次"]
    chart_data.add_series("平均分", (70, 78, 85))
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.LINE,
        Inches(1),
        Inches(2),
        Inches(7),
        Inches(4),
        chart_data,
    ).chart
    chart.has_title = True
    chart.chart_title.text_frame.text = "三次测验平均分"
    presentation.save(path)

    page = load_document(path)[0]
    semantics = json.loads(page.metadata["chart_semantics"])

    assert page.metadata["chart_count"] == "1"
    assert semantics[0]["title"] == "三次测验平均分"
    assert semantics[0]["categories"] == ["第一次", "第二次", "第三次"]
    assert semantics[0]["series"][0]["values"] == [70.0, 78.0, 85.0]
    assert semantics[0]["series"][0]["trend"] == "上升"
    assert "平均分" in semantics[0]["summary"]
    assert "上升" in page.text


def test_text_formula_metadata_contains_structured_payload(tmp_path: Path):
    path = tmp_path / "formula.md"
    path.write_text("传递函数：H(z) = Y(z) / X(z)", encoding="utf-8")

    page = load_document(path)[0]
    formulas = json.loads(page.metadata["formula_structures"])

    assert page.metadata["formula_count"] == "1"
    assert formulas[0]["latex"].startswith("H")
    assert "<math" in formulas[0]["mathml"]
