"""Structured understanding for equations and chart data.

The parser deliberately keeps the source expression alongside derived forms.  A
vision model can later replace or enrich the derived fields without breaking
citations or the existing text-only index.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any, Iterable


_UNICODE_LATEX = str.maketrans(
    {
        "−": "-",
        "×": r"\times ",
        "·": r"\cdot ",
        "÷": r"\div ",
        "≤": r"\leq ",
        "≥": r"\geq ",
        "≈": r"\approx ",
        "∞": r"\infty ",
        "π": r"\pi ",
        "α": r"\alpha ",
        "β": r"\beta ",
        "γ": r"\gamma ",
        "Δ": r"\Delta ",
        "δ": r"\delta ",
        "λ": r"\lambda ",
        "μ": r"\mu ",
        "σ": r"\sigma ",
        "Σ": r"\sum ",
        "∑": r"\sum ",
        "∏": r"\prod ",
        "∫": r"\int ",
        "√": r"\sqrt ",
    }
)
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_FORMULA_LINE = re.compile(
    r"(?P<formula>[A-Za-z][A-Za-z0-9_]*(?:\([^\n]{0,40}\))?\s*[=≈≤≥<>]\s*[^\n]{1,180}|"
    r"(?:[∑∏∫√]|\\(?:sum|prod|int|sqrt)\b)[^\n]{1,180})",
    re.IGNORECASE,
)


def restore_formula(expression: str, *, source: str = "text", confidence: float = 0.78) -> dict[str, Any]:
    """Return a stable structured representation of a formula-like expression."""

    original = " ".join(str(expression).strip().split())
    latex = _to_latex(original)
    return {
        "original": original,
        "latex": latex,
        "mathml": _latex_to_mathml(latex),
        "variables": _variables(original),
        "source": source,
        "confidence": round(max(0.0, min(float(confidence), 1.0)), 3),
    }


def extract_formula_structures(text: str, *, source: str = "text") -> list[dict[str, Any]]:
    formulas: list[dict[str, Any]] = []
    seen: set[str] = set()
    for match in _FORMULA_LINE.finditer(text or ""):
        expression = " ".join(match.group("formula").strip().split())
        if expression and expression not in seen:
            formulas.append(restore_formula(expression, source=source))
            seen.add(expression)
    return formulas


def extract_omml_formulas(element: Any) -> list[dict[str, Any]]:
    """Extract Office MathML (OMML) equations embedded in a PPTX XML tree."""

    formulas: list[dict[str, Any]] = []
    for node in element.iter():
        if _local_name(getattr(node, "tag", "")) not in {"oMath", "oMathPara"}:
            continue
        if _local_name(getattr(node, "tag", "")) == "oMathPara":
            nodes = [child for child in node if _local_name(getattr(child, "tag", "")) == "oMath"]
        else:
            nodes = [node]
        for formula_node in nodes:
            latex = _omml_to_latex(formula_node).strip()
            if latex:
                formulas.append(
                    restore_formula(latex, source="pptx-omml", confidence=0.98)
                )
    return _dedupe_formulas(formulas)


def chart_semantics(shape: Any) -> dict[str, Any]:
    """Extract chart data and a compact natural-language interpretation."""

    chart = shape.chart
    chart_type = _chart_type(chart)
    title = ""
    try:
        if chart.has_title:
            title = " ".join(chart.chart_title.text_frame.text.split())
    except (AttributeError, ValueError):
        title = ""

    categories: list[str] = []
    try:
        category_source = chart.plots[0].categories
        for item in category_source:
            label = getattr(item, "label", item)
            categories.append(str(label))
    except (AttributeError, IndexError, TypeError):
        categories = []

    series: list[dict[str, Any]] = []
    for item in chart.series:
        name = str(getattr(item, "name", "系列")).strip() or "系列"
        try:
            values = [float(value) for value in item.values]
        except (AttributeError, TypeError, ValueError):
            values = []
        series.append(
            {
                "name": name,
                "values": values,
                "trend": _trend(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )

    return {
        "type": chart_type,
        "title": title,
        "categories": categories,
        "series": series,
        "summary": _chart_summary(title, chart_type, series),
    }


def _to_latex(expression: str) -> str:
    latex = expression.translate(_UNICODE_LATEX).replace("\u00a0", " ")
    latex = re.sub(r"\s+", " ", latex).strip()
    latex = re.sub(
        r"\(([^()]{1,120})\)\s*/\s*\(([^()]{1,120})\)",
        lambda match: rf"\frac{{{match.group(1).strip()}}}{{{match.group(2).strip()}}}",
        latex,
    )
    latex = re.sub(
        r"(?<![A-Za-z0-9])([A-Za-z0-9()]+)\s*/\s*([A-Za-z0-9()]+)",
        lambda match: rf"\frac{{{match.group(1)}}}{{{match.group(2)}}}",
        latex,
    )
    latex = re.sub(r"([A-Za-z0-9)]+)\^([+-]?[A-Za-z0-9]+)", r"\1^{\2}", latex)
    latex = re.sub(r"([A-Za-z0-9)])([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: f"{m.group(1)}^{{{m.group(2).translate(_SUPERSCRIPTS)}}}", latex)
    latex = re.sub(
        r"\\sqrt\s+([A-Za-z0-9()]+)",
        lambda match: rf"\sqrt{{{match.group(1)}}}",
        latex,
    )
    latex = re.sub(r"\s+", " ", latex).strip()
    return latex


def _variables(expression: str) -> list[str]:
    ignored = {"sin", "cos", "tan", "log", "exp", "max", "min"}
    values = []
    for token in re.findall(r"[A-Za-z](?:[A-Za-z0-9_]*)?", expression):
        if token.lower() not in ignored and token not in values:
            values.append(token)
    return values


def _latex_to_mathml(latex: str) -> str:
    value = latex.strip()
    fraction_start = value.find(r"\frac")
    fraction = _read_fraction(value, fraction_start) if fraction_start >= 0 else None
    if fraction:
        start, end, numerator, denominator = fraction
        before = _mathml_tokens(value[:start])
        fraction_markup = f"<mfrac><mrow>{_mathml_tokens(numerator)}</mrow><mrow>{_mathml_tokens(denominator)}</mrow></mfrac>"
        after = _mathml_tokens(value[end:])
        return f'<math xmlns="http://www.w3.org/1998/Math/MathML"><mrow>{before}{fraction_markup}{after}</mrow></math>'
    return f'<math xmlns="http://www.w3.org/1998/Math/MathML"><mrow>{_mathml_tokens(value)}</mrow></math>'


def _read_fraction(value: str, start: int):
    cursor = start + len(r"\frac")
    groups = []
    for _ in range(2):
        while cursor < len(value) and value[cursor].isspace():
            cursor += 1
        if cursor >= len(value) or value[cursor] != "{":
            return None
        depth = 0
        group_start = cursor + 1
        cursor_end = group_start
        while cursor_end < len(value):
            if value[cursor_end] == "{":
                depth += 1
            elif value[cursor_end] == "}":
                if depth == 0:
                    groups.append(value[group_start:cursor_end])
                    cursor = cursor_end + 1
                    break
                depth -= 1
            cursor_end += 1
        else:
            return None
    return start, cursor, groups[0], groups[1]


def _mathml_tokens(value: str) -> str:
    escaped = html.escape(value, quote=False)
    escaped = re.sub(r"\\([A-Za-z]+)", lambda match: f"<mi>{match.group(1)}</mi>", escaped)
    escaped = re.sub(r"([A-Za-z])\^\{([^{}]+)\}", r"<msup><mi>\1</mi><mi>\2</mi></msup>", escaped)
    escaped = re.sub(r"([A-Za-z])\^([A-Za-z0-9+-]+)", r"<msup><mi>\1</mi><mi>\2</mi></msup>", escaped)
    escaped = re.sub(r"(?<![>])\b(\d+(?:\.\d+)?)\b", r"<mn>\1</mn>", escaped)
    escaped = re.sub(r"(?<![>])\b([A-Za-z])\b", r"<mi>\1</mi>", escaped)
    return escaped


def _omml_to_latex(node: Any) -> str:
    name = _local_name(getattr(node, "tag", ""))
    if name == "t":
        return str(node.text or "")
    if name in {"oMath", "oMathPara", "e", "num", "den", "sub", "sup"}:
        return "".join(_omml_to_latex(child) for child in node)
    if name == "f":
        parts = {_local_name(getattr(child, "tag", "")): child for child in node}
        return rf"\frac{{{_omml_to_latex(parts['num'])}}}{{{_omml_to_latex(parts['den'])}}}" if "num" in parts and "den" in parts else ""
    if name in {"sSup", "sSub", "sSubSup"}:
        parts = {_local_name(getattr(child, "tag", "")): child for child in node}
        base = _omml_to_latex(parts.get("e")) if parts.get("e") is not None else ""
        if "sub" in parts:
            base += rf"_{{{_omml_to_latex(parts['sub'])}}}"
        if "sup" in parts:
            base += rf"^{{{_omml_to_latex(parts['sup'])}}}"
        return base
    if name == "rad":
        return rf"\sqrt{{{_omml_to_latex(next(iter(node), None))}}}"
    if name == "nary":
        parts = {_local_name(getattr(child, "tag", "")): child for child in node}
        symbol = r"\sum" if "sum" in str(node.attrib).lower() else r"\int"
        return symbol + _omml_to_latex(parts.get("sub")) + _omml_to_latex(parts.get("sup")) + _omml_to_latex(parts.get("e"))
    return "".join(_omml_to_latex(child) for child in node) if node is not None else ""


def _local_name(tag: str) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _dedupe_formulas(formulas: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    seen = set()
    for formula in formulas:
        key = formula["latex"]
        if key not in seen:
            output.append(formula)
            seen.add(key)
    return output


def _chart_type(chart: Any) -> str:
    raw = getattr(chart, "chart_type", "unknown")
    name = getattr(raw, "name", str(raw)).lower().replace("xl_chart_type.", "")
    aliases = {"4": "line", "51": "bar", "column_clustered": "column", "line_markers": "line"}
    return aliases.get(name, name.replace("_", " "))


def _trend(values: list[float]) -> str:
    if len(values) < 2:
        return "稳定"
    deltas = [b - a for a, b in zip(values, values[1:])]
    if all(delta >= 0 for delta in deltas) and any(delta > 0 for delta in deltas):
        return "上升"
    if all(delta <= 0 for delta in deltas) and any(delta < 0 for delta in deltas):
        return "下降"
    if max(values) - min(values) <= max(1.0, abs(sum(values) / len(values)) * 0.02):
        return "稳定"
    return "波动"


def _chart_summary(title: str, chart_type: str, series: list[dict[str, Any]]) -> str:
    parts = [title or "未命名图表", f"类型为{chart_type}"]
    for item in series:
        if item["values"]:
            parts.append(
                f"{item['name']}共{len(item['values'])}个点，趋势{item['trend']}，"
                f"范围{item['min']:g}–{item['max']:g}"
            )
    return "；".join(parts)
