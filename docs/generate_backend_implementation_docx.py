"""Generate the Chinese RCWA-C++ backend implementation Word document.

Run from the repository root:
    python docs/generate_backend_implementation_docx.py
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "RCWA_CPP_Backend_Implementation_and_Validation_CN.docx"

LIGHT_GRAY = "F2F2F2"
TEXT = RGBColor(31, 31, 31)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=100, bottom=90, end=100) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cant_split_table_row(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "1")
    tr_pr.append(cant_split)


def set_repeat_heading(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    keep_next = OxmlElement("w:keepNext")
    keep_next.set(qn("w:val"), "1")
    p_pr.append(keep_next)


def set_run_font(run, east_asia="SimSun", latin="Times New Roman", size=None, bold=None, color=None) -> None:
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_field(paragraph, instruction: str, placeholder: str = "") -> None:
    run = paragraph.add_run()
    set_run_font(run, east_asia="SimSun", latin="Times New Roman", size=8)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)

    # Springer Nature initial submissions are commonly reviewed as a
    # single-column manuscript with continuous line numbering.
    sect_pr = section._sectPr
    line_numbers = OxmlElement("w:lnNumType")
    line_numbers.set(qn("w:countBy"), "5")
    line_numbers.set(qn("w:restart"), "continuous")
    sect_pr.append(line_numbers)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10)
    normal.font.color.rgb = TEXT
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    heading_sizes = {1: 12, 2: 11, 3: 10}
    for level, size in heading_sizes.items():
        style = styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(10 if level == 1 else 7)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.keep_with_next = True

    title = styles["Title"]
    title.font.name = "Times New Roman"
    title._element.rPr.rFonts.set(qn("w:eastAsia"), "SimHei")
    title.font.size = Pt(16)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = styles["Subtitle"]
    subtitle.font.name = "Times New Roman"
    subtitle._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    subtitle.font.size = Pt(11)
    subtitle.font.italic = False
    subtitle.font.color.rgb = RGBColor(0, 0, 0)
    subtitle.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    caption = styles["Caption"]
    caption.font.name = "Times New Roman"
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    caption.font.size = Pt(9)
    caption.font.bold = False
    caption.font.italic = False
    caption.font.color.rgb = RGBColor(0, 0, 0)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(4)

    if "Code Block" not in styles:
        style = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
        style.font.name = "Consolas"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
        style.font.size = Pt(8.5)
        style.paragraph_format.left_indent = Cm(0.5)
        style.paragraph_format.right_indent = Cm(0.3)
        style.paragraph_format.space_before = Pt(3)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.line_spacing = 1.0

    header = section.header
    p = header.paragraphs[0]
    p.text = "RCWA-C++ backend: formulation, implementation and validation"
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in p.runs:
        set_run_font(run, size=8, color=RGBColor(90, 90, 90))

    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Page ")
    set_run_font(r, size=8, color=RGBColor(100, 100, 100))
    add_field(p, "PAGE", "1")
    r = p.add_run(" of ")
    set_run_font(r, size=8, color=RGBColor(100, 100, 100))
    add_field(p, "NUMPAGES", "1")


def add_title_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    r = p.add_run("面向各向异性与非互易周期结构的 RCWA-C++ 后端：\n理论公式、软件实现、数值验证与性能优化")
    set_run_font(r, east_asia="SimHei", latin="Times New Roman", size=16, bold=True, color=RGBColor(0, 0, 0))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    r = p.add_run("An RCWA-C++ Backend for Anisotropic and Nonreciprocal Periodic Structures: Formulation, Implementation, Numerical Validation, and Performance Optimization")
    set_run_font(r, east_asia="SimSun", latin="Times New Roman", size=13, bold=True, color=RGBColor(0, 0, 0))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("RCWA-C++ Project Team")
    set_run_font(r, size=11, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("RCWA-C++ numerical electromagnetics project, China")
    set_run_font(r, size=9.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Corresponding author: to be supplied before submission")
    set_run_font(r, size=9, color=RGBColor(80, 80, 80))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run("Article type: Original Research | Manuscript version: 3.0 | 16 July 2026")
    set_run_font(r, size=8.5, color=RGBColor(90, 90, 90))


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    set_repeat_heading(p)


def add_body(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        set_run_font(r, bold=True)
        r = p.add_run(text[len(bold_prefix):])
        set_run_font(r)
    else:
        r = p.add_run(text)
        set_run_font(r)


def add_bullets(doc: Document, items: list[str], level: int = 0) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        set_run_font(r)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        set_run_font(r)


def add_equation(doc: Document, formula: str, number: int | None = None) -> None:
    table = doc.add_table(rows=1, cols=2)
    set_cant_split_table_row(table.rows[0])
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(14.3)
    table.columns[1].width = Cm(1.4)
    left, right = table.rows[0].cells
    left.width = Cm(14.3)
    right.width = Cm(1.4)
    set_cell_margins(left, top=70, bottom=70)
    set_cell_margins(right, top=70, bottom=70)
    p = left.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(formula)
    set_run_font(r, east_asia="Cambria Math", latin="Cambria Math", size=10.5)
    p = right.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if number is not None:
        r = p.add_run(f"({number})")
        set_run_font(r, latin="Cambria Math", size=9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_code(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Code Block")
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), LIGHT_GRAY)
    p_pr.append(shd)
    r = p.add_run(text.rstrip())
    set_run_font(r, east_asia="SimSun", latin="Courier New", size=8.3)


def add_note(doc: Document, title: str, text: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F2F2F2")
    set_cell_margins(cell, top=100, bottom=100, start=140, end=140)
    p = cell.paragraphs[0]
    r = p.add_run(f"{title}：")
    set_run_font(r, bold=True, color=RGBColor(0, 0, 0))
    r = p.add_run(text)
    set_run_font(r)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_caption(doc: Document, label: str, text: str) -> None:
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{label} ")
    set_run_font(r, size=9, bold=True)
    r = p.add_run(text)
    set_run_font(r, size=9)


def add_centered_figure(doc: Document, image: BytesIO, width: Cm) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(image, width=width)


def add_table(doc: Document,
              headers: list[str],
              rows: list[list[str]],
              widths: list[float] | None = None,
              caption: str | None = None) -> None:
    if caption:
        add_caption(doc, "Table", caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    header = table.rows[0]
    set_repeat_table_header(header)
    set_cant_split_table_row(header)
    for i, text in enumerate(headers):
        header.cells[i].text = text
        set_cell_shading(header.cells[i], "D9D9D9")
        if widths:
            header.cells[i].width = Cm(widths[i])
        for p in header.cells[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                set_run_font(r, size=8.5, bold=True, color=RGBColor(0, 0, 0))
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        set_cant_split_table_row(table.rows[-1])
        for i, value in enumerate(values):
            cells[i].text = str(value)
            if widths:
                cells[i].width = Cm(widths[i])
            if row_index % 2:
                set_cell_shading(cells[i], "F8FBFD")
            set_cell_margins(cells[i], top=60, bottom=60, start=80, end=80)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    set_run_font(r, size=8.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def architecture_figure() -> BytesIO:
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.1, edgecolor="#202020", facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color="#404040"))

    box(0.2, 2.0, 1.5, 1.0, "Input\nmaterial/geometry", "#F2F2F2")
    box(2.1, 2.0, 1.6, 1.0, "StackBuilder\nbasis and cache", "#E7E6E6")
    box(4.2, 3.25, 2.0, 1.0, "Uniform layer\n4×4 Berreman TMM", "#F2F2F2")
    box(4.2, 0.75, 2.0, 1.0, "Patterned layer\nFourier/Li RCWA", "#D9D9D9")
    box(6.8, 2.0, 1.6, 1.0, "LayerModes\nW, γ, X", "#E7E6E6")
    box(8.9, 2.0, 1.5, 1.0, "Interface and\nS-matrix cascade", "#D9D9D9")
    box(10.75, 2.0, 1.0, 1.0, "R/T\nfield/thermal", "#F2F2F2")
    arrow(1.7, 2.5, 2.1, 2.5)
    arrow(3.7, 2.5, 4.2, 3.75)
    arrow(3.7, 2.5, 4.2, 1.25)
    arrow(6.2, 3.75, 6.8, 2.65)
    arrow(6.2, 1.25, 6.8, 2.35)
    arrow(8.4, 2.5, 8.9, 2.5)
    arrow(10.4, 2.5, 10.75, 2.5)
    ax.text(9.65, 1.35, "Redheffer star product\nstable cascade", ha="center", fontsize=8.5, color="#404040")
    fig.tight_layout()
    out = BytesIO()
    fig.savefig(out, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out.seek(0)
    return out


def performance_figure() -> BytesIO:
    labels = ["Before\nrefactoring", "After\nrefactoring"]
    times = [20.093251, 13.098160]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=300)
    bars = ax.bar(labels, times, width=0.58, color=["#A6A6A6", "#404040"], edgecolor="black")
    ax.set_ylabel("Backend wall time (s)")
    ax.set_ylim(0, 23)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    ax.set_title("Huang 2026 spectrum benchmark (1201 wavelengths, 20 workers)")
    for bar, value in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.45, f"{value:.2f} s", ha="center", fontsize=9)
    ax.text(0.5, 0.82, "34.8% reduction", transform=ax.transAxes, ha="center", fontsize=10)
    fig.tight_layout()
    out = BytesIO()
    fig.savefig(out, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    out.seek(0)
    return out


def add_abstract_block(doc: Document, heading: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(heading)
    set_run_font(r, east_asia="SimHei", size=10, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.right_indent = Cm(0.5)
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run(text)
    set_run_font(r, size=9.5)


def add_keywords(doc: Document, label: str, keywords: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.right_indent = Cm(0.5)
    r = p.add_run(f"{label}: ")
    set_run_font(r, size=9.5, bold=True)
    r = p.add_run(keywords)
    set_run_font(r, size=9.5)


def add_reference(doc: Document, number: int, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.75)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"[{number}] {text}")
    set_run_font(r, size=9)


def add_complete_physics_derivation(doc: Document, start_equation: int = 19) -> int:
    """Add the complete code-traced physical derivation and return the last equation number."""
    equation_number = start_equation

    def equation(formula: str) -> None:
        nonlocal equation_number
        equation_number += 1
        add_equation(doc, formula, equation_number)

    add_heading(doc, "3 Complete derivation and code-level physical realization", 1)
    add_body(doc, "本节按照 Li 2003 从本构关系、Fourier 因子分解、纵向场消元、层内本征模到外部 Rayleigh 通道的推导顺序 [5]，重新推导当前后端实际执行的全部物理路径。所有矩阵公式均与 material.cpp、fourier.cpp、pattern.cpp、layer.cpp、smatrix.cpp、geometry.cpp 和 field.cpp 中的实现逐项核对。本文采用正交直角晶格；Li 2003 的斜坐标度量张量不在当前实现范围内，因此只借鉴其推导方法和边界连续性逻辑，不声称实现了任意斜晶格。")

    add_heading(doc, "3.1 Physical scope and implementation boundaries", 2)
    add_table(doc, ["Physical object", "Implemented formulation", "Exact applicability / limitation"], [
        ["Uniform scalar layer", "4×4 Berreman state with analytic TE/TM eigenbasis", "Exact for scalar complex ε and μ; no numerical degeneracy"],
        ["Uniform tensor layer", "Per-harmonic numerical 4×4 Berreman eigensystem", "Arbitrary complex 3×3 ε and μ with nonsingular zz entries"],
        ["1D lamellar tensor grating", "Analytic Fourier coefficients and directional Li inverse rule", "Interface normal aligned with x or y"],
        ["2D scalar analytic pattern", "Analytic circle/rectangle/polygon indicators", "Safe disjoint, nested, union, or laminar compositions"],
        ["2D scalar general pattern", "Sampled Fourier blocks; optional PolBasis or Kottke", "PolBasis requires nonsingular scalar ε and μ"],
        ["2D tensor general pattern", "Analytic direct blocks plus sampled-composite sequential L₂L₁", "Ordered coordinate factorization; sample-grid convergence required"],
        ["Layer connection", "Tangential continuity and Redheffer S cascade", "All retained propagating and evanescent modes"],
        ["Observables", "Order-resolved R/T, coherent amplitudes, S parameters, thermal deficits, fields", "Exterior injection requires a lossless scalar superstrate"],
    ], widths=[3.6, 6.5, 5.5], caption="3 Exact physical scope of the implemented backend routes.")

    add_heading(doc, "3.2 Maxwell convention, normalization, and Floquet basis", 2)
    add_body(doc, "时间因子固定为 exp(−iωt)。代码中的 H 已按真空阻抗归一化，因此 Maxwell 旋度方程不显式出现 ε₀、μ₀ 或 Z₀。令 k₀=ω/c=2π/λ，材料张量均为相对张量，则")
    equation("∇×E=i k₀ μ H,    ∇×H=−i k₀ ε E")
    add_body(doc, "对正交周期 Λx、Λy，任一场分量采用二维 Floquet 展开。α 表示 HarmonicBasis 中的离散二元序号 (mα,nα)，N 表示实际保留的谐波总数；Circular 截断可能使 N 小于外接矩形网格点数。")
    equation("F(x,y,z)=Σ_{α=1}^{N} F_α(z) exp[i k₀(Kx,α x+Ky,α y)]")
    equation("Kx,α=n_inc sinθ cosφ+mα λ/Λx,    Ky,α=n_inc sinθ sinφ+nα λ/Λy")
    add_body(doc, "Kx 与 Ky 因而是 N×N 对角矩阵。makeHarmonicBasisCount() 按实际倒格矢半径 m²/Λx²+n²/Λy² 排序并保留完整的最后一圈之前的全部点，避免只截取简并壳层的一部分；makeHarmonicBasisOrders() 的 Circular 模式取同时满足给定 orderX/orderY 上限的最大倒空间圆盘，Parallelogramic 模式保留完整矩形索引范围。零级 (0,0) 必须存在并显式记录 centerIdx。")
    add_body(doc, "入射上半空间必须是无损、各向同性且具有正实折射率的标量介质。该限制并非 Maxwell 方程限制，而是为了使单个远场入射端口具有唯一的功率归一化。下半空间可以参与一般模态求解；只有具有实轴向通量的通道才进入远场功率与热通道求和。")

    add_heading(doc, "3.3 Constitutive models implemented in material.cpp", 2)
    add_body(doc, "Material 统一返回 {ε(λ),μ(λ)} 或完整 {ε̿(λ),μ̿(λ)}。常数折射率输入通过 ε=n²、μ=1 转换；Air 使用 ε=1，Si 和 Ge 的内置常数折射率分别为 3.48 和 4.0。色散张量以精确 wavelength key 缓存，并在并行扫描时通过互斥发布，缓存只改变重复求值次数，不改变公式。")
    equation("n(λ)=√[ε(λ)μ(λ)],    ε_fromIndex=n²,    μ_fromIndex=1")
    add_table(doc, ["Model", "Tensor character", "Primary code function"], [
        ["Constant / Air / Si / Ge", "Scalar", "Material::constant(), Material::fromIndex()"],
        ["Drude", "Scalar dispersive", "drudeEpsilon()"],
        ["GrapheneKubo", "Effective scalar thin layer", "grapheneKuboEpsilon()"],
        ["PhononPolariton", "Rotated biaxial tensor", "phononPolaritonEpsilonTensor()"],
        ["YIG / Ce:YIG", "Arbitrarily oriented gyrotropic tensor", "yigEpsilonTensor()"],
        ["WSM", "Dispersive gyrotropic tensor", "wsmEpsilonTensor()"],
        ["BlackPhosphorusDrude", "Rotated in-plane tensor", "blackPhosphorusEpsilonTensor()"],
        ["InAsMagneto", "y-biased xz Hall tensor", "inasEpsilonTensor()"],
        ["CdTe / InSb Lorentz–Drude", "y-biased xz Hall tensor", "lorentzDrudeEpsilonTensor()"],
    ], widths=[4.0, 5.5, 6.1], caption="4 Constitutive models included in the backend.")

    add_heading(doc, "3.3.1 Scalar Drude model", 3)
    add_body(doc, "对金属和用户给定的自由载流子介质，Drude 分母严格使用 ω²+iγω，与 exp(−iωt) 约定一致；被动 γ>0 时产生 Im(ε)>0。")
    equation("ε_D(ω)=ε∞−ωp²/(ω²+iγω),    μ=1")

    add_heading(doc, "3.3.2 Local Kubo graphene and effective-layer conversion", 3)
    add_body(doc, "Graphene 被表示为厚度 tg 的等效体层。后端同时保留带间和带内局域 Kubo 电导 [13]，并使用 ω̃=ω+i/τ。对数在支割处选择与正费米能连续的分支；若计算得到的对数虚部为正，则减去 2πi。")
    equation("ω̃=ω+i/τ,    Eγ=ℏω̃")
    equation("σ_inter=i e²/(4πℏ) ln[(2|μc|−Eγ)/(2|μc|+Eγ)]")
    equation("σ_intra=i e²kBT/[πℏ²ω̃]·{μc/(kBT)+2 ln[1+exp(−μc/kBT)]}")
    equation("σg=σ_inter+σ_intra,    εg=1+iσg/(ε₀ωtg),    μg=1")
    add_body(doc, "此模型忽略非局域波矢依赖、层间耦合和量子有限尺寸效应；tg 只是将二维面电导转换为 RCWA 体介电常数的数值厚度，不能解释为石墨的宏观体厚度。")

    add_heading(doc, "3.3.3 Biaxial phonon-polariton model", 3)
    add_body(doc, "每个主轴使用 TO/LO 声子波数形式的 Lorentz 响应。代码以 ν=10⁴/λμm 得到 cm⁻¹ 波数，并允许绕 z 轴旋转 ψ。")
    equation("εj(ν)=ε∞,j{1+(νLO,j²−νTO,j²)/(νTO,j²−ν²−iγjν)},    j∈{x,y,z}")
    equation("εxx′=c²εx+s²εy,  εyy′=s²εx+c²εy,  εxy′=εyx′=cs(εx−εy),  c=cosψ, s=sinψ")

    add_heading(doc, "3.3.4 Gyrotropic YIG / Ce:YIG model", 3)
    add_body(doc, "令 m̂ 为归一化磁化方向，反对称叉乘矩阵 [m̂]× 满足 [m̂]×v=m̂×v。代码实现 ε=εdI−ig[m̂]×，等价分量形式如下。改变 m̂ 的符号会严格翻转所有旋光非对角项。")
    equation("ε_YIG=εd I−i g[m̂]× = [[εd, ig mz, −ig my],[−ig mz, εd, ig mx],[ig my, −ig mx, εd]],    μ=I")

    add_heading(doc, "3.3.5 Weyl-semimetal model", 3)
    add_body(doc, "WSM 使用对角光学电导与由 Weyl 节点分离产生的反对称 Hall 项。令 Ef 为焦耳单位费米能、b 为节点分离模、b̂ 为其方向、vF 为费米速度、gd 为简并度、τ 为弛豫时间，定义有效精细结构常数 rs=e²/(4πε₀ℏvF)。")
    equation("ω̄=ℏ(ω+i/τ)/Ef,    rs=e²/(4πε₀ℏvF)")
    equation("g₁=fFD(−Efω̄/2)−fFD(Efω̄/2),    g₂(ξ)=fFD(−Efξ)−fFD(Efξ)")
    equation("f₁=ε₀rsgdEf ω̄g₁/(6ℏ),    f₂=iε₀rsgdEf/(6πℏ)")
    equation("f₃=4{1+(π²/3)(kBT/Ef)²}/ω̄")
    equation("f₄=8ω̄∫₀^{ξc} ξ[g₂(ξ)−g₁]/(ω̄²−4ξ²)dξ,    σ=f₁+f₂(f₃+f₄)")
    equation("εD=εb+iσ/(ωε₀),    εA=b e²/(2π²ℏωε₀),    ε_WSM=εD I+iεA[b̂]×")
    add_body(doc, "积分使用 1500 个等距节点的复数梯形求积；节点、权重和 g₂ 只依赖材料参数，构造材料时预计算。该积分离散是材料模型的数值组成，因而文档将其与 RCWA 谐波截断误差分开报告。")

    add_heading(doc, "3.3.6 Black-phosphorus Drude sheet", 3)
    add_body(doc, "BP 先由带隙 Δ、晶格常数 a 和经验能带系数构造 x/y 有效质量，再计算二维 Drude 面电导并转为厚度 tbp 的等效张量。")
    equation("γBP=4ae/π,    ηc=ℏ²/me,    νc=ℏ²/(1.4me)")
    equation("mx=ℏ²/(2γBP²/Δ+ηc),    my=ℏ²/(2νc)")
    equation("Dj=πns e²/mj,    σj=iℏDj/[π(ℏω+iΓ)],    j∈{x,y}")
    equation("εj=1+iσj/(ε₀ωtbp),    εz=1")
    equation("εBP(ψ)=Rz(ψ) diag(εx,εy,1) Rz(ψ)ᵀ")

    add_heading(doc, "3.3.7 Magnetized InAs Drude tensor", 3)
    add_body(doc, "磁场定义为带符号的 +y 方向 B。令 m*=mr me、n3D 为 m⁻³ 载流子密度、ωp²=n3De²/(ε₀m*)、ωc=eB/m*、ω̃=ω+iγ。")
    equation("D_B=ω(ω̃²−ωc²),    ωp²=n3De²/(ε₀m*),    ωc=eB/m*")
    equation("εxx=εzz=ε∞−ωp²ω̃/D_B,    εyy=ε∞−ωp²/(ωω̃)")
    equation("gB=iωp²ωc/D_B,    ε_InAs=[[εxx,0,−gB],[0,εyy,0],[gB,0,εxx]]")
    add_body(doc, "B→−B 只翻转 xz/zx Hall 项；对角损耗不变。这一性质被单元测试用于检查磁场符号和 Onsager–Casimir 对称性。")

    add_heading(doc, "3.3.8 Magnetized CdTe/InSb Lorentz–Drude tensor", 3)
    add_body(doc, "CdTe 和 InSb 共用带横向光学共振 ωT 的磁化 Lorentz–Drude 模型，仅默认参数不同。")
    equation("D_L=ω(ω̃²−ωc²)−ωT²ω̃")
    equation("εxx=εzz=ε∞(1−ωp²ω̃/D_L),    gL=iωp²ωc/D_L")
    equation("εyy=ε∞{1+ωp²/(ωT²−ω²−iγω)}")
    equation("ε_LD=[[εxx,0,−gL],[0,εyy,0],[gL,0,εxx]],    μ=I")

    add_heading(doc, "3.4 Fourier coefficients, convolution matrices, and geometry", 2)
    add_body(doc, "对晶胞面积 Acell，材料或指示函数的 Fourier 系数以及截断卷积矩阵定义为")
    equation("f̂pq=Acell⁻¹∫cell f(x,y)e^{−i(Gp x+Gq y)}dA,    [f]αβ=f̂_{mα−mβ,nα−nβ}")
    add_body(doc, "一维二元矩形条带的均值、非零谐波与偏移相位由 coeffsForBinary() 直接给出。")
    equation("f̂0=fg+(fr−fg)F,    f̂p≠0=(fr−fg) sin(πpF)/(πp)e^{−i2πpδ}")
    add_body(doc, "圆、旋转矩形和多边形使用解析指示系数。下式中的 G=(2πm/Λx,2πn/Λy)，J₁ 为一阶 Bessel 函数，sinc(u)=sin(u)/u。")
    equation("χ̂circle=πR²/Acell ·[2J₁(|G|R)/(|G|R)]e^{−iG·rc}")
    equation("χ̂rect=4hxhy/Acell ·sinc(G′x hx)sinc(G′y hy)e^{−iG·rc},    G′=R(−ψ)G")
    equation("χ̂poly(G≠0)=i/(|G|²Acell) Σedges (GxΔy−GyΔx)e^{−iG·(a+b)/2}sinc[G·(b−a)/2]")
    add_body(doc, "对无法安全解析组合的二维图案，在像元中心采样并进行 DFT/FFTW。几何缓存保存每个材料槽的指示函数系数，使色散扫描只重新线性组合材料值而不重复点内判定。")
    equation("f̂pq≈(SxSy)⁻¹Σ_{u=0}^{Sx−1}Σ_{v=0}^{Sy−1}fuv e^{−i2π{p[(u+1/2)/Sx−1/2]+q[(v+1/2)/Sy−1/2]}}")
    add_table(doc, ["Geometry route", "Coefficient construction", "Fallback trigger"], [
        ["Circle", "Bessel indicator", "Unsafe overlap or cross-cell composition"],
        ["Rotated rectangle", "Product of two sinc factors", "Unsupported overwrite/overlap order"],
        ["Simple polygon", "Boundary-integral coefficient", "Self-intersection or invalid area"],
        ["Nested/disjoint scalar regions", "Analytic indicator sums/differences", "Ambiguous material overwrite"],
        ["Tensor laminar regions", "Componentwise analytic tensor deltas", "Genuinely 2D tensor boundary"],
        ["General composition", "Centered sampled DFT/FFTW", "Default safe fallback"],
    ], widths=[3.4, 6.3, 5.9], caption="5 Analytic geometry and sampled Fourier fallback rules.")

    add_heading(doc, "3.5 Li factorization traced to Li 2003", 2)
    add_body(doc, "Li 2003 强调：材料与场同时不连续时不能直接对其乘积使用 Laurent 规则 [5]。以 x 为界面法向，先把 D=εE 改写为以连续的 Dx、Ey、Ez 为变量的 Schur 形式，再进行 Fourier 变换。定义 C[g] 为 g 的卷积矩阵，则代码 fillLiQFromConvolution() 实现")
    equation("Qxx=C[1/εxx]⁻¹")
    equation("Qxj=Qxx C[εxj/εxx],    Qix=C[εix/εxx]Qxx,    i,j∈{y,z}")
    equation("Qij=C[εix/εxx]QxxC[εxj/εxx]+C[εij−εixεxj/εxx],    i,j∈{y,z}")
    add_body(doc, "这正是 Li 1998 的一维各向异性展开以及 Li 2003 的块算子 Q=l₁⁺F₁l₁⁻(ε)=L₁(ε) [5,14]。若界面法向为 y，fillYNormalLiQFromConvolution() 交换 x/y 枢轴并使用 Qyy=C[1/εyy]⁻¹。μ 张量完全沿相同路径构造。")
    equation("Q^(x)=l₁⁺F₁l₁⁻(ε),    Q^(y)=l₂⁺F₂l₂⁻(ε)")
    add_body(doc, "Li 2003 进一步把一维构造写成可复用块算子。对 3×3 块矩阵 A 和固定枢轴 τ，lτ± 不改变外层张量维数；Aij 可以是标量，也可以是上一轮部分 Fourier 变换产生的方阵。矩阵乘法次序必须保持。")
    equation("[lτ±(A)]ττ=Aττ⁻¹")
    equation("[lτ±(A)]τj=Aττ⁻¹Aτj,    [lτ±(A)]iτ=AiτAττ⁻¹")
    equation("[lτ±(A)]ij=Aij±AiτAττ⁻¹Aτj,    i,j≠τ")
    add_body(doc, "令 Fτ 对 xτ 做部分 Fourier 变换，并以相应系数生成 Toeplitz 块，则 Lτ=lτ⁺Fτlτ⁻。后端 fillSequentialLiQ2d() 现在逐项执行 Li 2003 式 (20) 的固定顺序；ε 和 μ 分别走完全相同的算法。")
    equation("ε̂=L₂L₁(ε)=l₂⁺F₂l₂⁻l₁⁺F₁l₁⁻(ε)")
    equation("μ̂=L₂L₁(μ)=l₂⁺F₂l₂⁻l₁⁺F₁l₁⁻(μ)")
    add_numbered(doc, [
        "在每个 (x,y) 材料样点直接计算 l₁⁻(ε) 或 l₁⁻(μ) 的复合函数；不从各因子的已截断 Fourier 系数重建乘积。",
        "固定 y，沿 x 生成完整 Toeplitz 块 F₁，并对 x 模态块施加 l₁⁺；因此第一轮枢轴逆发生在第二次 Fourier 变换之前。",
        "把 L₁ 的输出视为 y 的矩阵值函数，逐 y 样点施加 l₂⁻，再沿 y 生成块 Toeplitz 矩阵并施加 l₂⁺。",
        "先在 (2Mx+1)(2My+1) 完整矩形谐波包络中完成全部块逆；Circular basis 只在 L₂L₁ 完成后抽取请求阶次。",
        "投影后再计算 Qzz⁻¹，供 layer.cpp 的纵向场消元使用；εxx、第一轮 Qyy 或最终 Qzz 奇异时显式报错。",
    ])
    add_body(doc, "有限截断下 L₂L₁ 与 L₁L₂ 一般不相等。后端选择 Li 2003 的 L₂L₁，不默认做二者平均；Smagin 等的现代推导指出平均虽可改善几何对称性，却可能牺牲所选形式的内部一致性和能量平衡 [15]。对于解析 tensor region，普通 ε/μ 卷积仍使用精确 circle/rectangle/polygon indicator；只有两次部分变换之间的复合函数由几何材料槽样本计算。")

    add_heading(doc, "3.6 Scalar PolBasis, Kottke, and Lanczos options", 2)
    add_body(doc, "PolBasis 只接受非奇异标量 ε、μ，并沿用 S4 兼容的偏振分解概念 [12]。令 D=C[ε]、R=C[1/ε]、Δ=R⁻¹−D，t=(tx,ty) 为周期切向矢量场，P=t tᵀ。VL 使用全局最大范数归一化的平滑 t，NV 对每点单位化；一维依赖时直接选择精确常切向方向。")
    equation("Pxx=C[tx²], Pxy=C[txty], Pyy=C[ty²],    Δ=C[1/ε]⁻¹−C[ε]")
    equation("Exx=D+ΔPxx, Exy=ΔPxy, Eyx=ΔPxy, Eyy=D+ΔPyy")
    equation("Qxx=Eyy, Qxy=−Eyx, Qyx=−Exy, Qyy=Exx, Qzz=D,    stored(Qzz⁻¹)=R")
    add_body(doc, "Jones 版本把同一直接/逆规则放入复 Jones 旋转基。令 Ux、Uy 为局部复基矢的卷积矩阵，则实现的 2N 变换为")
    equation("T=[[Uy,Ux*],[−Ux,Uy*]],    E_J=T diag(D,R⁻¹)T⁻¹")
    add_body(doc, "Kottke 路径在混合像元内先转到界面法向 n 与切向 t，再按界面扰动理论对保持连续的组合量做填充率平均 [11]。对 2×2 面内张量 a、b 和第一材料占比 f，代码先计算")
    equation("τ00=f(−1/a_nn)+(1−f)(−1/b_nn),    τ01=f(a_nt/a_nn)+(1−f)(b_nt/b_nn)")
    equation("τ10=f(a_tn/a_nn)+(1−f)(b_tn/b_nn),    τ11=f(a_tt−a_tn a_nt/a_nn)+(1−f)(b_tt−b_tn b_nt/b_nn)")
    equation("εeff,nn=−1/τ00,  εeff,nt=−τ01/τ00,  εeff,tn=−τ10/τ00,  εeff,tt=τ11−τ10τ01/τ00")
    add_body(doc, "混合像元已包含界面法向逆规则，因此 Kottke 后不再重复施加方向性 Li 变换。Lanczos 则对卷积矩阵的非零谐波差乘以径向 jinc 窗；它改变截断表示但不改变材料连续模型。")
    equation("L(Δm,Δn)=[2J₁(2πρ)/(2πρ)]^p,  ρ=|GΔ|/(2s+bmin),  s=(Gmax+bmin)w,  bmin=min(Λx⁻¹,Λy⁻¹)")

    add_heading(doc, "3.7 Longitudinal elimination and the full 4N periodic operator", 2)
    add_body(doc, "令 Eij 和 Mij 分别表示已经选定因子分解后的 N×N ε、μ 块，Dx=Kx、Dy=Ky。z 分量 Maxwell 方程给出")
    equation("Ez=E33⁻¹(DyHx−DxHy−E31Ex−E32Ey)")
    equation("Hz=M33⁻¹(DxEy−DyEx−M31Hx−M32Hy)")
    add_body(doc, "代入四个切向旋度方程并按 Ψ=[Ex;Ey;Hx;Hy] 排列，得到 AΨ=γΨ。为消除任何符号歧义，下面完整列出 computeAnisotropicTensorPeriodicModesImpl() 的 16 个块。矩阵乘法次序不可交换。")
    equation("A=[[A00,A01,A02,A03],[A10,A11,A12,A13],[A20,A21,A22,A23],[A30,A31,A32,A33]]")
    equation("A00=−DxE33⁻¹E31−M23M33⁻¹Dy;  A01=−DxE33⁻¹E32+M23M33⁻¹Dx\nA02=DxE33⁻¹Dy+M21−M23M33⁻¹M31;  A03=−DxE33⁻¹Dx+M22−M23M33⁻¹M32")
    equation("A10=−DyE33⁻¹E31+M13M33⁻¹Dy;  A11=−DyE33⁻¹E32−M13M33⁻¹Dx\nA12=DyE33⁻¹Dy−M11+M13M33⁻¹M31;  A13=−DyE33⁻¹Dx−M12+M13M33⁻¹M32")
    equation("A20=−DxM33⁻¹Dy−E21+E23E33⁻¹E31;  A21=DxM33⁻¹Dx−E22+E23E33⁻¹E32\nA22=−DxM33⁻¹M31−E23E33⁻¹Dy;  A23=−DxM33⁻¹M32+E23E33⁻¹Dx")
    equation("A30=−DyM33⁻¹Dy+E11−E13E33⁻¹E31;  A31=DyM33⁻¹Dx+E12−E13E33⁻¹E32\nA32=−DyM33⁻¹M31+E13E33⁻¹Dy;  A33=−DyM33⁻¹M32−E13E33⁻¹Dx")
    add_body(doc, "这一路径允许 ε、μ 为一般复数非对称张量，并保留电磁交叉耦合。唯一代数前提是 E33、M33 的截断矩阵可逆；若不可逆，代码显式失败而不是替换为伪逆或正则化后继续。")

    add_heading(doc, "3.8 Exact 2N reductions", 2)
    add_body(doc, "当 μ=μrI 且因子化 ε 的非对角块全为零时，可消去磁场并形成 2N 的 γ² 电场问题。令 e=[Ex;Ey]，下列 R 块直接对应 computePeriodicModesReduced()。")
    equation("R00=μrE11−DxE33⁻¹DxE11−Dy²;    R01=−DxE33⁻¹DyE22+DxDy")
    equation("R10=−DyE33⁻¹DxE11+DxDy;    R11=μrE22−DyE33⁻¹DyE22−Dx²")
    equation("R e=γ² e,    R=[[R00,R01],[R10,R11]]")
    add_body(doc, "磁场分子由 C e 给出，随后除以 γ。")
    equation("C=[[−μr⁻¹DxDy, μr⁻¹Dx²−E22],[E11−μr⁻¹Dy², μr⁻¹DyDx]],    h=Ce/γ")
    add_body(doc, "若 ε 允许 xy/yx 耦合但 xz、yz、zx、zy 块为零，则仍可精确降阶。代码构造 γE=QH、γH=CE 并求解 (QC)E=γ²E：")
    equation("Q=[[DxE33⁻¹Dy, μrI−DxE33⁻¹Dx],[DyE33⁻¹Dy−μrI, −DyE33⁻¹Dx]]")
    equation("C=[[−μr⁻¹DxDy−E21, μr⁻¹Dx²−E22],[E11−μr⁻¹Dy², μr⁻¹DyDx+E12]]")
    equation("(QC)e=γ²e,    h=Ce/γ")
    add_body(doc, "2N 路径是对同一 4N Maxwell 系统的块消元，不是近似。任何不满足精确零块条件的张量都回退到完整 4N 路径。")

    add_heading(doc, "3.9 Uniform Berreman modes, modal direction, and normalization", 2)
    add_body(doc, "均匀张量层对每个谐波单独求解 4×4 Berreman 矩阵。标量层的 TE/TM 两重简并会使通用本征向量任意旋转，因此代码使用解析基。")
    equation("γ²=εrμr−Kx²−Ky²,    Im(γ)≥0; if Im(γ)=0 then Re(γ)≥0")
    equation("ŝ=(−Ky,Kx,0)/√(|Kx|²+|Ky|²),    E_TE=ŝ,    H_TE=k×E_TE/μr")
    equation("H_TM=ŝ,    E_TM=−k×H_TM/εr")
    add_body(doc, "一般本征模先按欧氏范数归一，再按传播方向排序。若 |Imγ|>10⁻¹⁰，Imγ>0 的衰减模进入 forward 集；近实根使用 z 向 Poynting 通量。")
    equation("Φz=Re Σα(Ex,α Hy,α*−Ey,α Hx,α*),    Wj←Wj/√|Φz,j|")
    equation("Xj^+=exp(i k₀γj d),    Xj^−=exp[−i k₀γj^(up)d]")
    add_body(doc, "倏逝模的 Φz 可以为零，此时保留欧氏归一；它们仍参与界面近场耦合。只有外部近实根且通量权重大于零的通道进入远场 R/T 与热通道。")

    add_heading(doc, "3.10 y-mirror symmetry split", 2)
    add_body(doc, "若每个 (Kx,Ky) 都有唯一的 (Kx,−Ky) 伙伴，并且直接块与因子化块满足极性向量的 y 镜像奇偶性，则 2N 算子可投影到两个 N 阶扇区。Ex 在 ky=0 上为偶，Ey 为奇；磁场是轴向量，因此电、磁扇区相反。")
    equation("P_y:(m,n)↦(m,−n),    S_E=diag(P_y,−P_y),    S_H=−S_E")
    equation("A_even=U_evenᵀAU_even,    A_odd=U_oddᵀAU_odd")
    add_body(doc, "启用前还检查跨扇区残差、本征残差和展开后的有限性；任一检查失败即回退到未分裂问题。该加速不改变谐波基、矩阵元素或容差之外的物理项。")

    add_heading(doc, "3.11 Interfaces, propagation, and the Redheffer cascade", 2)
    add_body(doc, "在界面处连续 Ψ=[Ex;Ey;Hx;Hy]。以 a 表示向 +z/forward 的振幅，b 表示向 −z/backward 的振幅，则")
    equation("W_L^+a_L+W_L^−b_L=W_R^+a_R+W_R^−b_R")
    equation("[W_L^−,−W_R^+][b_L;a_R]=[−W_L^+,W_R^−][a_L;b_R]")
    add_body(doc, "dense interface 通过带主元线性求解得到 X=A⁻¹B，但实现从不显式形成 A⁻¹。两个紧凑均匀 Berreman 基之间可先构造 C=W_R⁻¹W_L 并作 2×2 块 Schur 消元：")
    equation("C=[[C11,C12],[C21,C22]],  S11=−C22⁻¹C21,  S12=C22⁻¹,  S21=C11+C12S11,  S22=C12C22⁻¹")
    add_body(doc, "层内传播没有反射，forward 和 backward 只出现在相反的透射块。")
    equation("S_prop=[[0,X^−],[X^+,0]]")
    add_body(doc, "设左子系统为 L、右子系统为 R，D=(I−R11L22)⁻¹。代码 fullStarProduct() 对两个右端一起求解以复用分解。")
    equation("S11=L11+L12DR11L21,    S12=L12DR12")
    equation("S21=R21(L21+L22DR11L21),    S22=R22+R21L22DR12")
    add_body(doc, "S 矩阵级联只传播有界的端口反射/透射量，避免厚层倏逝模在全局 transfer matrix 中同时出现 exp(+|Imγ|d) 与 exp(−|Imγ|d)。")
    add_body(doc, "可选 EnhancedTMatrix 路径直接对应 Moharam 等人 1995 年增强透射矩阵的 Eqs. (28)–(32) [16]。从出射端向入射端加载第 ℓ 层时，代码解 Wℓ[Aℓ;Bℓ]=Fℓ+1，并以线性求解形成 Tℓ=Aℓ⁻¹Xℓ⁺、Fℓ=Wℓ⁺+Wℓ⁻Xℓ⁻BℓTℓ；传播对角矩阵始终留在右端，不形成指数增长的 (Xℓ⁺)⁻¹。完整两端口通过正向和反向各执行一次同一递推获得。")

    add_heading(doc, "3.12 Excitation, diffraction power, and coherent polarization", 2)
    add_body(doc, "零级入射端口按外部解析 TE/TM 基定义。Both、LCP 和 RCP 在振幅层相干叠加，不能把两个独立功率结果事后平均。当前 exp(−iωt) 和 +z 端口约定为")
    equation("a_TE=(1,0), a_TM=(0,1), a_Both=(1,1)/√2, a_LCP=(1,i)/√2, a_RCP=(1,−i)/√2")
    add_body(doc, "对入射列 a，首先计算真实入射通量 Pinc；同一衍射级的 TE/TM 输出相干求和后再按端口通量权重计算。")
    equation("Rα=[|rTE,α|²wTE,α^r+|rTM,α|²wTM,α^r]/Pinc")
    equation("Tα=[|tTE,α|²wTE,α^t+|tTM,α|²wTM,α^t]/Pinc")
    equation("R=ΣαRα,    T=ΣαTα,    A=1−R−T,    conservation=R+T")
    add_body(doc, "R0/T0 是 (0,0) 级两个偏振输出的总功率；ZeroOrderAmplitudeResult 则保留 2×2 复振幅矩阵，因此可在外部构造任意相干偏振而不丢失相位。")

    add_heading(doc, "3.13 Directional absorption and emission channels", 2)
    add_body(doc, "先用外部端口通量对完整两端口 S 做功率归一化。对于局域、线性、被动并作为同温发射体处理的系统，顶端入射通道的吸收是列缺陷，而顶端出射通道的发射是行缺陷 [17–19]：")
    equation("A_op=I−S†S,    E_op=I−SS†")
    equation("αj=(A_op)jj=1−Σi|Sij|²,    ej=(E_op)jj=1−Σk|Sjk|²")
    add_body(doc, "实现只对真实辐射端口求和，倏逝端口不作为热浴通道。TE/TM 非对角元保留圆偏振所需的相干项；设 cA=(A_op)TE,TM、cE=(E_op)TE,TM，则")
    equation("α_LCP/RCP=(α_TE+α_TM)/2 ∓ Im(cA)")
    equation("e_LCP/RCP=(e_TE+e_TM)/2 ∓ Im(cE)")
    add_body(doc, "数值 clamp 只把机器舍入导致的微小越界压回 [0,1]，不会把明显的能量错误重归一化。在非互易结构中通常 A_op≠E_op，因此同一方向同一偏振的 α 与 e 不被强制相等。热 API 还检查 (ε−ε†)/(2i) 与 (μ−μ†)/(2i) 的最小本征值；主动或损耗算子不定的材料仍可做普通散射计算，但不能输出具有热力学命名的 emissivity。若各层温度不同，必须分别计算各区域涨落源，不能仅由全局 I−SS† 代替。")

    add_heading(doc, "3.14 Internal and exterior field reconstruction", 2)
    add_body(doc, "StackAmplitudeSolver 使用与光谱相同的界面与传播约定求得每层顶部 forward 振幅 aℓ(0) 和底部 backward 振幅 bℓ(dℓ)。在层内深度 z，")
    equation("cℓ(z)=[diag(e^{ik₀γ⁺z})aℓ(0); diag(e^{ik₀(−γ⁻)(dℓ−z)})bℓ(dℓ)]")
    equation("Ψℓ(z)=Wℓ cℓ(z)")
    add_body(doc, "纵向场从与本征问题相同的因子化块恢复，而不是用独立近似。")
    equation("Ez=E33⁻¹(KyHx−KxHy−E31Ex−E32Ey)")
    equation("Hz=M33⁻¹(KxEy−KyEx−M31Hx−M32Hy)")
    add_body(doc, "最后对全部保留谐波作空间重建。XY、XZ、YZ 平面共享预计算的一维相位行，避免每个分量重复求指数。")
    equation("F(x,y,z)=Σα Fα(z) exp{i(2π/λ)[Kx,αx+Ky,αy]}")
    add_body(doc, "|E| 和 |H| 分别由三个复分量模平方和的平方根计算。精确外部 Rayleigh 截止处 forward/backward 基合并，场振幅表示不唯一，因此场 API 显式拒绝该点；光谱界面对相同基使用透明极限处理。")

    add_heading(doc, "3.15 Adaptive z slicing and exact layer routing", 2)
    add_body(doc, "锥形和任意填充率剖面不是新 Maxwell 模型，而是沿 z 的分段常数近似。线性锥形根据最大允许填充率步长 ΔFtol 选择切片数，并在每片中点取样。")
    equation("Ns=clip[max(Nmin,ceil(|Fbottom−Ftop|/ΔFtol)),Nmin,Nmax]")
    equation("Fi=Ftop+(Fbottom−Ftop)(i+1/2)/Ns,    di=d/Ns")
    add_body(doc, "分段剖面对每个相邻控制点区间按 |ΔF|/ΔFtol 分配切片并保留至少一片，再在全局 Nmin/Nmax 预算内按最大余数法调整。每片继续使用完整 lamellar Fourier/Li/S-matrix 路径。")
    add_body(doc, "所有周期输入仅在材料张量逐项精确相等、或预计算的直接块/因子化块精确等于同一 scalar identity 时退化为 UniformTmm。路由不使用“足够小即忽略”的物理容差，因而不会静默删除微小损耗、旋光或磁光项。")

    add_heading(doc, "3.16 Explicit limitations of the present physics backend", 2)
    add_bullets(doc, [
        "晶格矢量目前沿正交 x/y 轴；未实现 Li 2003 的一般斜坐标度量张量。",
        "一般二维张量采用固定坐标顺序 L₂L₁；Li 2003 的严格边界推导要求侧壁平行坐标面，曲线或斜边界仍需 sample-grid/harmonic convergence study。",
        "PolBasisVL/NV/Jones 仅支持非奇异标量 ε、μ；张量边界必须使用默认张量路径或显式 Kottke。",
        "本构关系只含 ε 和 μ；未包含磁电耦合 ξ/ζ、手性、本征空间色散、非线性或时变调制。",
        "材料模型是局域频域模型；Graphene、WSM 与半导体模型不含非局域波矢修正。",
        "外部入射上半空间必须无损且标量；精确 Rayleigh 截止处不输出场平面。",
        "自适应锥形层是 z 向切片收敛，不是曲面坐标精确解；必须同时检查切片数和 Fourier 谐波收敛。",
        "热通道仅适用于局域线性被动材料和同温发射体；多温结构需要逐区域涨落电动力学源，主动介质只保留普通散射 API。",
    ])

    return equation_number


def build_document() -> Document:
    doc = Document()
    configure_document(doc)
    props = doc.core_properties
    props.title = "An RCWA-C++ Backend for Anisotropic and Nonreciprocal Periodic Structures"
    props.subject = "Springer-style original research manuscript"
    props.author = "RCWA-C++ Project Team"
    props.keywords = "RCWA; Fourier modal method; Berreman; Li factorization; S-matrix; nonreciprocal optics"
    props.comments = "Generated by docs/generate_backend_implementation_docx.py"

    add_title_page(doc)
    add_abstract_block(doc, "摘要", "本文给出一个面向各向异性、磁光和非互易周期结构的 C++ 严格耦合波分析（RCWA）后端。后端将物理均匀层表示为统一的 4×4 Berreman 切向场系统，将真实横向图案层表示为 Fourier 模态系统，并以稳定散射矩阵级联连接两类层。实现保留解析几何 Fourier 系数、Li Fourier 因子分解、2N 降阶与 4N 完整张量本征路径、交叉偏振、倏逝模态和定向热辐射通道。针对宽带光谱的性能瓶颈，本文引入严格实数算子的 sgeev/dgeev 分支、缓存友好的 LAPACK 行列存储转换、连续模态矩阵重建、镜像对称检查去重、层缓存策略预分类和统一批处理执行器。以 Huang 等人的 2026 年 WSM/Si 方孔结构为基准，在 1201 个波长、正反两个角度、TE/TM、100 个保留谐波和 20 个工作线程下，底层计算时间由 20.093 s 降至 13.098 s，减少 34.8%。Release 完整回归测试全部通过；4,804 条光谱与热通道输出均为有限值，R+T+A 残差为零。结果表明，该重构在不减少谐波、不均匀化图案和不修改 Maxwell/S-matrix 物理公式的条件下显著提高了宽带求解效率。")
    add_keywords(doc, "关键词", "严格耦合波分析；Fourier 模态法；Berreman 4×4 方法；Li 因子分解；散射矩阵；非互易光学；高性能计算")
    add_abstract_block(doc, "Abstract", "A C++ rigorous coupled-wave analysis backend is presented for anisotropic, magneto-optical, and nonreciprocal periodic structures. Physically uniform layers are represented by a unified 4×4 Berreman tangential-field formulation, whereas laterally patterned layers are treated using a Fourier modal formulation. Both layer classes are connected through a stable scattering-matrix cascade. Analytic geometric Fourier coefficients, Li factorization, reduced 2N and full tensor 4N eigenproblems, polarization conversion, evanescent modes, and directional thermal channels are retained. Performance-critical refactoring introduces real-valued LAPACK eigensolvers for exactly real operators, cache-blocked matrix-layout conversion, contiguous modal-state reconstruction, non-redundant mirror-symmetry validation, preclassified layer-cache policies, and a unified wavelength-batch executor. For the Huang 2026 WSM/Si square-hole benchmark with 1201 wavelengths, two opposite angles, TE/TM polarization, 100 retained harmonics, and 20 workers, backend wall time decreases from 20.093 to 13.098 s (34.8%). The complete Release regression suite passes, all 4,804 spectral and thermal-channel records are finite, and the maximum R+T+A residual is zero. The optimization therefore improves throughput without changing the retained Maxwell, Fourier-factorization, or scattering formulations.")
    add_keywords(doc, "Keywords", "rigorous coupled-wave analysis; Fourier modal method; Berreman method; Li factorization; scattering matrix; nonreciprocal optics; high-performance computing")

    add_table(doc, ["Symbol", "Definition"], [
        ["λ, k₀", "Vacuum wavelength and vacuum wavenumber, k₀=2π/λ"],
        ["ε, μ", "Relative permittivity and permeability tensors"],
        ["Kₓ, Kᵧ", "Normalized transverse-wavevector operators with O(N) diagonal storage"],
        ["γ", "Normalized longitudinal propagation constant"],
        ["N", "Number of retained two-dimensional Fourier harmonics"],
        ["W", "Modal tangential-field matrix"],
        ["S", "Power-port scattering matrix"],
        ["R, T, A", "Total reflectance, transmittance, and absorptance"],
    ], widths=[3.0, 12.6], caption="1 Nomenclature used throughout the manuscript.")

    add_heading(doc, "1 Introduction", 1)
    add_body(doc, "严格耦合波分析亦称 Fourier 模态法，是周期光栅、超表面、光子晶体薄层和周期吸收体的核心频域算法之一 [1–4]。其基本思想是在横向周期方向展开材料与场，在每层内求解有限维 Maxwell 本征系统，并通过界面连续性连接层间模态。算法精度取决于谐波截断、材料不连续处的 Fourier 因子分解、模态分类和层间级联稳定性；运行时间则由 N×N 卷积矩阵、2N/4N 本征问题以及大规模波长扫描共同决定。")
    add_body(doc, "对于含一般复张量 ε 和 μ 的非互易结构，仅使用标量 TE/TM 两套独立方程并不充分。偏振转换、磁光反对称项和倾斜主轴会耦合 Ex、Ey、Hx 和 Hy。Berreman 4×4 形式能够统一描述均匀各向异性层 [7]，而图案层需要张量 Fourier 算子。与此同时，直接连乘传输矩阵会放大倏逝模态的指数增长，故全局堆栈必须使用稳定的散射矩阵或等价递推 [6,8,9]。")
    add_body(doc, "已有实现常见三类问题：第一，将物理均匀层错误送入高维 RCWA，造成不必要的本征分解；第二，为追求速度而忽略交叉偏振、减少谐波或近似删除张量项；第三，在批量波长和角度计算中重复构造静态 Fourier 张量、缓存策略和求解计划。本文以“物理公式不退化、数值路径可审计、性能收益可复现”为原则重构后端。")
    add_body(doc, "本文贡献如下：(1) 参考 Li 2003 的推导组织，从 Maxwell 方程、本构关系和边界连续性完整推导当前正交晶格后端；(2) 实现一般二维 ε/μ 张量的有序 L₂L₁，包括部分 Fourier 变换之间的矩阵值块逆与圆形基后投影；(3) 逐项列出全部内置材料模型、解析/采样 Fourier 系数、Li/PolBasis/Kottke、2N/4N 模态、S-matrix、热通道与场重建公式；(4) 明确斜晶格、任意边界法向矢量张量分解和非局域材料等适用边界；(5) 将批处理、缓存和线性代数数据布局重构为连贯的可扩展后端；(6) 通过解析基准、本地直接 Berreman 单层/多层交叉结果、完整回归测试和宽带光谱验证正确性；(7) 量化 100 谐波宽带计算的 34.8% 时间下降。")

    add_heading(doc, "2 Mathematical formulation", 1)
    add_heading(doc, "2.1 Time convention, coordinates, and harmonic basis", 2)
    add_body(doc, "采用 exp(−iωt) 时间约定，层沿 +z 顺序堆叠，磁场以自由空间阻抗归一化。频域 Maxwell 方程及归一化平面波关系为")
    add_equation(doc, "∇×E = i k₀ μH,    ∇×H = −i k₀ εE,    k×E = μH,    k×H = −εE", 1)
    add_body(doc, "设晶格周期为 Λx、Λy，谐波 α=(mα,nα)。上半空间必须是无损正实折射率的标量介质，从而入射通量具有无歧义归一化。")
    add_equation(doc, "Kₓ,α=n_inc sinθ cosφ+mα λ/Λₓ,    Kᵧ,α=n_inc sinθ sinφ+nα λ/Λᵧ", 2)
    add_body(doc, "Circular 截断按倒空间半径保留最接近目标计数的谐波，Parallelogramic 截断保留矩形索引范围。零阶索引不是以数组中点猜测，而由 HarmonicBasis::centerIndex() 显式定位。")

    add_heading(doc, "2.2 Uniform anisotropic layers: 4×4 Berreman system", 2)
    add_body(doc, "每个谐波的切向状态定义为 ψ=[Ex,Ey,Hx,Hy]ᵀ。由 Maxwell 方程的 z 分量精确消去 Ez 和 Hz，要求 εzz、μzz 非奇异：")
    add_equation(doc, "E_z=(KᵧHₓ−KₓHᵧ−ε_zxEₓ−ε_zyEᵧ)/ε_zz", 3)
    add_equation(doc, "H_z=(KₓEᵧ−KᵧEₓ−μ_zxHₓ−μ_zyHᵧ)/μ_zz", 4)
    add_body(doc, "将式 (3)–(4) 代入切向方程得到 Aψ=γψ。berremanDeltaMatrixImpl() 先构造纵向消元行，再由同一组 Maxwell 方程生成四个切向行；berremanStateMatrix() 将规范 Berreman 状态映射为项目统一的 [Ex,Ey,Hx,Hy] 状态，以减少一般 ε/μ 非对角项的人工符号错误。该路径不假设材料互易、张量对称或 μ 为标量。")
    add_equation(doc, "γEₓ=KₓE_z+μ_yxHₓ+μ_yyHᵧ+μ_yzH_z", 5)
    add_equation(doc, "γEᵧ=KᵧE_z−μ_xxHₓ−μ_xyHᵧ−μ_xzH_z", 6)
    add_equation(doc, "γHₓ=KₓH_z−ε_yxEₓ−ε_yyEᵧ−ε_yzE_z", 7)
    add_equation(doc, "γHᵧ=KᵧH_z+ε_xxEₓ+ε_xyEᵧ+ε_xzE_z", 8)
    add_body(doc, "当且仅当 ε=εI、μ=μI 严格成立时，使用解析 TE/TM 基处理精确简并；输出仍为完整 4×4 W block。任何非零张量偏离均进入一般本征路径，避免以容差静默删除用户提供的微小各向异性。")
    add_equation(doc, "γ²=εμ−Kₓ²−Kᵧ²", 9)

    add_heading(doc, "2.3 Patterned layers: Fourier convolution and Li factorization", 2)
    add_body(doc, "对横向非均匀层，将材料张量各分量在晶胞内展开。矩形、圆、椭圆和多边形等安全几何优先使用解析指示函数系数；只有复杂重叠、自交或不受支持组合才使用 FFTW 采样。解析路径避免像素化边界误差，也使色散扫描可以复用几何系数。")
    add_equation(doc, "f̂_pq=A_cell⁻¹∫_cell f(x,y)exp[−i(G_p x+G_q y)]dA", 10)
    add_equation(doc, "[F]_{αβ}=f̂_(mα−mβ,nα−nβ)", 11)
    add_body(doc, "材料不连续处若对同时不连续的场与材料使用直接 Laurent 乘积，会产生较慢收敛和 Gibbs 误差。1D 层沿界面法向保留 Li inverse rule [3]；一般二维 tensor ε/μ 按 Li 2003 执行有序 L₂L₁。解析张量图案的普通卷积保留解析 indicator，而中间复合函数使用材料槽样本。Pol/NVF 仍只用于标量边界；一般各向异性张量不会被强制投影到标量 PolBasis。")
    add_table(doc, ["Formulation", "Backend operation", "Applicability"], [
        ["Default", "Analytic direct blocks; directional 1D Li; ordered 2D tensor L₂L₁", "Scalar and tensor"],
        ["PolBasisVL", "Smooth globally normalized tangent-vector factorization", "Scalar patterned boundary"],
        ["PolBasisNV", "Pointwise normal/tangent projector factorization", "Scalar patterned boundary"],
        ["PolBasisJones", "Complex Jones-basis transform around direct/inverse rules", "Scalar patterned boundary"],
        ["Kottke", "Subpixel effective tensor based on interface normals and filling fractions", "Explicitly selected"],
        ["Lanczos", "Radial jinc smoothing of nonzero Fourier differences", "Explicitly selected"],
    ], widths=[2.8, 8.6, 4.2], caption="2 Fourier-factorization routes and their validated scopes.")

    add_heading(doc, "2.4 Reduced 2N and full tensor 4N modal operators", 2)
    add_body(doc, "TensorFourierMatrices 同时保存直接卷积块 eps/mu、求解所用 liEpsQ/liMuQ 以及 zz 逆块。若 μ 为共同标量且 ε 的耦合结构允许，后端通过精确代数消元构造 2N 的 γ² 电场本征问题，再以 Maxwell 方程恢复 Hx、Hy。若结构条件不满足，则构造 Ψ=[Ex;Ey;Hx;Hy] 的完整 4N 一阶算子。降阶不是物理近似，而是对同一方程的块消元。")
    add_body(doc, "y-mirror 分裂仅在 Kx/Ky 镜像映射唯一、所有直接与 Li 张量块满足对应奇偶性、跨扇区残差小于阈值、两个扇区本征残差可靠时启用。任一检查失败即自动回退到未分裂 2N 或 4N 问题。")

    add_heading(doc, "2.5 Mode classification, normalization, and propagation", 2)
    add_body(doc, "在 exp(ik₀γz) 约定下，Im(γ)>0 的模态沿 +z 衰减并优先归为 forward。近无损传播模态用 Poynting 通量确定能流方向，因此双负介质可具有负相位常数和正向能流。传播模态按 |Pz|⁻¹ᐟ² 归一化，倏逝模态保留在内部耦合中但远场功率权重为零。")
    add_equation(doc, "P_z∝Re(EₓHᵧ*−EᵧHₓ*)", 12)
    add_equation(doc, "X_j⁺=exp(ik₀γ_j⁺d),    X_j⁻=exp(−ik₀γ_j⁻d)", 13)
    add_body(doc, "forward 振幅以层顶部为参考，backward 振幅以层底部为参考，从存储层面避免形成指数增长的反向倏逝传播因子。boundedExp() 检测非有限值和真实溢出；只有幅度低于浮点最小正规数时才返回数值零。")

    add_heading(doc, "2.6 Interface matching and stable S-matrix cascade", 2)
    add_body(doc, "相邻层在界面满足 Ex、Ey、Hx、Hy 连续。均匀—均匀界面优先采用逐谐波 4×4 Berreman 基变换与 Schur block 求解；残差或条件检查不可靠时回退到带主元的完整连续性方程。涉及图案层时使用完整 4N dense interface。")
    add_equation(doc, "W_L⁺a_L+W_L⁻b_L=W_R⁺a_R+W_R⁻b_R", 14)
    add_equation(doc, "[b_L;a_R]=[S₁₁ S₁₂;S₂₁ S₂₂][a_L;b_R]", 15)
    add_body(doc, "全局堆栈使用 Redheffer star product [6]，反馈项通过线性求解而非显式求逆获得。连续均匀段被压缩为逐谐波局部 block，光谱计算只传播所请求的入射列，并可投影到具有辐射通量的输出行。")
    add_equation(doc, "D=(I−R₁₁L₂₂)⁻¹,    S₁₁=L₁₁+L₁₂DR₁₁L₂₁,    S₁₂=L₁₂DR₁₂", 16)
    add_equation(doc, "S₂₁=R₂₁(L₂₁+L₂₂DR₁₁L₂₁),    S₂₂=R₂₂+R₂₁L₂₂DR₁₂", 17)

    add_heading(doc, "2.7 Power, polarization, and directional thermal channels", 2)
    add_body(doc, "反射和透射按外部端口的实际通量归一化，不以裸 |r|²、|t|² 代替。TE、TM、Both、LCP 和 RCP 先在复幅层相干组合，再计算功率，因此保留交叉偏振相位。")
    add_equation(doc, "R_j=|r_j|²w_j^(ref)/P_inc,    T_j=|t_j|²w_j^(trn)/P_inc", 18)
    add_equation(doc, "R=Σ_jR_j,    T=Σ_jT_j,    A=1−R−T", 19)
    add_body(doc, "定向热通道由功率归一化 S 的列缺陷 I−S†S 与行缺陷 I−SS† 分别给出吸收和发射 [17–19]，并保留同一衍射阶 TE/TM 非对角相干项。在非互易系统中不强制同通道 absorptivity 与 emissivity 相等；材料 Hermitian 损耗算子必须半正定，且全局行亏损只代表同温发射体。")

    equation_number = add_complete_physics_derivation(doc, start_equation=19)

    add_heading(doc, "4 Software architecture and execution model", 1)
    add_heading(doc, "4.1 Layered backend architecture", 2)
    add_body(doc, "公开 Simulation/RcwaSolver API 只负责配置；StackBuilder 固化谐波基、晶格和层缓存策略；每个波长/角度生成 PreparedStack；层求解器输出统一 LayerModes；S-matrix 模块消费 LayerModes 并输出光谱、振幅或热通道。场重建复用同一 PreparedStack 和模态约定，不另建一套物理模型。")
    add_centered_figure(doc, architecture_figure(), width=Cm(15.6))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Fig. 1", "Backend data flow from material and geometry input to spectral, field, and thermal observables.")
    add_table(doc, ["Module", "Primary responsibility", "Files"], [
        ["Material", "Scalar/tensor ε and μ, dispersive models, exact wavelength cache", "material.hpp/.cpp"],
        ["Fourier", "Harmonic basis, convolution matrices, Li/PolBasis/Kottke/Lanczos", "fourier.hpp/.cpp"],
        ["Pattern", "Analytic region coefficients, sampled fallback, geometry cache", "pattern.hpp/.cpp"],
        ["Layer", "Uniform 4×4 and periodic 2N/4N modal systems", "layer.hpp/.cpp"],
        ["Geometry", "Lattice inference, layer routing, cache policy, PreparedStack", "geometry.hpp/.cpp"],
        ["S-matrix", "Interfaces, propagation, cascade, power and thermal channels", "smatrix.hpp/.cpp"],
        ["Batch solver", "Wavelength/angle plans, cache scheduling, worker execution", "solver.cpp/spectrum.cpp"],
        ["Field", "Tangential/longitudinal Fourier fields and plane sampling", "field.hpp/.cpp"],
        ["Matrix", "Dense CBLAS GEMM/LAPACK solve/eig plus structured DiagonalOperator scaling", "matrix.hpp/.cpp"],
    ], widths=[2.8, 8.1, 4.7], caption="6 Backend modules and ownership boundaries.")

    add_heading(doc, "4.2 Exact layer routing", 2)
    add_body(doc, "路由不使用近似阈值。只有张量逐元素完全一致或预计算 Fourier blocks 精确表示同一 scalar identity 时，周期输入才退化为 UniformTmm。该规则避免把微小但有意设置的旋光或损耗项删除。")
    add_table(doc, ["Input layer", "UniformTmm condition", "Otherwise"], [
        ["UniformLayer", "Always", "—"],
        ["GratingLayer", "fill=0, fill=1, or identical ridge/groove tensors", "PatternedRcwa"],
        ["PeriodicLayer2D", "All sampled cells have exactly identical ε/μ", "Sampled RCWA after anti-alias checks"],
        ["PatternedLayer2D", "No region or every region equals background", "Analytic or sampled RCWA"],
        ["PrecomputedPeriodicLayer2D", "Direct and factorized blocks are the same scalar identity", "Precomputed RCWA"],
    ], widths=[3.6, 8.0, 4.0], caption="7 Exact routing conditions for supported layer representations.")

    add_heading(doc, "4.3 Cache policy and wavelength-batch executor", 2)
    add_body(doc, "StackBuilder 构造时将层预分类为 None、Static 或 Dynamic 周期张量策略，并一次记录是否含周期层、动态周期层和色散材料。静态 Fourier 张量跨全光谱复用；动态周期层每波长构造一次并由同波长的多个角度共享；Material 色散张量使用精确 wavelength key 和互斥发布。")
    add_body(doc, "runPreparedWavelengthBatch() 统一零阶振幅与定向热通道的波长循环：准备静态缓存、按需构造动态缓存、调用 StackBuilder::prepare()，再执行结果投影回调。该执行器删除了两个独立 API 中重复且容易漂移的缓存判断和构栈逻辑。")
    add_code(doc, """
build immutable StackBuilder and static periodic cache
parallel for wavelength index:
    build only dynamic periodic tensors for this wavelength
    prepare Kx, Ky, exterior media, and every finite-layer mode
    solve requested incident columns and projected output rows
    convert the common stack result to spectrum/amplitude/thermal output
""")

    add_heading(doc, "4.4 Field reconstruction", 2)
    add_body(doc, "场平面求解先由相同 S-matrix 得到每层顶部 forward 和底部 backward 振幅，随后乘局部传播相位恢复切向 Fourier 系数。均匀层按式 (3)–(4) 恢复 Ez、Hz；图案层按 liEpsQ/liMuQ 的纵向消元恢复。最后叠加 exp[i(kx x+ky y)] 得到空间场。界面切向连续性与光谱求解完全共享，因此不会出现“光谱正确但场采用另一套符号”的分叉。")

    add_heading(doc, "5 Performance-oriented backend refactoring", 1)
    add_heading(doc, "5.1 Profiling protocol and identified bottlenecks", 2)
    add_body(doc, "性能分析使用隔离的 −pg Release-like 构建和 Huang 结构的小规模单线程波长扫描，再以正式 Release/MKL 多线程全谱确认收益。分析表明，外部 MKL 本征与线性求解占主要时间；项目内可控热点依次为 LAPACK 行/列主序转换、实数算子仍调用复数 geev、4N 模态矩阵跨行写入、镜像张量块重复检查以及批处理缓存判断重复。仅凭源文件行数不能判断冗余，优化必须以调用次数和壁钟时间为依据。")

    add_heading(doc, "5.2 Dual real/complex eigensolver path", 2)
    add_body(doc, "eig() 对输入矩阵执行严格实数检查。若每个元素的虚部恰为零，调用 sgeev/dgeev；若任一虚部非零，调用 cgeev/zgeev。实数 geev 返回 WR、WI 和成对实向量列：WI(j)>0 时，第 j 列和 j+1 列分别是复本征向量的实部和虚部。后端重建 v_j=v_R+iv_I 与 v_(j+1)=v_R−iv_I，并检查共轭对结构和有限性。该选择没有用容差抹去损耗或旋光项。")
    equation_number += 1
    add_equation(doc, "A∈R^(n×n):  Av=(ω_r+iω_i)v,    v=v_R+iv_I", equation_number)
    add_body(doc, "中心对称、无损的 Si/空气方孔周期层产生严格实数降阶算子，因而能够使用实数 LAPACK。WSM、金属损耗、一般旋光均匀层或任意复数 Fourier 算子仍使用复数路径。新增实旋转矩阵 [[0,−1],[1,0]] 测试验证重建的 ±i 本征对及 Av−λv 残差。")

    add_heading(doc, "5.3 Cache-blocked LAPACK layout conversion", 2)
    add_body(doc, "项目 Matrix 使用 row-major，而底层 LAPACK work 接口以 column-major 调用，以避免 LAPACKE row-major 包装器的临时分配。原实现按列读取 row-major 源，产生大跨步访问；重构以 32×32 tile 转置，使源行和目标列在小块内保持缓存驻留。MKL 构建下 std::complex 与 LAPACK complex 直接赋值，其他 LAPACKE 后端继续显式转换实部/虚部。")
    equation_number += 1
    add_equation(doc, "A_col(c·n+r) ← A_row(r·n+c),    (r,c) processed in 32×32 tiles", equation_number)

    add_heading(doc, "5.4 Contiguous modal-state reconstruction and symmetry validation", 2)
    add_body(doc, "降阶本征系统恢复 W 时，先计算每个 γ 及 1/γ，再按 Ex、Ey、Hx、Hy 的连续 row-major 行写入 forward/backward 列，避免在 mode–harmonic 双循环中重复索引乘法和跨行散写。磁场恢复仍严格使用 Maxwell 关系，upward 列只翻转磁场符号。")
    add_body(doc, "镜像验证首先识别完全零张量块；对非零块只检查镜像 involution 的规范半边，因为反向关系代数等价。零块快速路径和成对去重不改变阈值与奇偶定义。本征残差 GEMM 检查经实验确认对总时间影响很小，故完整保留。")

    add_heading(doc, "5.5 Complexity and memory scaling", 2)
    add_table(doc, ["Operation", "Dimension", "Asymptotic cost", "Reuse strategy"], [
        ["Analytic Fourier assembly", "N×N blocks", "O(N²)", "Static across wavelengths if nondispersive"],
        ["Sampled FFT coefficients", "Sx×Sy grid", "O(S log S)", "Geometry indicators cached"],
        ["Reduced periodic eig", "2N", "O((2N)³)", "Mirror split when rigorously valid"],
        ["Full tensor eig", "4N", "O((4N)³)", "Used only when tensor coupling requires it"],
        ["Dense interface/cascade", "2N modal ports", "O(N³)", "Partial incident columns/output rows"],
        ["Uniform segment", "4×4 per harmonic", "O(N)", "Compact blocks; no dense 4N W"],
        ["Spectrum batch", "W wavelengths", "O(W·C_solve)", "Outer worker parallelism and wavelength cache"],
    ], widths=[3.6, 2.4, 3.3, 6.3], caption="8 Dominant computational costs and implemented reuse mechanisms.")

    add_heading(doc, "6 Verification methodology", 1)
    add_heading(doc, "6.1 Verification hierarchy", 2)
    add_body(doc, "验证分为四层：线性代数原语、单层 Maxwell 模态、界面/堆栈散射、Python 端到端光谱。每层都有独立可观测量，避免只用最终能量守恒掩盖错误。例如本征向量必须先满足 Av−γv 残差；随后检查六个 Maxwell 分量；再检查界面切向连续；最后才检查 R、T、A。")
    add_table(doc, ["Level", "Representative test", "Acceptance evidence"], [
        ["Linear algebra", "Complex solve; real and complex geev", "Residual below scale-aware tolerance"],
        ["Uniform media", "Vacuum, scalar slab, arbitrary ε/μ tensor", "Analytic γ or six-equation Maxwell residual"],
        ["Interfaces", "Fresnel TE/TM; compact versus dense 4×4", "Amplitude/power agreement and continuity"],
        ["Periodic media", "1D Li, 2D scalar/tensor, mirror split", "Dense-route and reference agreement"],
        ["Global stack", "Lossless, lossy, negative index, nonreciprocal", "Conservation/passivity/Onsager-aware checks"],
        ["Batch/cache", "Single point versus wavelength/angle batch", "Identical ordered results"],
        ["Python binding", "Raw spectrum, thermal tuple, solve_fr", "Finite rows, shape and channel consistency"],
    ], widths=[2.8, 6.1, 6.7], caption="9 Multi-level validation strategy.")

    add_heading(doc, "6.2 Analytic and cross-path benchmarks", 2)
    add_body(doc, "真空、单界面和均匀薄膜分别与解析传播、Fresnel 和 Airy/TMM 结果比较。ε=μ=−1 的双负介质用于检验 forward 方向依据能流而非 Re(γ) 符号。相同张量被分别表示为 UniformLayer 和 periodic tensor blocks，以比较 γ 多重集合与完整散射结果。")
    add_body(doc, "有损倾斜各向异性薄膜与 Wu WSM/SiO2 五周期/Ag 多层均由 tests/rcwaTests.cpp 内的测试专用直接 Berreman 路径重算。该路径逐层构造 exp(i k0 Delta d)，再一次联立四个外部反射/透射未知量，并与生产用局部界面稳定 S-matrix 级联比较。单层参数为 λ=0.6328 μm、d=0.173 μm、θ=23°、n_entry=1、n_exit=1.52，两条本地路径的功率差小于 3×10⁻¹²。多层参数为 λ=9.882 μm、Air/[WSM(0.050 μm)/SiO2(3.652 μm)]^5/Ag(0.300 μm)/n=1.45、TM、θ=±30°。直接传播与稳定级联的代数不同，但共享本项目材料模型、Berreman 状态构造和线性代数后端，因此属于可重建的本地交叉核验，不冒充第二个独立求解器。")
    add_table(doc, ["Polarization", "R_total", "T_total", "R+T"], [
        ["TM (p)", "0.034470574954951826", "0.929249773938293", "0.9637203488932448"],
        ["TE (s)", "0.057979359696230000", "0.913216551144567", "0.9711959108407970"],
    ], widths=[3.4, 4.1, 4.1, 4.0], caption="10 Local direct-Berreman slab cross-validation results.")
    add_body(doc, "Wu 多层在 +30° 时 R=0.839782340557609、T=2.17407305201711×10⁻14，在 −30° 时 R=0.196321891152458、T=5.93467228115177×10⁻14；测试同时固定这四个回归值并比较两条本地计算路径。全局传递矩阵只用于这些受控测试，不替代厚层和强倏逝问题中的生产 S-matrix。")

    add_heading(doc, "6.3 Regression suite and new targeted tests", 2)
    add_body(doc, "2026-07-27 的正式 Release/MKL 构建执行 86 个 Catch2 test cases 和 73,366 个 assertions，全部通过。测试覆盖：(1) 实数非对称矩阵产生复共轭本征对时的 LAPACK 重建；(2) StackBuilder 对 None/Static/Dynamic 周期层的分类；(3) 静态缓存跨波长复用和动态缓存按波长生成；(4) 统一批处理执行器与逐点求解一致；(5) 均匀张量 Berreman 与周期张量表示的完整 S/R/T/场等价；(6) 张量界面的 Li 适用性与联合收敛元数据；(7) 一般张量损耗算子的半正定性与主动材料热接口拒绝；(8) 本地直接 Berreman 单层与 Wu 多层交叉路径。单精度 rcwa 核心目标编译链接通过；完整单精度测试目标仍受既有测试代码中 vector<double> 硬编码阻塞，该问题不位于求解核心。")

    add_heading(doc, "7 Results", 1)
    add_heading(doc, "7.1 Benchmark configuration", 2)
    add_body(doc, "端到端性能使用 examples/run_huang_2026_wsm_si_square_holes_fig2.py。结构为 Si 方孔阵列/Ge/WSM/Ag，周期 8.30 μm，方孔宽 2.40 μm；波长 16.4–17.6 μm，共 1201 点；角度 +5° 和 −5°；TE/TM；Circular 截断保留 100 个谐波；Workers=20；RCWA_BLAS_THREADS=1。该配置含高阶二维周期本征问题、色散 WSM/Ag、正反角和热通道，较小型 1D 光栅更能代表后端瓶颈。")
    add_table(doc, ["Metric", "Before", "After", "Change"], [
        ["Raw backend wall time", "20.093251 s", "13.098160 s", "−34.8%"],
        ["Full solve_fr wall time", "Not separately recorded", "13.623083 s", "Includes Python pairing"],
        ["C++ test wall time", "4.22 s", "2.87–3.10 s", "Approximately −30%"],
        ["Raw spectrum rows", "4804", "4804", "Unchanged"],
        ["Paired solve_fr rows", "2402", "2402", "Unchanged"],
    ], widths=[4.3, 3.6, 3.6, 4.1], caption="11 Performance and output-size comparison on the Huang 2026 benchmark.")
    add_centered_figure(doc, performance_figure(), width=Cm(13.0))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Fig. 2", "Measured backend wall time before and after refactoring. The physical configuration, harmonic count, output channels, and worker settings are identical.")

    add_heading(doc, "7.2 Numerical integrity of the optimized spectrum", 2)
    add_table(doc, ["Quantity", "Observed value"], [
        ["Finite raw spectral and thermal records", "All 4804 records"],
        ["Maximum |R+T+A−1|", "0.000×10⁰ at stored precision"],
        ["Reflectance range", "0.00293927–0.994102"],
        ["Absorptance range", "0.00589798–0.997061"],
        ["Maximum TE nonreciprocity metric η", "0.982371"],
        ["Maximum TM nonreciprocity metric η", "0.961159"],
        ["Forward/reverse solve_fr conservation residual", "0 for both TE and TM"],
    ], widths=[7.0, 8.6], caption="12 Numerical integrity checks for the optimized full spectrum.")
    add_body(doc, "输出守恒并非通过截断或后处理强制修正。A 按 1−R−T 定义，热通道由相同散射算子的行/列缺陷计算；若 S-matrix 或功率权重错误，两者不会同时自动满足通道一致性。TE/TM 各 1201 点且正反角配对完整，说明批处理输出顺序和 Python 组合逻辑未被性能重构破坏。")

    add_heading(doc, "7.3 Contribution of individual optimizations", 2)
    add_body(doc, "在 −pg 单线程 50 波长/双角度诊断中，缓存分块转换、连续 W 重建和镜像去重将时间由约 4.21 s 降至 3.58 s；加入严格实数 geev 后进一步降至约 2.80 s。正式 20-worker 全谱最终降低 34.8%。取消按波长分组的实验反而将全谱从约 20.09 s 恶化至 23.73 s，说明分组除张量复用外还改善局部性和调度竞争，因此该实验被撤销。关闭本征残差验证几乎没有收益，故保留完整正确性检查。")

    add_heading(doc, "8 Discussion", 1)
    add_heading(doc, "8.1 Why the speedup does not alter the physical model", 2)
    add_body(doc, "主要收益来自为严格实数矩阵选择等价的实数 LAPACK、改变矩阵转置顺序、改变 W 的内存写入顺序、减少数学上重复的镜像比较，以及合并重复批处理控制流。没有减少 N，没有把非零虚部当零，没有删除倏逝模态，没有忽略交叉偏振，也没有将 2D 方孔均匀化。Li blocks、Maxwell 算子、模态归一化、界面连续性和 Redheffer 公式均保持不变。")

    add_heading(doc, "8.2 Extensibility", 2)
    add_body(doc, "LayerSpec 使用 variant 统一层类型；StackBuilder 缓存策略与层物理求解分离；LayerModes 是界面、光谱和场的共同契约。新增解析几何时只需提供 indicator Fourier 系数；新增色散材料时实现 Material tensor callback；新增层表示时需实现晶格视图、厚度、精确均匀判定、Fourier 张量和模式构造。批量 API 不需要复制波长缓存循环。")

    add_heading(doc, "8.3 Limitations and applicability", 2)
    add_bullets(doc, [
        "入射 superstrate 必须是无损、正实折射率的标量介质，以保证远场入射功率归一化。",
        "有限层支持一般 ε/μ 张量，但公共 Material 模型尚未包含 magnetoelectric ξ/ζ 双各向异性耦合。",
        "纵向消元要求 εzz、μzz 非奇异；奇异材料输入会显式报错。",
        "一次 solve 中所有周期层必须共享一致的二维晶格。",
        "采样 PeriodicLayer2D 必须满足保留谐波差阶的无混叠采样；复杂几何收敛需做分辨率研究。",
        "实数 geev 仅在虚部逐元素严格为零时启用；极小但非零损耗仍走复数路径。",
        "当前全局并行以波长/角度任务为主；高阶 4N 问题可能受内存带宽和 MKL 并发饱和限制。",
        "热通道要求局域线性被动材料且通常按同温堆栈解释；多温涨落源、主动介质发射和非局域噪声不在当前接口内。",
        "固定版本 S4 的历史标量 1D/2D 参考值与本地直接 Berreman 单层/多层交叉路径已纳入回归，但后者共享材料和状态构造，不能冒充第二求解器；一般二维磁光张量图案、完整非互易热两端口及全部近场分量仍未闭环，不能据此声称商业软件等价。",
    ])
    add_note(doc, "Prohibited shortcuts", "Future optimization must not reduce user-requested harmonics, threshold nonzero anisotropy to zero, homogenize a patterned layer, drop polarization conversion, remove internal evanescent modes, replace stable solves by explicit inverses, or conceal errors through post-hoc energy renormalization.")

    add_heading(doc, "9 Reproducibility and software availability", 1)
    add_body(doc, "本文结果对应当前工作区 C++ 核心、Python 绑定和示例脚本。Release 构建使用 MinGW C++20、Intel oneAPI MKL LAPACKE/CBLAS、FFTW3 和 pybind11。建议外层 spectrum workers 与 MKL 内层线程二选一扩展；本基准使用 20 个外层 workers 和单线程 MKL。")
    add_code(doc, r"""
# Configure and build the Release backend and tests
cmake --preset release
cmake --build --preset release --parallel 4

# Run the complete C++ regression suite
ctest --preset release -V

# Run the benchmarked Springer-manuscript example backend
$env:RCWA_BLAS_THREADS = "1"
python examples\run_huang_2026_wsm_si_square_holes_fig2.py

# Regenerate this manuscript
python docs\generate_backend_implementation_docx.py
""")

    add_heading(doc, "10 Conclusions", 1)
    add_body(doc, "本文将 RCWA-C++ 后端整理为物理层路由、模态层、散射层和批处理层边界清晰的实现。均匀层使用统一 4×4 Berreman 描述，图案层使用解析/采样 Fourier 与 Li 因子分解，层间通过稳定 S-matrix 级联。性能重构使代表性的 100 谐波二维非互易宽带光谱由 20.093 s 降至 13.098 s，且完整回归、本征残差、物理通量和正反向热通道验证保持通过。结果支持一个核心结论：RCWA 后端的高收益优化应优先针对线性代数类型选择、数据布局、缓存生命周期和重复控制流，而不是牺牲谐波、张量耦合或倏逝模态。")

    add_heading(doc, "Declarations", 1)
    add_heading(doc, "Funding", 2)
    add_body(doc, "No external funding information was supplied for this software manuscript.")
    add_heading(doc, "Competing interests", 2)
    add_body(doc, "The authors declare that no competing-interest information has been supplied. This statement must be confirmed before journal submission.")
    add_heading(doc, "Author contributions", 2)
    add_body(doc, "Conceptualization, software, validation, performance analysis, and manuscript approval should be assigned to named authors before submission. The present repository document intentionally does not fabricate individual contributions.")
    add_heading(doc, "Data and code availability", 2)
    add_body(doc, "The current RCWA-C++ implementation is proprietary closed-source software. Source code and regression tests are maintained in the local repository and may be made available only under explicit written authorization from the copyright holder. Third-party components remain subject to their respective licenses.")

    add_heading(doc, "References", 1)
    add_reference(doc, 1, "Moharam MG, Gaylord TK. Rigorous coupled-wave analysis of planar-grating diffraction. J Opt Soc Am. 1981;71:811–818. https://doi.org/10.1364/JOSA.71.000811")
    add_reference(doc, 2, "Moharam MG, Grann EB, Pommet DA, Gaylord TK. Formulation for stable and efficient implementation of the rigorous coupled-wave analysis of binary gratings. J Opt Soc Am A. 1995;12:1068–1076. https://doi.org/10.1364/JOSAA.12.001068")
    add_reference(doc, 3, "Li L. Use of Fourier series in the analysis of discontinuous periodic structures. J Opt Soc Am A. 1996;13:1870–1876. https://doi.org/10.1364/JOSAA.13.001870")
    add_reference(doc, 4, "Lalanne P, Morris GM. Highly improved convergence of the coupled-wave method for TM polarization. J Opt Soc Am A. 1996;13:779–784. https://doi.org/10.1364/JOSAA.13.000779")
    add_reference(doc, 5, "Li L. Fourier modal method for crossed anisotropic gratings with arbitrary permittivity and permeability tensors. J Opt A Pure Appl Opt. 2003;5:345–355. https://doi.org/10.1088/1464-4258/5/4/307")
    add_reference(doc, 6, "Redheffer RM. On the relation of transmission-line theory to scattering and transfer. J Math Phys. 1962;41:1–41.")
    add_reference(doc, 7, "Berreman DW. Optics in stratified and anisotropic media: 4×4-matrix formulation. J Opt Soc Am. 1972;62:502–510. https://doi.org/10.1364/JOSA.62.000502")
    add_reference(doc, 8, "Li L. Formulation and comparison of two recursive matrix algorithms for modeling layered diffraction gratings. J Opt Soc Am A. 1996;13:1024–1035. https://doi.org/10.1364/JOSAA.13.001024")
    add_reference(doc, 9, "Whittaker DM, Culshaw IS. Scattering-matrix treatment of patterned multilayer photonic structures. Phys Rev B. 1999;60:2610–2618. https://doi.org/10.1103/PhysRevB.60.2610")
    add_reference(doc, 10, "Tikhodeev SG, Yablonskii AL, Muljarov EA, Gippius NA, Ishihara T. Quasiguided modes and optical properties of photonic crystal slabs. Phys Rev B. 2002;66:045102. https://doi.org/10.1103/PhysRevB.66.045102")
    add_reference(doc, 11, "Kottke C, Farjadpour A, Johnson SG. Perturbation theory for anisotropic dielectric interfaces, and application to subpixel smoothing of discretized numerical methods. Phys Rev E. 2008;77:036611. https://doi.org/10.1103/PhysRevE.77.036611")
    add_reference(doc, 12, "Liu V, Fan S. S4: A free electromagnetic solver for layered periodic structures. Comput Phys Commun. 2012;183:2233–2244. https://doi.org/10.1016/j.cpc.2012.04.026")
    add_reference(doc, 13, "Hanson GW. Dyadic Green's functions and guided surface waves for a surface conductivity model of graphene. J Appl Phys. 2008;103:064302. https://doi.org/10.1063/1.2891452")
    add_reference(doc, 14, "Li L. Reformulation of the Fourier modal method for surface-relief gratings made with anisotropic materials. J Mod Opt. 1998;45:1313–1334. https://doi.org/10.1080/09500349808230649")
    add_reference(doc, 15, "Smagin I, Dyakov S, Gippius N. The Fourier modal method for gratings with bi-anisotropic materials. arXiv:2510.05973v1. 2025.")
    add_reference(doc, 16, "Moharam MG, Gaylord TK, Pommet DA, Grann EB. Stable implementation of the rigorous coupled-wave analysis for surface-relief gratings: enhanced transmittance matrix approach. J Opt Soc Am A. 1995;12:1077–1086. https://doi.org/10.1364/JOSAA.12.001077")
    add_reference(doc, 17, "Beenakker CWJ. Thermal radiation and amplified spontaneous emission from a random medium. Phys Rev Lett. 1998;81:1829–1832. https://doi.org/10.1103/PhysRevLett.81.1829")
    add_reference(doc, 18, "Krüger M, Bimonte G, Emig T, Kardar M. Trace formulas for nonequilibrium Casimir interactions, heat radiation, and heat transfer for arbitrary objects. Phys Rev B. 2012;86:115423. https://doi.org/10.1103/PhysRevB.86.115423")
    add_reference(doc, 19, "Guo C, Zhao B, Fan S. Adjoint Kirchhoff's law and general symmetry implications for all thermal emitters. Phys Rev X. 2022;12:021023. https://doi.org/10.1103/PhysRevX.12.021023")

    add_heading(doc, "Appendix A Full 4N tensor operator implemented in layer.cpp", 1)
    add_body(doc, "令 Eij=liEpsQ[i][j]、Mij=liMuQ[i][j]。以下矩阵乘法顺序不可交换；代码在不能严格降阶时构造 A=block4(A00,…,A33) 并求 AΨ=γΨ。")
    add_code(doc, """
A00 = -Kx E33^-1 E31 - M23 M33^-1 Ky
A01 = -Kx E33^-1 E32 + M23 M33^-1 Kx
A02 =  Kx E33^-1 Ky  + M21 - M23 M33^-1 M31
A03 = -Kx E33^-1 Kx  + M22 - M23 M33^-1 M32
A10 = -Ky E33^-1 E31 + M13 M33^-1 Ky
A11 = -Ky E33^-1 E32 - M13 M33^-1 Kx
A12 =  Ky E33^-1 Ky  - M11 + M13 M33^-1 M31
A13 = -Ky E33^-1 Kx  - M12 + M13 M33^-1 M32
A20 = -Kx M33^-1 Ky  - E21 + E23 E33^-1 E31
A21 =  Kx M33^-1 Kx  - E22 + E23 E33^-1 E32
A22 = -Kx M33^-1 M31 - E23 E33^-1 Ky
A23 = -Kx M33^-1 M32 + E23 E33^-1 Kx
A30 = -Ky M33^-1 Ky  + E11 - E13 E33^-1 E31
A31 =  Ky M33^-1 Kx  + E12 - E13 E33^-1 E32
A32 = -Ky M33^-1 M31 + E13 E33^-1 Ky
A33 = -Ky M33^-1 M32 - E13 E33^-1 Kx
""")

    add_heading(doc, "Appendix B Implementation traceability matrix", 1)
    add_table(doc, ["Algorithmic step", "Primary function(s)", "Verification"], [
        ["Berreman state", "berremanDeltaMatrixImpl(); berremanStateMatrix()", "Six Maxwell-equation residuals"],
        ["Scalar degenerate basis", "scalarBerremanModes()", "Analytic γ and Fresnel limits"],
        ["Periodic modes", "computePeriodicModes()", "Reduced/full and split/dense agreement"],
        ["Real/complex eig", "realEig() / eig()", "±i conjugate-pair residual and complex tests"],
        ["Layer routing", "exactUniformTensors()", "Uniform representations match UniformLayer"],
        ["Cache policy", "StackBuilder constructor/cache methods", "Static/dynamic targeted test"],
        ["Interfaces", "interfaceSmatrix()", "Compact versus dense S blocks"],
        ["Cascade", "stackToPartialSmatrix()", "Full versus projected spectra"],
        ["Power/thermal", "efficienciesFromScattering()", "Fresnel, conservation, coherent channels"],
        ["Batch execution", "runPreparedWavelengthBatch()/runCachedJobs()", "Point versus batch equality"],
        ["Field reconstruction", "solveFieldPlane()", "Interface continuity and finite planes"],
    ], widths=[3.5, 6.0, 6.1], caption="13 Traceability from manuscript algorithms to implementation and tests.")

    add_heading(doc, "Appendix C Numerical review checklist", 1)
    add_numbered(doc, [
        "Confirm exp(−iωt), +z stacking, tensor-axis convention, and magneto-optical signs.",
        "Confirm harmonic basis, zero-order index, lattice periods, and sampling anti-alias conditions.",
        "Confirm factorized-block dimensions and exact uniform/patterned routing.",
        "Check eigenvalue/vector finiteness, Av−γv residual, modal direction, and flux normalization.",
        "Check tangential-field continuity and feedback-system conditioning at every interface.",
        "For passive lossless stacks check R+T; for passive lossy stacks check finite 0≤A≤1 within tolerance.",
        "For nonreciprocal stacks test Onsager–Casimir relations rather than forcing ±θ equality.",
        "Compare point, wavelength-batch, angle-batch, polarization-batch, and thermal combined APIs.",
        "Repeat harmonic-order convergence before comparing a paper figure quantitatively.",
        "For every performance change preserve requested harmonics and compare full outputs, not only wall time.",
    ])

    return doc


def main() -> None:
    doc = build_document()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
