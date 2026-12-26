"""
EPU Master's Thesis / Seminar Report Formatting Engine (python-docx).

Strictly enforces Electric Power University (Trường Đại học Điện lực - EPU)
Master's formatting specifications:
- Paper: A4 (21.0 x 29.7 cm)
- Margins: Left 3.5 cm, Right 2.0 cm, Top 3.0 cm, Bottom 2.5 cm
- Font: Times New Roman (Unicode), 13pt body, line spacing 1.5
- Text color: PURE BLACK (#000000) across ALL elements (headings, text, tables, captions, footers)
- Alignment: JUSTIFY for all body paragraphs, bullet lists, and references
- Tables: ZERO background color/shading (pure white), thin black borders, caption ABOVE table
- Figures: ZERO in-image titles, centered image, italic black caption BELOW figure
- Section numbering: Cover (unnumbered, double black border) -> Front matter (Roman i, ii...) -> Body (Arabic 1, 2...)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import docx
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

BLACK = RGBColor(0, 0, 0)


def _set_run_font(run, size_pt: float = 13, bold: bool = False, italic: bool = False, font_name: str = "Times New Roman"):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = BLACK
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:cs"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)


def configure_epu_document() -> docx.Document:
    """Create and configure a fresh EPU Master's standard Document."""
    doc = docx.Document()

    # Enable auto-update of fields (TOC) when opened in Word
    settings = doc.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)

    # Configure base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = BLACK
    rPr = normal.element.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")
    rPr.insert(0, rFonts)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(3)
    normal.paragraph_format.space_after = Pt(6)

    # Configure Heading 1, 2, 3 styles (strictly Times New Roman, BLACK!)
    heading_specs = [
        ("Heading 1", 15, True, False, WD_ALIGN_PARAGRAPH.CENTER, 12, 12),
        ("Heading 2", 14, True, False, WD_ALIGN_PARAGRAPH.LEFT, 10, 6),
        ("Heading 3", 13, True, False, WD_ALIGN_PARAGRAPH.LEFT, 6, 4),
    ]
    for name, sz, bld, itl, align, sb, sa in heading_specs:
        st = doc.styles[name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = bld
        st.font.italic = itl
        st.font.color.rgb = BLACK
        srPr = st.element.get_or_add_rPr()
        srFonts = srPr.find(qn("w:rFonts"))
        if srFonts is None:
            srFonts = OxmlElement("w:rFonts")
            srPr.insert(0, srFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            srFonts.set(qn(attr), "Times New Roman")
        st.paragraph_format.alignment = align
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.line_spacing = 1.35
        st.paragraph_format.keep_with_next = True

    apply_epu_margins(doc.sections[0])
    return doc


def apply_epu_margins(section) -> None:
    """Apply A4 paper size and EPU Master's margins (L:3.5, R:2.0, T:3.0, B:2.5 cm)."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.5)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(2.5)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)


def set_cover_page_border(section) -> None:
    """Add formal black double border around cover pages (EPU thesis cover style)."""
    sectPr = section._sectPr
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    for edge in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "double")
        b.set(qn("w:sz"), "12")
        b.set(qn("w:space"), "24")
        b.set(qn("w:color"), "000000")
        pgBorders.append(b)
    sectPr.append(pgBorders)


def remove_page_borders(section) -> None:
    sectPr = section._sectPr
    for existing in sectPr.findall(qn("w:pgBorders")):
        sectPr.remove(existing)
    # Explicitly clear borders on subsequent sections
    pgBorders = OxmlElement("w:pgBorders")
    for edge in ("top", "left", "bottom", "right"):
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "none")
        pgBorders.append(b)
    sectPr.append(pgBorders)


def set_section_page_numbering(section, fmt: str = "decimal", start_at: Optional[int] = 1) -> None:
    """
    Configure centered black Times New Roman 12pt page numbers in footer.
    fmt: 'lowerRoman' (i, ii, iii) or 'decimal' (1, 2, 3).
    """
    section.footer.is_linked_to_previous = False
    section.header.is_linked_to_previous = False
    # Clear existing footer paragraphs
    footer = section.footer
    p = footer.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    run = p.add_run()
    _set_run_font(run, size_pt=12, bold=False)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)

    sectPr = section._sectPr
    for existing in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(existing)
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), fmt)
    if start_at is not None:
        pgNumType.set(qn("w:start"), str(start_at))
    sectPr.append(pgNumType)


def add_new_section(doc: docx.Document, page_num_fmt: Optional[str] = None, start_at: Optional[int] = 1):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    apply_epu_margins(sec)
    remove_page_borders(sec)
    if page_num_fmt:
        set_section_page_numbering(sec, fmt=page_num_fmt, start_at=start_at)
    return sec


# ---------------------------------------------------------------------------
# Paragraph, Heading, Bullet, Equation, Code Helpers
# ---------------------------------------------------------------------------

def add_chapter(doc: docx.Document, chapter_label: str, title: str, page_break: bool = True):
    """Add EPU Chapter Heading (Heading 1, uppercase, centered, bold, black)."""
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_with_next = True
    full_text = f"{chapter_label}. \n{title.upper()}" if chapter_label else title.upper()
    r = p.add_run(full_text)
    _set_run_font(r, size_pt=15, bold=True)
    return p


def add_h2(doc: docx.Document, text: str):
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size_pt=14, bold=True)
    return p


def add_h3(doc: docx.Document, text: str):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size_pt=13, bold=True)
    return p


def add_body(doc: docx.Document, text: str, bold_prefix: Optional[str] = None, indent: bool = True, italic: bool = False):
    """Add justified 13pt Times New Roman pure-black body paragraph."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Cm(1.25) if indent else Cm(0)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _set_run_font(rb, size_pt=13, bold=True, italic=italic)
    r = p.add_run(text)
    _set_run_font(r, size_pt=13, bold=False, italic=italic)
    return p


def add_bullet(doc: docx.Document, text: str, bold_prefix: Optional[str] = None):
    """Add justified bullet item (black dash/bullet, hanging indent, 13pt Times New Roman)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Cm(1.5)
    p.paragraph_format.first_line_indent = Cm(-0.45)
    r0 = p.add_run("–  ")
    _set_run_font(r0, size_pt=13, bold=False)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _set_run_font(rb, size_pt=13, bold=True)
    r = p.add_run(text)
    _set_run_font(r, size_pt=13, bold=False)
    return p


def _add_formatted_math_runs(paragraph, text: str, size_pt: float = 12.5, italic: bool = True, bold: bool = False):
    """Parse simple _{...} / _x and ^{...} / ^x tokens into real Word subscripts & superscripts."""
    import re
    pattern = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\}|_[A-Za-z0-9φθμρσβτ]+|\^[A-Za-z0-9*T−\-]+)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos : m.start()])
            _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
        tok = m.group(0)
        is_sub = tok.startswith("_")
        inner = tok[2:-1] if tok[1] == "{" else tok[1:]
        r = paragraph.add_run(inner)
        _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
        if is_sub:
            r.font.subscript = True
        else:
            r.font.superscript = True
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)


def add_equation(doc: docx.Document, formula_text: str, eq_num: str):
    """Add centered mathematical equation with right-aligned equation number (borderless, uncolored)."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders_none(tbl)

    widths = [Cm(13.5), Cm(2.0)]
    row = tbl.rows[0]
    _prevent_row_split(row)
    for idx, cell in enumerate(row.cells):
        cell.width = widths[idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_no_shading(cell)
        _set_cell_margins(cell, top=40, bottom=40, left=40, right=40)

    p0 = row.cells[0].paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    p0.paragraph_format.line_spacing = 1.25
    _add_formatted_math_runs(p0, formula_text, size_pt=12.5, italic=True, bold=False)

    p1 = row.cells[1].paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    r1 = p1.add_run(f"({eq_num})")
    _set_run_font(r1, size_pt=12.5, bold=False)


def add_algorithm_box(doc: docx.Document, title: str, lines: List[str]):
    """Add formal uncolored academic algorithm pseudocode box (top/bottom black rules only)."""
    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Outer top & bottom black borders only, no vertical borders, zero shading!
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    # Title row
    r0 = tbl.rows[0]
    _prevent_row_split(r0)
    c0 = r0.cells[0]
    c0.width = Cm(15.5)
    _set_cell_no_shading(c0)
    _set_cell_margins(c0, top=70, bottom=70, left=100, right=100)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p0.paragraph_format.space_before = Pt(2)
    p0.paragraph_format.space_after = Pt(2)
    p0.paragraph_format.keep_with_next = True
    run0 = p0.add_run(title)
    _set_run_font(run0, size_pt=12.5, bold=True)

    # Steps row
    r1 = tbl.rows[1]
    c1 = r1.cells[0]
    c1.width = Cm(15.5)
    _set_cell_no_shading(c1)
    _set_cell_margins(c1, top=80, bottom=80, left=120, right=100)
    for idx, line in enumerate(lines):
        p = c1.paragraphs[0] if idx == 0 else c1.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(line)
        _set_run_font(run, size_pt=11.5, bold=False)

    # Small spacer after algorithm box
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_code_block(doc: docx.Document, caption: str, code_lines: List[str]):
    """Add clean uncolored black-bordered monospace code listing for Appendices."""
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.space_before = Pt(6)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    _set_run_font(rc, size_pt=12, bold=True)

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders_black(tbl, inner_sz="4", outer_sz="6")
    cell = tbl.rows[0].cells[0]
    cell.width = Cm(15.5)
    _set_cell_no_shading(cell)
    _set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
    for idx, ln in enumerate(code_lines):
        p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(ln)
        _set_run_font(r, size_pt=9.5, bold=False, font_name="Consolas")

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


# ---------------------------------------------------------------------------
# Tables (STRICTLY ZERO SHADING / NO COLOR FILL, BLACK BORDERS, CAPTION ABOVE)
# ---------------------------------------------------------------------------

def _set_cell_no_shading(cell) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for shd in tcPr.findall(qn("w:shd")):
        tcPr.remove(shd)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="FFFFFF"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders_black(tbl, inner_sz: str = "4", outer_sz: str = "8") -> None:
    tblPr = tbl._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{outer_sz}" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="{outer_sz}" w:space="0" w:color="000000"/>'
        f'<w:left w:val="single" w:sz="{inner_sz}" w:space="0" w:color="000000"/>'
        f'<w:right w:val="single" w:sz="{inner_sz}" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="{inner_sz}" w:space="0" w:color="000000"/>'
        f'<w:insideV w:val="single" w:sz="{inner_sz}" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_table_borders_none(tbl) -> None:
    tblPr = tbl._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _prevent_row_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _mark_header_row(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_epu_table(
    doc: docx.Document,
    caption: str,
    headers: List[str],
    rows_data: List[List[str]],
    col_widths_cm: Optional[List[float]] = None,
    col_aligns: Optional[List[WD_ALIGN_PARAGRAPH]] = None,
    font_size: float = 11.0,
):
    """
    Insert an EPU Master's standard table:
    - Caption ABOVE table, centered, bold, black.
    - ZERO background shading (pure white cells).
    - Thin black grid borders, bold black header row, repeated header on page break.
    """
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.keep_with_next = True
    r_cap = p_cap.add_run(caption)
    _set_run_font(r_cap, size_pt=12, bold=True)

    n_cols = len(headers)
    tbl = doc.add_table(rows=1 + len(rows_data), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders_black(tbl, inner_sz="4", outer_sz="8")

    if col_widths_cm is None:
        w = 15.5 / n_cols
        col_widths_cm = [w] * n_cols
    if col_aligns is None:
        col_aligns = [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * (n_cols - 1)

    # Header row
    hdr_row = tbl.rows[0]
    _mark_header_row(hdr_row)
    _prevent_row_split(hdr_row)
    for j, text in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.width = Cm(col_widths_cm[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_no_shading(cell)
        _set_cell_margins(cell, top=65, bottom=65, left=75, right=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(text)
        _set_run_font(r, size_pt=font_size, bold=True)

    # Data rows
    for i, rdata in enumerate(rows_data):
        row = tbl.rows[i + 1]
        _prevent_row_split(row)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Cm(col_widths_cm[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_no_shading(cell)
            _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            p = cell.paragraphs[0]
            p.alignment = col_aligns[j]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            _set_run_font(r, size_pt=font_size, bold=False)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return tbl


# ---------------------------------------------------------------------------
# Figures (NO IN-IMAGE TITLE; CAPTION BELOW IMAGE, ITALIC, CENTERED, BLACK)
# ---------------------------------------------------------------------------

def add_epu_figure(doc: docx.Document, img_path: Path, caption: str, width_cm: float = 14.8):
    """Insert figure centered with caption strictly BELOW image in italic black Times New Roman."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.line_spacing = 1.25
    # Bold "Hình X.Y." prefix + italic description (standard Vietnamese Master's convention), pure black
    if ". " in caption:
        prefix, rest = caption.split(". ", 1)
        r1 = p_cap.add_run(prefix + ". ")
        _set_run_font(r1, size_pt=12, bold=True, italic=True)
        r2 = p_cap.add_run(rest)
        _set_run_font(r2, size_pt=12, bold=False, italic=True)
    else:
        r = p_cap.add_run(caption)
        _set_run_font(r, size_pt=12, bold=False, italic=True)


def add_toc_field(doc: docx.Document) -> None:
    """Insert a genuine Word Table of Contents field (auto-populated via Word COM)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run()
    _set_run_font(run, size_pt=13, bold=False)
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)
