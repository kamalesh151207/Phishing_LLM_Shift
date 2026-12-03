"""Script 13: Convert reports/Phase_I_Report.md into formatted reports/Phase_I_Report.docx.

Primary path uses python-docx (Times New Roman 12 pt, 1.5 line spacing, heading styles,
table/figure captions, footer page numbers, and Anna University cover page).
If python-docx is unavailable, prints the Pandoc fallback command and builds a clean
standards-compliant OOXML .docx using Python's standard library zipfile module.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phishing_detector.utils import get_logger

COVER_LINES = [
    ("ROBUST PHISHING DETECTION UNDER LLM GENERATOR SHIFT AND PARAPHRASE ATTACKS: A LENGTH-CONTROLLED, FALSE-POSITIVE-FOCUSED EVALUATION", 15, True),
    ("", 12, False),
    ("A PROJECT REPORT", 14, True),
    ("PHASE I", 14, True),
    ("", 12, False),
    ("Submitted by", 12, False),
    ("PETCHIAMMAL N (25202005)", 13, True),
    ("", 12, False),
    ("in partial fulfillment for the award of the degree of", 12, False),
    ("MASTER OF ENGINEERING", 13, True),
    ("in", 12, False),
    ("BIOMETRICS AND CYBERSECURITY", 13, True),
    ("", 12, False),
    ("Department of ME-BCS", 12, True),
    ("Under the Guidance of Dr. S. Kousalyadevi", 12, False),
    ("", 12, False),
    ("RATHINAM TECHNICAL CAMPUS, COIMBATORE (AUTONOMOUS)", 12, True),
    ("ANNA UNIVERSITY: CHENNAI – 600 025", 12, True),
    ("NOVEMBER 2026", 12, True),
]


def strip_md_inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    return text.strip()


def parse_markdown_blocks(md_text: str) -> list[dict[str, object]]:
    """Parse Markdown body (after cover block) into headings, paragraphs, tables, and code blocks."""
    # Skip cover block up to first '---'
    parts = md_text.split("\n---\n", 1)
    body_text = parts[1] if len(parts) == 2 else md_text
    lines = body_text.splitlines()

    blocks: list[dict[str, object]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            blocks.append({"type": "code", "lang": lang, "text": "\n".join(code_lines)})
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            table_rows: list[list[str]] = []
            header = [strip_md_inline(c) for c in stripped.strip("|").split("|")]
            table_rows.append(header)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [strip_md_inline(c) for c in lines[i].strip().strip("|").split("|")]
                table_rows.append(row)
                i += 1
            blocks.append({"type": "table", "rows": table_rows})
            continue

        if stripped.startswith("### "):
            blocks.append({"type": "heading", "level": 3, "text": strip_md_inline(stripped[4:])})
            i += 1
            continue
        if stripped.startswith("## "):
            blocks.append({"type": "heading", "level": 2, "text": strip_md_inline(stripped[3:])})
            i += 1
            continue
        if stripped.startswith("# "):
            blocks.append({"type": "heading", "level": 1, "text": strip_md_inline(stripped[2:])})
            i += 1
            continue

        if re.match(r"^\*(Table|Figure)\s+.+\*$", stripped):
            blocks.append({"type": "caption", "text": strip_md_inline(stripped)})
            i += 1
            continue

        if stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
            blocks.append({"type": "list_item", "text": strip_md_inline(stripped)})
            i += 1
            continue

        para_lines = [stripped]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "```", "- ", "---"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
            and not re.match(r"^\*(Table|Figure)\s+.+\*$", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        blocks.append({"type": "paragraph", "text": strip_md_inline(" ".join(para_lines))})

    return blocks


def build_with_python_docx(blocks: list[dict[str, object]], out_path: Path) -> None:
    import docx  # type: ignore
    from docx.enum.text import WD_ALIGN_PARAGRAPH  # type: ignore
    from docx.oxml import OxmlElement, parse_xml  # type: ignore
    from docx.oxml.ns import nsdecls, qn  # type: ignore
    from docx.shared import Inches, Pt  # type: ignore

    doc = docx.Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)
        section.different_first_page_header_footer = True

        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = fp.add_run()
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
        instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
        fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_end)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5

    for level, size in [(1, 14), (2, 13), (3, 12)]:
        h_style = doc.styles[f"Heading {level}"]
        h_style.font.name = "Times New Roman"
        h_style.font.size = Pt(size)
        h_style.font.bold = True

    # Cover Page
    for text, size, bold in COVER_LINES:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.5
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
    doc.add_page_break()

    for blk in blocks:
        btype = blk["type"]
        if btype == "heading":
            doc.add_heading(str(blk["text"]), level=int(blk["level"]))
        elif btype == "caption":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(blk["text"]))
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.italic = True
        elif btype == "code":
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(blk["text"]))
            r.font.name = "Courier New"
            r.font.size = Pt(9)
        elif btype == "table":
            rows = blk["rows"]
            tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    cell = tbl.cell(r_idx, c_idx)
                    p = cell.paragraphs[0]
                    p.paragraph_format.line_spacing = 1.15
                    run = p.add_run(val)
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)
                    if r_idx == 0:
                        run.bold = True
                        shading = OxmlElement("w:shd")
                        shading.set(qn("w:fill"), "E6ECF5")
                        cell._tc.get_or_add_tcPr().append(shading)
        else:
            p = doc.add_paragraph(str(blk["text"]))
            p.paragraph_format.line_spacing = 1.5

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


def build_stdlib_ooxml_fallback(blocks: list[dict[str, object]], out_path: Path) -> None:
    """Create a valid minimal OOXML .docx using only Python stdlib when python-docx is absent."""

    def p_xml(text: str, sz_half_pt: int = 24, bold: bool = False, italic: bool = False, center: bool = False, line_spacing: int = 360, font: str = "Times New Roman", page_break_before: bool = False) -> str:
        jc = '<w:jc w:val="center"/>' if center else ""
        pb = "<w:pageBreakBefore/>" if page_break_before else ""
        b_tag = "<w:b/>" if bold else ""
        i_tag = "<w:i/>" if italic else ""
        return (
            f'<w:p><w:pPr>{pb}{jc}<w:spacing w:line="{line_spacing}" w:lineRule="auto" w:after="120"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="{font}" w:hAnsi="{font}"/>{b_tag}{i_tag}<w:sz w:val="{sz_half_pt}"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        )

    body_parts: list[str] = []
    for text, size, bold in COVER_LINES:
        body_parts.append(p_xml(text, sz_half_pt=size * 2, bold=bold, center=True, line_spacing=360))

    first_after_cover = True
    for blk in blocks:
        btype = blk["type"]
        pb = first_after_cover
        first_after_cover = False
        if btype == "heading":
            lvl = int(blk["level"])
            sz = 28 if lvl == 1 else (26 if lvl == 2 else 24)
            body_parts.append(p_xml(str(blk["text"]), sz_half_pt=sz, bold=True, page_break_before=pb))
        elif btype == "caption":
            body_parts.append(p_xml(str(blk["text"]), sz_half_pt=22, italic=True, center=True, page_break_before=pb))
        elif btype == "code":
            for ln in str(blk["text"]).splitlines():
                body_parts.append(p_xml(ln, sz_half_pt=18, line_spacing=240, font="Courier New", page_break_before=pb))
                pb = False
        elif btype == "table":
            rows = blk["rows"]
            tr_xml = []
            for r_idx, row in enumerate(rows):
                tc_xml = []
                for val in row:
                    bold_cell = r_idx == 0
                    shd = '<w:shd w:val="clear" w:color="auto" w:fill="E6ECF5"/>' if bold_cell else ""
                    b_tag = "<w:b/>" if bold_cell else ""
                    tc_xml.append(
                        f"<w:tc><w:tcPr>{shd}</w:tcPr>"
                        f'<w:p><w:pPr><w:spacing w:line="260" w:lineRule="auto" w:after="40"/></w:pPr>'
                        f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>{b_tag}<w:sz w:val="20"/></w:rPr>'
                        f'<w:t xml:space="preserve">{escape(val)}</w:t></w:r></w:p></w:tc>'
                    )
                tr_xml.append("<w:tr>" + "".join(tc_xml) + "</w:tr>")
            tbl_borders = (
                "<w:tblBorders>"
                '<w:top w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                '<w:left w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                '<w:right w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
                '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
                "</w:tblBorders>"
            )
            body_parts.append(f'<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/>{tbl_borders}</w:tblPr>{"".join(tr_xml)}</w:tbl>')
        else:
            body_parts.append(p_xml(str(blk["text"]), sz_half_pt=24, page_break_before=pb))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(body_parts)}'
        '<w:sectPr><w:footerReference w:type="default" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="rId1"/>'
        '<w:titlePg/>'
        '<w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1800"/></w:sectPr>'
        "</w:body></w:document>"
    )

    footer_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/></w:rPr>'
        '<w:fldChar w:fldCharType="begin"/></w:r>'
        '<w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        "</w:p></w:ftr>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        "</Types>"
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )

    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
        "</Relationships>"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/footer1.xml", footer_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase_I_Report.docx from Phase_I_Report.md.")
    parser.add_argument("--input", default="reports/Phase_I_Report.md")
    parser.add_argument("--output", default="reports/Phase_I_Report.docx")
    args = parser.parse_args()

    logger = get_logger("13_build_docx", "reports/logs/13_build_docx_report.log")
    in_path = REPO_ROOT / args.input
    out_path = REPO_ROOT / args.output

    if not in_path.exists():
        logger.error("Input Markdown report not found: %s", in_path)
        sys.exit(1)

    blocks = parse_markdown_blocks(in_path.read_text(encoding="utf-8"))

    try:
        import docx  # noqa: F401
        build_with_python_docx(blocks, out_path)
        logger.info("Built %s using python-docx.", out_path)
    except ImportError:
        logger.warning(
            "python-docx is not installed. Pandoc fallback command:\n"
            "  pandoc %s -o %s --toc --number-sections",
            args.input,
            args.output,
        )
        build_stdlib_ooxml_fallback(blocks, out_path)
        logger.info("Built %s using stdlib OOXML fallback.", out_path)


if __name__ == "__main__":
    main()
