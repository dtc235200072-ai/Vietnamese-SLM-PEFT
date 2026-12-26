"""Hậu xử lý định dạng tệp Word (.docx) do Pandoc xuất ra theo chuẩn trình bày đồ án đại học Việt Nam.

Chỉ dùng thư viện chuẩn Python (zipfile, xml.etree.ElementTree), không cài thêm gói ngoài.
Định dạng áp dụng:
- Khổ giấy A4 (210 × 297 mm), lề Trái 3,5 cm, Phải 2,0 cm, Trên 2,5 cm, Dưới 2,5 cm.
- Phông chữ Times New Roman 13 pt cho văn bản, 10 pt cho bảng biểu (tự giãn 100% khung in, kẻ viền
  đầy đủ, tô nền tiêu đề xám nhạt, lặp tiêu đề qua trang, không tách đôi dòng), 9,5 pt Consolas cho mã.
- Giãn dòng 1,3, căn đều hai bên cho đoạn văn thân bài, căn giữa cho trang bìa, hình ảnh và chú thích.
- Ngắt trang trước mỗi Heading 1 (các phần mở đầu, Chương 1..5, Tài liệu tham khảo, Phụ lục).
- Chèn số trang căn giữa dưới chân trang và bật cờ updateFields để Word tự cập nhật Mục lục khi mở.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET
import zipfile

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
XML_NS = "http://www.w3.org/XML/1998/namespace"

ET.register_namespace("w", W_NS)
ET.register_namespace("r", R_NS)


def w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _ensure_child(parent: ET.Element, tag: str, *, insert_first: bool = False) -> ET.Element:
    child = parent.find(w(tag))
    if child is None:
        child = ET.Element(w(tag))
        if insert_first:
            parent.insert(0, child)
        else:
            parent.append(child)
    return child


def _set_fonts(rpr: ET.Element, font_name: str, half_pts: int | None = None, *, bold: bool | None = None, italic: bool | None = None, color: str | None = None) -> None:
    rfonts = _ensure_child(rpr, "rFonts")
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set(w(attr), font_name)
    if half_pts is not None:
        sz = _ensure_child(rpr, "sz")
        sz.set(w("val"), str(half_pts))
        szcs = _ensure_child(rpr, "szCs")
        szcs.set(w("val"), str(half_pts))
    if bold is True:
        _ensure_child(rpr, "b")
    elif bold is False:
        b = rpr.find(w("b"))
        if b is not None:
            rpr.remove(b)
    if italic is True:
        _ensure_child(rpr, "i")
    if color is not None:
        c = _ensure_child(rpr, "color")
        c.set(w("val"), color)


def _format_styles_xml(styles_bytes: bytes) -> bytes:
    root = ET.fromstring(styles_bytes)

    # Mặc định tài liệu: Times New Roman 13 pt (26 half-points), giãn dòng 1,3 (312/240)
    doc_defaults = _ensure_child(root, "docDefaults", insert_first=True)
    rpr_def = _ensure_child(_ensure_child(doc_defaults, "rPrDefault"), "rPr")
    _set_fonts(rpr_def, "Times New Roman", 26, color="111827")
    ppr_def = _ensure_child(_ensure_child(doc_defaults, "pPrDefault"), "pPr")
    sp = _ensure_child(ppr_def, "spacing")
    sp.set(w("line"), "312")
    sp.set(w("lineRule"), "auto")
    sp.set(w("after"), "120")
    sp.set(w("before"), "0")

    style_specs: dict[str, dict[str, object]] = {
        "Normal": {"font": "Times New Roman", "sz": 26, "jc": "both", "after": "120", "before": "0"},
        "BodyText": {"font": "Times New Roman", "sz": 26, "jc": "both", "after": "120", "before": "0"},
        "FirstParagraph": {"font": "Times New Roman", "sz": 26, "jc": "both", "after": "120", "before": "0"},
        "Compact": {"font": "Times New Roman", "sz": 26, "jc": "both", "after": "80", "before": "0"},
        "Heading1": {
            "font": "Times New Roman", "sz": 30, "bold": True, "color": "0F172A",
            "jc": "center", "before": "0", "after": "240", "page_break": True,
        },
        "Heading2": {
            "font": "Times New Roman", "sz": 26, "bold": True, "color": "0F172A",
            "jc": "left", "before": "200", "after": "120",
        },
        "Heading3": {
            "font": "Times New Roman", "sz": 26, "bold": True, "italic": True, "color": "1E293B",
            "jc": "left", "before": "160", "after": "100",
        },
        "TOCHeading": {
            "font": "Times New Roman", "sz": 30, "bold": True, "color": "0F172A",
            "jc": "center", "before": "0", "after": "200", "page_break": True,
        },
        "ImageCaption": {
            "font": "Times New Roman", "sz": 22, "italic": True, "color": "334155",
            "jc": "center", "before": "60", "after": "180",
        },
        "CaptionedFigure": {
            "font": "Times New Roman", "sz": 24, "jc": "center", "before": "140", "after": "40",
        },
        "SourceCode": {"font": "Consolas", "sz": 19, "jc": "left", "before": "80", "after": "80"},
        "VerbatimChar": {"font": "Consolas", "sz": 20},
    }

    for st in root.findall(w("style")):
        sid = st.get(w("styleId"), "")
        rpr = _ensure_child(st, "rPr")
        if sid in style_specs:
            spec = style_specs[sid]
            _set_fonts(
                rpr,
                str(spec["font"]),
                int(spec["sz"]) if "sz" in spec else None,
                bold=spec.get("bold"),  # type: ignore[arg-type]
                italic=spec.get("italic"),  # type: ignore[arg-type]
                color=spec.get("color"),  # type: ignore[arg-type]
            )
            if st.get(w("type")) == "paragraph":
                ppr = _ensure_child(st, "pPr")
                if "jc" in spec:
                    _ensure_child(ppr, "jc").set(w("val"), str(spec["jc"]))
                if "before" in spec or "after" in spec:
                    sp2 = _ensure_child(ppr, "spacing")
                    if "before" in spec:
                        sp2.set(w("before"), str(spec["before"]))
                    if "after" in spec:
                        sp2.set(w("after"), str(spec["after"]))
                    sp2.set(w("line"), "312")
                    sp2.set(w("lineRule"), "auto")
                if spec.get("page_break"):
                    _ensure_child(ppr, "pageBreakBefore")
        elif sid.startswith("TOC"):
            _set_fonts(rpr, "Times New Roman", 24)
        else:
            # Đảm bảo không còn phông Calibri/Cambria lạc nhịp trong các style phụ.
            rfonts = rpr.find(w("rFonts"))
            if rfonts is not None:
                cur = rfonts.get(w("ascii"), "")
                if cur and "Consolas" not in cur and "Courier" not in cur:
                    _set_fonts(rpr, "Times New Roman")

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _style_table(tbl: ET.Element, *, is_cover_table: bool = False) -> None:
    tbl_pr = _ensure_child(tbl, "tblPr", insert_first=True)

    # Giãn đều 100% bề rộng khung in (A4 trừ lề trái 3,5 cm và phải 2,0 cm = 15,5 cm).
    tbl_w = _ensure_child(tbl_pr, "tblW")
    tbl_w.set(w("w"), "5000")
    tbl_w.set(w("type"), "pct")

    jc = _ensure_child(tbl_pr, "jc")
    jc.set(w("val"), "center")

    borders = tbl_pr.find(w("tblBorders"))
    if borders is not None:
        tbl_pr.remove(borders)
    borders = ET.SubElement(tbl_pr, w("tblBorders"))
    border_val = "none" if is_cover_table else "single"
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = ET.SubElement(borders, w(side))
        b.set(w("val"), border_val)
        if not is_cover_table:
            b.set(w("sz"), "4")
            b.set(w("space"), "0")
            b.set(w("color"), "64748B")

    cell_mar = tbl_pr.find(w("tblCellMar"))
    if cell_mar is not None:
        tbl_pr.remove(cell_mar)
    cell_mar = ET.SubElement(tbl_pr, w("tblCellMar"))
    for side, val in (("top", "70"), ("bottom", "70"), ("left", "100"), ("right", "100")):
        m = ET.SubElement(cell_mar, w(side))
        m.set(w("w"), val)
        m.set(w("type"), "dxa")

    rows = tbl.findall(w("tr"))
    for row_idx, tr in enumerate(rows):
        tr_pr = _ensure_child(tr, "trPr", insert_first=True)
        _ensure_child(tr_pr, "cantSplit")
        is_header = (row_idx == 0 and not is_cover_table)
        if is_header:
            _ensure_child(tr_pr, "tblHeader")

        for tc in tr.findall(w("tc")):
            tc_pr = _ensure_child(tc, "tcPr", insert_first=True)
            v_align = _ensure_child(tc_pr, "vAlign")
            v_align.set(w("val"), "center")
            if is_header:
                shd = _ensure_child(tc_pr, "shd")
                shd.set(w("val"), "clear")
                shd.set(w("color"), "auto")
                shd.set(w("fill"), "E2E8F0")
            elif not is_cover_table and row_idx % 2 == 0:
                shd = _ensure_child(tc_pr, "shd")
                shd.set(w("val"), "clear")
                shd.set(w("color"), "auto")
                shd.set(w("fill"), "F8FAFC")

            for p in tc.findall(w("p")):
                ppr = _ensure_child(p, "pPr", insert_first=True)
                sp = _ensure_child(ppr, "spacing")
                sp.set(w("before"), "20")
                sp.set(w("after"), "20")
                sp.set(w("line"), "260")
                sp.set(w("lineRule"), "auto")
                for run in p.findall(w("r")):
                    rpr = _ensure_child(run, "rPr", insert_first=True)
                    _set_fonts(
                        rpr,
                        "Times New Roman",
                        24 if is_cover_table else 20,  # 12 pt trang bìa, 10 pt bảng dữ liệu
                        bold=True if is_header else None,
                    )


def _format_document_xml(doc_bytes: bytes, footer_rel_id: str) -> bytes:
    root = ET.fromstring(doc_bytes)
    body = root.find(w("body"))
    if body is None:
        return doc_bytes

    # Tách khối Mục lục tự động (w:sdt sinh bởi pandoc --toc ở đầu tài liệu) để đặt lại sau TÓM TẮT.
    toc_sdts: list[ET.Element] = []
    for child in list(body):
        if child.tag == w("sdt") and child.find(f".//{w('docPartGallery')}[@{w('val')}='Table of Contents']") is not None:
            body.remove(child)
            toc_sdts.append(child)

    in_cover = True
    insert_toc_before: ET.Element | None = None
    for child in list(body):
        tag = child.tag
        if tag == w("p"):
            ppr = child.find(w("pPr"))
            pstyle = ppr.find(w("pStyle")) if ppr is not None else None
            sid = pstyle.get(w("val"), "") if pstyle is not None else ""
            text = "".join(child.itertext()).strip()

            if sid in ("Heading1", "TOCHeading"):
                in_cover = False
                if text.upper().startswith("DANH MỤC CHỮ VIẾT TẮT"):
                    insert_toc_before = child
                continue

            if in_cover:
                ppr = _ensure_child(child, "pPr", insert_first=True)
                _ensure_child(ppr, "jc").set(w("val"), "center")
                sp = _ensure_child(ppr, "spacing")
                sp.set(w("before"), "120")
                sp.set(w("after"), "160")
                sp.set(w("line"), "312")
                sp.set(w("lineRule"), "auto")
                if "TỐI ƯU THÍCH NGHI" in text:
                    for run in child.findall(w("r")):
                        _set_fonts(_ensure_child(run, "rPr", insert_first=True), "Times New Roman", 34, bold=True, color="0F172A")
                elif "BÁO CÁO ĐỒ ÁN" in text:
                    for run in child.findall(w("r")):
                        _set_fonts(_ensure_child(run, "rPr", insert_first=True), "Times New Roman", 30, bold=True, color="0F172A")
            else:
                # Căn giữa đoạn chứa hình ảnh (w:drawing) và giữ dính liền chú thích.
                if child.find(f".//{w('drawing')}") is not None:
                    ppr = _ensure_child(child, "pPr", insert_first=True)
                    _ensure_child(ppr, "jc").set(w("val"), "center")
                    _ensure_child(ppr, "keepNext")
                # Giữ tiêu đề bảng (bắt đầu bằng "Bảng ") đi liền với bảng bên dưới.
                if text.startswith("Bảng "):
                    ppr = _ensure_child(child, "pPr", insert_first=True)
                    _ensure_child(ppr, "keepNext")
                    _ensure_child(ppr, "jc").set(w("val"), "left")
        elif tag == w("tbl"):
            _style_table(child, is_cover_table=in_cover)

    # Chèn Mục lục tự động vào đúng vị trí: sau TÓM TẮT, ngay trước DANH MỤC CHỮ VIẾT TẮT.
    if toc_sdts:
        if insert_toc_before is not None:
            idx = list(body).index(insert_toc_before)
            for offset, sdt in enumerate(toc_sdts):
                body.insert(idx + offset, sdt)
        else:
            for offset, sdt in enumerate(toc_sdts):
                body.insert(offset, sdt)

    # Cấu hình trang A4 & lề chuẩn đồ án đại học Việt Nam (Trái 3,5 cm, Phải 2,0 cm, Trên/Dưới 2,5 cm).
    # 1 cm ≈ 567 twips: 3,5 cm = 1984; 2,0 cm = 1134; 2,5 cm = 1417; A4 = 11906 × 16838 twips.
    sect_pr = _ensure_child(body, "sectPr")
    pg_sz = _ensure_child(sect_pr, "pgSz")
    pg_sz.set(w("w"), "11906")
    pg_sz.set(w("h"), "16838")

    pg_mar = _ensure_child(sect_pr, "pgMar")
    pg_mar.set(w("top"), "1417")
    pg_mar.set(w("bottom"), "1417")
    pg_mar.set(w("left"), "1984")
    pg_mar.set(w("right"), "1134")
    pg_mar.set(w("header"), "708")
    pg_mar.set(w("footer"), "708")
    pg_mar.set(w("gutter"), "0")

    # Ẩn số trang ở trang bìa (different first page) và hiện số trang ở chân trang còn lại.
    _ensure_child(sect_pr, "titlePg")
    for old_f in list(sect_pr.findall(w("footerReference"))):
        sect_pr.remove(old_f)
    fref = ET.Element(w("footerReference"))
    fref.set(w("type"), "default")
    fref.set(f"{{{R_NS}}}id", footer_rel_id)
    sect_pr.insert(0, fref)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _build_footer_xml() -> bytes:
    xml = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:ftr xmlns:w="{W_NS}">'
        f'  <w:p>'
        f'    <w:pPr><w:jc w:val="center"/></w:pPr>'
        f'    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/><w:color w:val="475569"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
        f'    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/><w:color w:val="475569"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        f'    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/><w:color w:val="475569"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
        f'    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/><w:color w:val="475569"/></w:rPr><w:t>1</w:t></w:r>'
        f'    <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/><w:color w:val="475569"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
        f'  </w:p>'
        f'</w:ftr>'
    )
    return xml.encode("utf-8")


def _enable_update_fields(settings_bytes: bytes) -> bytes:
    root = ET.fromstring(settings_bytes)
    uf = root.find(w("updateFields"))
    if uf is None:
        uf = ET.SubElement(root, w("updateFields"))
    uf.set(w("val"), "true")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _add_footer_relationship(rels_bytes: bytes) -> tuple[bytes, str]:
    ET.register_namespace("", REL_NS)
    root = ET.fromstring(rels_bytes)
    footer_type = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer"
    for rel in root:
        if rel.get("Type") == footer_type and rel.get("Target") == "footer1.xml":
            return ET.tostring(root, encoding="utf-8", xml_declaration=True), str(rel.get("Id"))
    existing = {rel.get("Id", "") for rel in root}
    idx = 900
    while f"rId{idx}" in existing:
        idx += 1
    new_id = f"rId{idx}"
    el = ET.SubElement(root, f"{{{REL_NS}}}Relationship")
    el.set("Id", new_id)
    el.set("Type", footer_type)
    el.set("Target", "footer1.xml")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True), new_id


def _add_footer_content_type(ct_bytes: bytes) -> bytes:
    ET.register_namespace("", CT_NS)
    root = ET.fromstring(ct_bytes)
    for ov in root:
        if ov.get("PartName") == "/word/footer1.xml":
            return ET.tostring(root, encoding="utf-8", xml_declaration=True)
    el = ET.SubElement(root, f"{{{CT_NS}}}Override")
    el.set("PartName", "/word/footer1.xml")
    el.set("ContentType", "application/vnd.openxmlformats-officedocument.wordprocessingml.document.footer+xml")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def format_docx(docx_path: Path) -> None:
    if not docx_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp Word: {docx_path}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "formatted.docx"
        with zipfile.ZipFile(docx_path, "r") as zin:
            names = zin.namelist()
            rels_bytes, footer_rid = _add_footer_relationship(zin.read("word/_rels/document.xml.rels"))
            ct_bytes = _add_footer_content_type(zin.read("[Content_Types].xml"))
            styles_bytes = _format_styles_xml(zin.read("word/styles.xml"))
            doc_bytes = _format_document_xml(zin.read("word/document.xml"), footer_rid)
            settings_bytes = _enable_update_fields(zin.read("word/settings.xml"))
            footer_bytes = _build_footer_xml()

            replacements = {
                "word/_rels/document.xml.rels": rels_bytes,
                "[Content_Types].xml": ct_bytes,
                "word/styles.xml": styles_bytes,
                "word/document.xml": doc_bytes,
                "word/settings.xml": settings_bytes,
            }

            with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for item in zin.infolist():
                    if item.filename == "word/footer1.xml":
                        continue
                    data = replacements.get(item.filename, zin.read(item.filename))
                    zout.writestr(item, data)
                zout.writestr("word/footer1.xml", footer_bytes)

        shutil.copyfile(out_path, docx_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docx", type=Path, help="Đường dẫn tệp .docx cần định dạng chuẩn đồ án.")
    args = parser.parse_args()
    format_docx(args.docx)
    print(f"OK: Đã chuẩn hóa định dạng Word tại {args.docx} ({args.docx.stat().st_size:,} byte).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
