"""Convert docs/PROPOSAL.md into a formatted PDF (simple markdown subset)."""
import re, sys
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                ListFlowable, ListItem, HRFlowable, KeepTogether)

src, out = sys.argv[1], sys.argv[2]
F = "C:/Windows/Fonts/"
for name, f in [("Cal", "calibri.ttf"), ("Cal-B", "calibrib.ttf"), ("Cal-I", "calibrii.ttf"), ("Cal-BI", "calibriz.ttf")]:
    pdfmetrics.registerFont(TTFont(name, F + f))
addMapping("Cal", 0, 0, "Cal"); addMapping("Cal", 1, 0, "Cal-B"); addMapping("Cal", 0, 1, "Cal-I"); addMapping("Cal", 1, 1, "Cal-BI")

INK, MUTED, ACCENT, RULE, HEAD_BG = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1f5fa8"), colors.HexColor("#d0d7e0"), colors.HexColor("#eaf1fa")
body = ParagraphStyle("body", fontName="Cal", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=6, alignment=TA_LEFT)
cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=12.5, spaceAfter=0)
cellh = ParagraphStyle("cellh", parent=cell, fontName="Cal-B")
title = ParagraphStyle("title", parent=body, fontName="Cal-B", fontSize=20, leading=25, textColor=ACCENT, spaceAfter=4)
kicker = ParagraphStyle("kicker", parent=body, fontName="Cal-B", fontSize=11, textColor=MUTED, spaceAfter=2)
h2 = ParagraphStyle("h2", parent=body, fontName="Cal-B", fontSize=14, leading=18, textColor=ACCENT, spaceBefore=12, spaceAfter=6, keepWithNext=1)
ref = ParagraphStyle("ref", parent=body, fontSize=9.5, leading=12.5, leftIndent=14, firstLineIndent=-14, spaceAfter=3)

EMOJI = {"🟢": "green", "🟡": "yellow", "🔴": "red", "🔗": "", "📄": "", "📓": "", "✅": "", "⚠️": ""}

def inline(t):
    for k, v in EMOJI.items():
        t = t.replace(k, v)
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r'<font face="Courier" size="9">\1</font>', t)
    t = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", t)
    return t

def make_table(rows, first_is_header=True, meta=False):
    data = [[Paragraph(inline(c), cellh if (r == 0 and first_is_header) or (meta and j == 0) else cell)
             for j, c in enumerate(row)] for r, row in enumerate(rows)]
    ncol = len(rows[0])
    width = A4[0] - 4.4 * cm
    if meta:
        cw = [3.2 * cm, width - 3.2 * cm]
    else:
        lens = [max(len(r[j]) for r in rows) for j in range(ncol)]
        lens = [min(max(l, 6), 70) for l in lens]
        cw = [width * l / sum(lens) for l in lens]
        # every column must fit its longest single word (measured in bold, plus padding)
        mins = [max(pdfmetrics.stringWidth(w, "Cal-B", 9.5) for r in rows for w in (re.sub(r"[*`]", "", r[j]).split() or ["x"])) + 12
                for j in range(ncol)]
        for _ in range(10):
            short = [j for j in range(ncol) if cw[j] < mins[j]]
            if not short:
                break
            need = sum(mins[j] - cw[j] for j in short)
            for j in short:
                cw[j] = mins[j]
            donors = [j for j in range(ncol) if j not in short]
            total = sum(cw[j] for j in donors)
            for j in donors:
                cw[j] -= need * cw[j] / total
    t = Table(data, colWidths=cw, repeatRows=1 if first_is_header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if first_is_header:
        st += [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("LINEBELOW", (0, 0), (-1, 0), 1, ACCENT)]
    t.setStyle(TableStyle(st))
    return t

lines = open(src, encoding="utf-8").read().splitlines()
story, i, in_refs = [], 0, False
while i < len(lines):
    l = lines[i].rstrip()
    if not l.strip():
        i += 1; continue
    if l.startswith("# "):
        story.append(Paragraph(inline(l[2:]).upper(), kicker)); i += 1; continue
    if l.startswith("## ") and not story[1:]:
        story.append(Paragraph(inline(l[3:]), title)); story.append(Spacer(1, 6)); i += 1; continue
    if l.startswith("## "):
        in_refs = l[3:].strip() == "References"
        story.append(Paragraph(inline(l[3:]), h2)); i += 1; continue
    if l.startswith("---"):
        story.append(HRFlowable(width="100%", thickness=0.6, color=RULE, spaceBefore=4, spaceAfter=4)); i += 1; continue
    if l.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
            i += 1
        meta = all(c == "" for c in rows[0])
        if meta:
            rows = rows[1:]
        story.append(make_table(rows, first_is_header=not meta, meta=meta)); story.append(Spacer(1, 8)); continue
    if re.match(r"^(- |\d+\. )", l):
        items, numbered = [], bool(re.match(r"^\d+\. ", l))
        while i < len(lines) and re.match(r"^(- |\d+\. )", lines[i]):
            items.append(re.sub(r"^(- |\d+\. )", "", lines[i].rstrip())); i += 1
        if in_refs:
            for it in items:
                story.append(Paragraph(inline(it), ref))
            continue
        story.append(ListFlowable([ListItem(Paragraph(inline(it), body), leftIndent=14) for it in items],
                                  bulletType="1" if numbered else "bullet", bulletFormat="%s." if numbered else None, start="1" if numbered else None,
                                  bulletFontName="Cal", bulletFontSize=9 if not numbered else 10.5, leftIndent=14))
        continue
    para = [l]; i += 1
    while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||- |\d+\. |---)", lines[i]):
        para.append(lines[i].strip()); i += 1
    story.append(Paragraph(inline(" ".join(para)), body))

def footer(c, d):
    c.saveState(); c.setFont("Cal", 8.5); c.setFillColor(MUTED)
    c.drawString(2.2 * cm, 1.3 * cm, "Project Proposal: Can an LLM Tell When It's Wrong?")
    c.drawRightString(A4[0] - 2.2 * cm, 1.3 * cm, f"Page {d.page}")
    c.restoreState()

doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2.2 * cm,
                        title="Project Proposal: Can an LLM Tell When It's Wrong?", author="Malavika Anandan")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("ok")
