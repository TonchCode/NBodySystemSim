"""Builds Документация.docx from dokumentaciya.md (Bulgarian course documentation).
  uv run --with python-docx --with pillow python build_doc.py
Then to_pdf.ps1: Word fills in the table of contents and page numbers and exports the PDF.

Markdown subset: # / ## / ### headings (chapters numbered, except Увод and Заключение),
paragraphs, "- " bullets, "1. " numbered lists, ``` code, "Таблица: caption" + a pipe table,
![caption](repo-relative path){width=cm}, **bold**, *italic*, `code`, [@key; @key] citations
resolved against references/references.bib in order of first use."""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FONT, MONO = "Times New Roman", "Consolas"
UNNUMBERED = {"Увод", "Заключение"}
TEXT_W = 16.5  # cm between the margins

# ---------------------------------------------------------------- references
def load_bib():
    t = (REPO / "references" / "references.bib").read_text(encoding="utf8")
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", t, re.S):
        body = m.group(3)

        def g(f):
            r = re.search(r"\b" + f + r"\s*=\s*[{\"](.*?)[}\"],?\s*\n", body, re.S)
            return clean(r.group(1)) if r else ""
        out[m.group(2).strip()] = dict(author=g("author"), title=g("title"), year=g("year"),
                                       venue=g("journal") or g("booktitle") or g("howpublished") or g("publisher"),
                                       url=g("url"), doi=g("doi"))
    return out


def clean(s):
    s = re.sub(r"\s+", " ", s)
    for a, b in ((r'\"u', "ü"), (r'\"o', "ö"), (r'\"a', "ä"), (r"\'a", "á"), (r"\'e", "é"),
                 (r"\&", "&"), ("``", "“"), ("''", "”"), ("--", "–")):
        s = s.replace(a, b)
    return s.replace("{", "").replace("}", "").replace("\\", "").strip()


def authors(a):
    names = [n.strip() for n in a.split(" and ")]
    fmt = []
    for n in names:
        if n == "others":
            fmt.append("и др.")
            continue
        if "," in n:
            last, first = [x.strip() for x in n.split(",", 1)]
            ini = " ".join(p[0] + "." for p in re.split(r"[\s]+", first) if p)
            fmt.append(f"{ini} {last}".strip())
        else:
            fmt.append(n)
    if len(fmt) > 4:
        fmt = fmt[:3] + ["и др."]
    return ", ".join(fmt).replace(", и др.", " и др.")


BIB = load_bib()
ORDER = []


def cite(m):
    nums = []
    for k in re.split(r";\s*", m.group(1)):
        k = k.strip().lstrip("@")
        if k not in BIB:
            raise SystemExit(f"unknown citation {k}")
        if k not in ORDER:
            ORDER.append(k)
        nums.append(ORDER.index(k) + 1)
    return "[" + ", ".join(map(str, sorted(nums))) + "]"


# ---------------------------------------------------------------- helpers
def runs(par, text, size=None, bold=False, italic=False):
    text = re.sub(r"\[(@[^\]]+)\]", cite, text)
    for tok in re.split(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))", text):
        if not tok:
            continue
        b, i, mono = bold, italic, False
        if tok.startswith("**"):
            tok, b = tok[2:-2], True
        elif tok.startswith("`"):
            tok, mono = tok[1:-1], True
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            tok, i = tok[1:-1], True
        r = par.add_run(tok)
        r.bold, r.italic = b, i
        if mono:
            r.font.name = MONO
            r.font.size = Pt((size or 12) - 1.5)
        elif size:
            r.font.size = Pt(size)


def field(par, instr, placeholder=""):
    def fc(kind):
        e = OxmlElement("w:fldChar")
        e.set(qn("w:fldCharType"), kind)
        r = OxmlElement("w:r")
        r.append(e)
        par._p.append(r)
    fc("begin")
    r = OxmlElement("w:r")
    t = OxmlElement("w:instrText")
    t.set(qn("xml:space"), "preserve")
    t.text = instr
    r.append(t)
    par._p.append(r)
    fc("separate")
    par.add_run(placeholder)
    fc("end")


def shade(el, color):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), color)
    (el._tc.get_or_add_tcPr() if hasattr(el, "_tc") else el._p.get_or_add_pPr()).append(sh)


def set_font(style, name, size=None, bold=None):
    style.font.name = name
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


def jpeg(path):
    """Figures go into the .docx as JPEG (PNG screenshots made it 5 MB)."""
    from io import BytesIO
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > 1600:
        im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=88)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------- document setup
doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21)
sec.top_margin = sec.bottom_margin = Cm(2.5)
sec.left_margin, sec.right_margin = Cm(2.5), Cm(2)

st = doc.styles["Normal"]
set_font(st, FONT, 12)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for name, size, before in (("Heading 1", 16, 18), ("Heading 2", 13, 12), ("Heading 3", 12, 10)):
    s = doc.styles[name]
    set_font(s, FONT, size, True)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.font.italic = False
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(6)
    s.paragraph_format.keep_with_next = True
set_font(doc.styles["List Bullet"], FONT, 12)


def centered(text, size, bold=False, before=0, after=6):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before, par.paragraph_format.space_after = Pt(before), Pt(after)
    runs(par, text, size, bold)
    return par


# title page
centered("ТЕХНИЧЕСКИ УНИВЕРСИТЕТ – СОФИЯ, ФИЛИАЛ ПЛОВДИВ", 14, True)
centered("Факултет по електроника и автоматика", 13)
centered("Дисциплина ПСХА", 13, after=100)
centered("КУРСОВ ПРОЕКТ", 16, True, after=18)
centered("Гравитационна задача за N тела върху NVIDIA RTX 4080 SUPER", 20, True, after=8)
centered("Техники за балансиране на натоварването", 14, after=0)
centered("при директно сумиране и Barnes‑Hut", 14, after=150)
info = doc.add_paragraph()
info.paragraph_format.left_indent = Cm(6.5)
# the faculty number stays out of the public repo: title.local.txt (git-ignored), one line each
local = HERE / "title.local.txt"
extra = local.read_text(encoding="utf8").splitlines() if local.exists() else []
for line in ["Студент: Тончо Ангелов Николов"] + [x for x in extra if x.strip()] + [
             "Специалност: Компютърни системи и технологии", "Ръководител: доц. д-р М. Маринова"]:
    runs(info, line, 12)
    info.add_run().add_break()
centered("Пловдив, декември 2026 г.", 12, before=130)

# contents
par = doc.add_paragraph()
par.add_run().add_break(WD_BREAK.PAGE)
runs(par, "Съдържание", 16, True)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u', "(съдържанието се попълва от Word)")

body = doc.add_section(WD_SECTION.NEW_PAGE)
body.footer.is_linked_to_previous = False
fpar = body.footer.paragraphs[0]
fpar.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fpar, "PAGE", "1")

# ---------------------------------------------------------------- body
lines = (HERE / "dokumentaciya.md").read_text(encoding="utf8").splitlines()
ch = h2 = h3 = nfig = ntab = 0
first_h1 = True
i = 0
para_buf = []


def flush():
    if para_buf:
        par = doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        par.paragraph_format.first_line_indent = Cm(1)
        runs(par, " ".join(para_buf))
        para_buf.clear()


def table(cap, rows):
    global ntab
    ntab += 1
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [cells[0]] + [r for r in cells[2:]]  # drop the |---| line
    ncol = len(cells[0])
    lens = [max(len(re.sub(r"[*`]", "", r[c])) for r in cells if c < len(r)) for c in range(ncol)]
    lens = [min(max(l, 6), 60) for l in lens]
    w = [TEXT_W * l / sum(lens) for l in lens]
    par = doc.add_paragraph()
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.space_before = Pt(6)
    runs(par, f"Таблица {ntab}. {cap}", 10, italic=True)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_i, row in enumerate(cells):
        for c_i in range(ncol):
            cell = t.cell(r_i, c_i)
            cell.width = Cm(w[c_i])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            runs(p, row[c_i] if c_i < len(row) else "", 10, bold=r_i == 0)
            p.paragraph_format.keep_with_next = r_i < len(cells) - 1 and len(cells) < 16
            if r_i == 0:
                shade(cell, "D9E2F3")
        if r_i == 0:  # header repeats if a long table breaks
            trpr = t.rows[0]._tr.get_or_add_trPr()
            h = OxmlElement("w:tblHeader")
            h.set(qn("w:val"), "true")
            trpr.append(h)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


while i < len(lines):
    ln = lines[i]
    s = ln.strip()
    if s.startswith("```"):
        flush()
        i += 1
        code = []
        while not lines[i].strip().startswith("```"):
            code.append(lines[i])
            i += 1
        for k, c in enumerate(code):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.left_indent = Cm(0.5)
            p.paragraph_format.keep_with_next = k < len(code) - 1
            shade(p, "F2F2F2")
            r = p.add_run(c if c else " ")
            r.font.name, r.font.size = MONO, Pt(9)
        doc.add_paragraph().paragraph_format.space_after = Pt(0)
    elif re.match(r"^#{1,3} ", s):
        flush()
        level = len(s) - len(s.lstrip("#"))
        title = s.lstrip("#").strip()
        if level == 1:
            if not first_h1:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            first_h1 = False
            if title in UNNUMBERED:
                doc.add_heading(title, level=1)
            else:
                ch += 1
                h2 = 0
                doc.add_heading(f"{ch}. {title}", level=1)
        elif level == 2:
            h2 += 1
            h3 = 0
            doc.add_heading(f"{ch}.{h2}. {title}" if ch else title, level=2)
        else:
            h3 += 1
            doc.add_heading(f"{ch}.{h2}.{h3}. {title}", level=3)
    elif s.startswith("Таблица:"):
        flush()
        cap = s[len("Таблица:"):].strip()
        i += 1
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            rows.append(lines[i])
            i += 1
        table(cap, rows)
        continue
    elif s.startswith("!["):
        flush()
        m = re.match(r"!\[(.*?)\]\((.*?)\)(\{width=([\d.]+)\})?", s)
        nfig += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(jpeg(REPO / m.group(2)), width=Cm(float(m.group(4) or 15)))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        runs(p, f"Фиг. {nfig}. {m.group(1)}", 10, italic=True)
    elif re.match(r"^- ", s):
        flush()
        item = s[2:]
        while i + 1 < len(lines) and lines[i + 1].startswith("  ") and lines[i + 1].strip():
            i += 1
            item += " " + lines[i].strip()
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(3)
        runs(p, item)
    elif re.match(r"^\d+\. ", s):
        flush()
        item = s
        while i + 1 < len(lines) and lines[i + 1].startswith("   ") and lines[i + 1].strip():
            i += 1
            item += " " + lines[i].strip()
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(3)
        runs(p, item)
    elif not s:
        flush()
    else:
        para_buf.append(s)
    i += 1
flush()

doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
doc.add_heading("Литература", level=1)
for k, key in enumerate(ORDER, 1):
    b = BIB[key]
    ref = f"{authors(b['author'])}. {b['title']}."
    if b["venue"]:
        ref += f" {b['venue']},"
    ref += f" {b['year']}."
    if b["doi"]:
        ref += f" doi:{b['doi']}"
    elif b["url"]:
        ref += f" {b['url']}"
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"[{k}]  {ref}")
    r.font.size = Pt(11)

doc.save(HERE / "Документация.docx")
print(f"saved: {ch} chapters, {nfig} figures, {ntab} tables, {len(ORDER)} references")
