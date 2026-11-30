"""Render the two written deliverables (markdown) to PDF with headless Chrome/Edge.

    pip install markdown pypdf
    python scripts/build_pdfs.py

Writes deliverables/Task1_Architecture_Note.pdf and deliverables/Task2_Written_Answers.pdf and prints each
page count (both must stay within 2 pages). Fonts: IBM Plex Sans / Mono (SIL OFL), bundled in scripts/fonts.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
FONTS = Path(__file__).resolve().parent / "fonts"
OUT = ROOT / "deliverables"
DOCS = [
    ("docs/architecture_note.md", "Task1_Architecture_Note.pdf", "Task 1"),
    ("docs/task2_answers.md", "Task2_Written_Answers.pdf", "Task 2"),
]
META = "sh-yamm &nbsp;·&nbsp; RAAPID Applied AI Engineer take-home &nbsp;·&nbsp; github.com/sh-yamm/Medical-RAG-Agent"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium", "msedge"]


def font_faces() -> str:
    faces = [("IBM Plex Sans", w, f"IBMPlexSans-{w}.woff2") for w in (400, 500, 600)]
    faces += [("IBM Plex Mono", w, f"IBMPlexMono-{w}.woff2") for w in (400, 500)]
    # symbol subsets (arrows, comparison signs, Greek) from Google Fonts, used only for those code points
    rng = "U+03BA,U+03C4,U+2013,U+2026,U+2190-21FF,U+2212,U+2264-2265,U+2295,U+2460-2473"
    faces += [("IBM Plex Sans", w, f"IBMPlexSans-{w}-sym.woff2") for w in (400, 500, 600)]
    faces += [("IBM Plex Mono", 400, "IBMPlexMono-400-sym.woff2")]
    return "".join(f'@font-face{{font-family:"{f}";font-weight:{w};src:url("{(FONTS / n).as_uri()}") format("woff2");'
                   + (f"unicode-range:{rng};" if n.endswith("-sym.woff2") else "") + "}"
                   for f, w, n in faces)


INK, MUTED, RULE, ACCENT = "#1b2126", "#79848c", "#d9dee2", "#2c5f7c"
CSS = f"""
@page {{ size: A4; margin: 13mm 15mm 12mm 15mm; }}
body {{ font-family: "IBM Plex Sans", sans-serif; font-size: 8.5pt; line-height: 1.38; color: {INK}; font-weight: 400; }}
.eyebrow {{ font: 500 7.2pt/1 "IBM Plex Mono", monospace; letter-spacing: .16em; text-transform: uppercase; color: {ACCENT}; }}
h1 {{ font-weight: 500; font-size: 18pt; letter-spacing: -.012em; margin: 5pt 0 3pt; }}
.meta {{ font-size: 7.6pt; color: {MUTED}; padding-bottom: 7pt; margin-bottom: 4pt; border-bottom: .5pt solid {RULE}; }}
h2 {{ font: 600 7.6pt/1.2 "IBM Plex Sans", sans-serif; letter-spacing: .15em; text-transform: uppercase; color: {ACCENT};
     margin: 9.5pt 0 3pt; }}
h3 {{ font-size: 8.8pt; font-weight: 600; margin: 7pt 0 2pt; }}
p {{ margin: 3pt 0; }}
strong {{ font-weight: 600; color: #0f1418; }}
ul, ol {{ margin: 2.5pt 0 3pt 12pt; padding: 0; }}
li {{ margin: .7pt 0; padding-left: 1pt; }}
li::marker {{ color: {MUTED}; }}
ul.cols {{ columns: 2; column-gap: 18pt; }} ul.cols li {{ break-inside: avoid; }}
table {{ border-collapse: collapse; margin: 5pt 0 6pt; font-size: 8pt; border-top: .8pt solid {INK}; border-bottom: .8pt solid {INK}; }}
th {{ font-weight: 600; text-align: left; border-bottom: .5pt solid {INK}; padding: 2.6pt 14pt 2.6pt 0; }}
td {{ padding: 2pt 14pt 2pt 0; border-bottom: .4pt solid {RULE}; vertical-align: top; }}
tr:last-child td {{ border-bottom: 0; }}
code {{ font-family: "IBM Plex Mono", monospace; font-size: 7.6pt; color: {ACCENT}; }}
pre {{ margin: 5pt 0 6pt; padding: 1pt 0 1pt 9pt; border-left: 1.2pt solid {ACCENT}; font-size: 6.9pt; line-height: 1.42;
      white-space: pre-wrap; }}
pre code {{ color: {INK}; font-size: inherit; }}
"""

LIST_ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s")
SIMPLE_UL = re.compile(r"<ul>((?:(?!<ul>|</ul>).)*)</ul>", re.S)


def browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    sys.exit("No Chrome/Edge found for PDF rendering")


def normalise(md: str) -> str:
    """GitHub-flavoured lists -> Python-Markdown: blank line before a list, 4-space nesting."""
    out, prev, fenced = [], "", False
    for line in md.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        m = None if fenced else LIST_ITEM.match(line)
        if m:
            indent = len(m.group(1))
            line = " " * (indent * 2) + line.lstrip() if indent else line
            if prev.strip() and not LIST_ITEM.match(prev) and not prev.startswith(" "):
                out.append("")
        elif not fenced and line.startswith("  ") and line.strip() and prev and (LIST_ITEM.match(prev) or prev.startswith("    ")):
            line = "    " + line.lstrip()
        out.append(line)
        prev = line
    return "\n".join(out)


def compact_lists(html: str) -> str:
    """Lists of short, flat items flow in two columns."""
    def fix(m: re.Match) -> str:
        items = re.findall(r"<li>(.*?)</li>", m.group(1), re.S)
        plain = [re.sub(r"<[^>]+>", "", i) for i in items]
        if len(items) >= 4 and max(map(len, plain)) <= 95:
            return f'<ul class="cols">{m.group(1)}</ul>'
        return m.group(0)
    return SIMPLE_UL.sub(fix, html)


def title_block(html: str, label: str) -> str:
    """'# Medical-RAG-Agent: architecture note' -> eyebrow + 'Architecture note' + meta line."""
    def fix(m: re.Match) -> str:
        title = m.group(1).split(":", 1)[-1].strip()
        title = title[:1].upper() + title[1:]
        return (f'<div class="eyebrow">{label} &nbsp;·&nbsp; Medical-RAG-Agent</div>'
                f'<h1>{title}</h1><div class="meta">{META}</div>')
    return re.sub(r"<h1>(.*?)</h1>", fix, html, count=1)


def render(src: Path, dst: Path, label: str, exe: str) -> int:
    body = markdown.markdown(normalise(src.read_text(encoding="utf-8")), extensions=["tables", "fenced_code", "sane_lists"])
    body = title_block(compact_lists(body), label)
    html = (f'<!doctype html><html><head><meta charset="utf-8"><style>{font_faces()}{CSS}</style></head>'
            f"<body>{body}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={dst}", page.as_uri()], check=True, capture_output=True, timeout=120)
    return len(PdfReader(dst).pages)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    exe = browser()
    for src, name, label in DOCS:
        print(f"{name}: {render(ROOT / src, OUT / name, label, exe)} page(s)")


if __name__ == "__main__":
    main()
