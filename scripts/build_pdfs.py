"""Render the submission documents (markdown) to PDF with headless Chrome/Edge.

    pip install markdown pypdf
    python scripts/build_pdfs.py

Writes deliverables/*.pdf and prints each page count (the notes must stay within 2 pages).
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
OUT = ROOT / "deliverables"
DOCS = [
    ("docs/architecture_note.md", "Task1_Architecture_Note.pdf", "Task 1 · Architecture note"),
    ("docs/task2_answers.md", "Task2_Written_Answers.pdf", "Task 2 · Written answers"),
    ("docs/appendix.md", "Appendix_Eval_and_Live_Run.pdf", "Appendix · eval results and live run"),
]
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium", "msedge"]

CSS = """
@page { size: A4; margin: 11mm 12mm 11mm 12mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 8.7pt; line-height: 1.32; color: #17212a; }
h1 { font-size: 14pt; margin: 0 0 4pt; } h2 { font-size: 10.6pt; margin: 8pt 0 3pt; color: #1f4f7a; border-bottom: 0.6pt solid #c9d4dc; padding-bottom: 1pt; }
h3 { font-size: 9.6pt; margin: 6pt 0 2pt; }
p { margin: 2.5pt 0; } ul, ol { margin: 2pt 0 2pt 14pt; padding: 0; } li { margin: 0.5pt 0; } ul.cols { columns: 2; column-gap: 14pt; } ul.cols li { break-inside: avoid; }
table { border-collapse: collapse; margin: 4pt 0; font-size: 8.3pt; } th, td { border: 0.5pt solid #c9d4dc; padding: 1.6pt 5pt; text-align: left; vertical-align: top; }
th { background: #eef2f5; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8pt; background: #f1f4f6; padding: 0 2pt; }
pre { background: #f1f4f6; padding: 4pt 6pt; margin: 4pt 0; font-size: 7.4pt; line-height: 1.3; white-space: pre-wrap; }
pre code { background: none; padding: 0; font-size: inherit; }
.foot { position: fixed; bottom: -6mm; right: 0; font-size: 7pt; color: #7a8a95; }
"""


def browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    sys.exit("No Chrome/Edge found for PDF rendering")


LIST_ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s")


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
            line = "    " + line.lstrip()  # continuation paragraph inside a list item
        out.append(line)
        prev = line
    return "\n".join(out)


SIMPLE_UL = re.compile(r"<ul>((?:(?!<ul>|</ul>).)*)</ul>", re.S)


def compact_lists(html: str) -> str:
    """Lay out lists of short, flat items in two columns so a 2-page note stays at 2 pages."""
    def fix(m: re.Match) -> str:
        items = re.findall(r"<li>(.*?)</li>", m.group(1), re.S)
        plain = [re.sub(r"<[^>]+>", "", i) for i in items]
        if len(items) >= 4 and max(map(len, plain)) <= 80:
            return f'<ul class="cols">{m.group(1)}</ul>'
        return m.group(0)
    return SIMPLE_UL.sub(fix, html)


def render(src: Path, dst: Path, footer: str, exe: str) -> int:
    body = markdown.markdown(normalise(src.read_text(encoding="utf-8")), extensions=["tables", "fenced_code", "sane_lists"])
    body = compact_lists(body)
    html = (f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>'
            f"{body}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={dst}", page.as_uri()], check=True, capture_output=True, timeout=120)
    return len(PdfReader(dst).pages)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    exe = browser()
    for src, name, footer in DOCS:
        pages = render(ROOT / src, OUT / name, footer, exe)
        print(f"{name}: {pages} page(s)")


if __name__ == "__main__":
    main()
