"""Convert a lex.uz legal act page (saved HTML) into a paginated PDF test document.

lex.uz publishes the Labor Code only as a web page, so this script extracts the act
text (title, section headers, article paragraphs; editorial comments are skipped)
and lays it out as an A4 PDF with PyMuPDF. Optionally keeps only a range of articles
so the test file stays within the assignment's 5-100 page range.

Usage (inside the app image):
    python scripts/lex_to_pdf.py mehnat.html out.pdf [--from-article 1] [--to-article 300]
"""

import argparse
import html
import re

import fitz

KEEP_CLASSES = ("ACT_TITLE", "TEXT_HEADER_DEFAULT", "CLAUSE_DEFAULT", "ACT_TEXT")
# Each element is <div class="CLASS ..."> + a toolbar of action links + <div name=".." id="..">TEXT</div>.
_CLASSES = "|".join(KEEP_CLASSES)
PARA_RE = re.compile(rf'<div class="({_CLASSES})[^"]*"[^>]*>.*?<div name="[^"]*" id="[^"]*">(.*?)</div>', re.S)
ARTICLE_RE = re.compile(r"^(\d+)-modda\.")


def extract(raw_html):
    start = raw_html.find('id="divCont"')
    body = raw_html[start:] if start >= 0 else raw_html
    for m in PARA_RE.finditer(body):
        cls, inner = m.group(1), m.group(2)
        text = re.sub(r"<[^>]+>", " ", inner)
        text = re.sub(r"\s+", " ", html.unescape(text)).strip()
        if text:
            yield cls, text


def build(paras, out_path, first, last):
    parts, article = [], 0
    for cls, text in paras:
        m = ARTICLE_RE.match(text)
        if m:
            article = int(m.group(1))
        if cls != "ACT_TITLE" and not (first <= max(article, 1) <= last):
            continue
        esc = html.escape(text)
        if cls == "ACT_TITLE":
            parts.append(f"<h1>{esc}</h1>")
        elif cls == "TEXT_HEADER_DEFAULT":
            parts.append(f"<h2>{esc}</h2>")
        elif cls == "CLAUSE_DEFAULT":
            parts.append(f"<h3>{esc}</h3>")
        else:
            parts.append(f"<p>{esc}</p>")
    css = (
        "body{font-family:serif;font-size:10.5pt;line-height:1.35} h1{font-size:15pt;text-align:center}"
        "h2{font-size:12pt;text-align:center;margin-top:10pt} h3{font-size:11pt;margin-top:8pt} p{margin:0 0 4pt 0;text-align:justify}"
    )
    story = fitz.Story(html="".join(parts), user_css=css)
    writer = fitz.DocumentWriter(out_path)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (56, 56, -56, -56)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    with fitz.open(out_path) as d:
        print(f"{out_path}: {d.page_count} pages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("html_file")
    ap.add_argument("out_pdf")
    ap.add_argument("--from-article", type=int, default=1)
    ap.add_argument("--to-article", type=int, default=10_000)
    a = ap.parse_args()
    with open(a.html_file, encoding="utf-8") as f:
        build(extract(f.read()), a.out_pdf, a.from_article, a.to_article)


if __name__ == "__main__":
    main()
