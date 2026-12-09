"""Per-page text extraction from PDFs, with an OCR fallback for scanned pages."""

import logging

import fitz  # PyMuPDF
from django.conf import settings

log = logging.getLogger(__name__)

# A page with less real text than this is treated as a scanned image.
MIN_TEXT_CHARS = 30
OCR_DPI = 300
OCR_LANGS = "uzb+uzb_cyrl"


def _ocr_page(page) -> str:
    import io

    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=OCR_DPI)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img, lang=OCR_LANGS)


def iter_pages(path):
    """Yield (page_number, text, used_ocr) for each page, 1-based page numbers."""
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text", sort=True) or ""
            used_ocr = False
            if len(text.strip()) < MIN_TEXT_CHARS and settings.OCR_ENABLED:
                try:
                    ocr = _ocr_page(page)
                    if len(ocr.strip()) > len(text.strip()):
                        text, used_ocr = ocr, True
                except Exception:  # OCR is best-effort; keep whatever text we have
                    log.exception("OCR failed on page %s of %s", i, path)
            yield i, text, used_ocr


def page_count(path) -> int:
    with fitz.open(path) as doc:
        return doc.page_count
