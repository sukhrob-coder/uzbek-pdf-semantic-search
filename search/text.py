"""Text cleanup, normalization, Cyrillic->Latin transliteration and chunking for Uzbek."""

import re
import unicodedata

# The many apostrophe-like characters used for oʻ, gʻ and the glottal stop (tutuq belgisi).
APOSTROPHES = "ʻʼ'’‘`´ʹʽ′"
_APOS_RE = re.compile(f"[{re.escape(APOSTROPHES)}]")

# fmt: off
_CYR = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "sh", "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ё": "yo",
    "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h", "е": "e",
}
# fmt: on
_CYR_VOWELS = set("аеёиоуўэюяъь")
_CYR_RE = re.compile("[а-яёўқғҳ]", re.IGNORECASE)

# fmt: off
STOPWORDS = {
    "va", "bilan", "uchun", "ham", "esa", "bu", "shu", "u", "ular", "biz", "men", "sen",
    "qanday", "qanaqa", "nima", "nimalar", "qaysi", "qachon", "qayerda", "qancha", "nega",
    "kim", "kimlar", "bo'yicha", "haqida", "orqali", "yoki", "lekin", "ammo", "agar",
    "bo'ladi", "bo'lgan", "bo'lishi", "mumkin", "kerak", "etib", "deb", "da", "dan",
    "ga", "ni", "ning", "mi", "emas", "har", "bir", "o'z", "uning", "ularning",
}
# fmt: on


def has_cyrillic(text: str) -> bool:
    return bool(_CYR_RE.search(text))


def cyr_to_lat(text: str) -> str:
    """Transliterate Uzbek Cyrillic to Latin (е -> ye at word start and after a vowel)."""
    if not has_cyrillic(text):
        return text
    out = []
    prev = ""
    for ch in text:
        low = ch.lower()
        if low == "е" and (not prev.isalpha() or prev.lower() in _CYR_VOWELS):
            lat = "ye"
        elif low in _CYR:
            lat = _CYR[low]
        else:
            out.append(ch)
            prev = ch
            continue
        if ch != low and lat:
            lat = lat[0].upper() + lat[1:]
        out.append(lat)
        prev = ch
    return "".join(out)


# Broken text layers seen in real PDFs: "qo4shimcha" (4 for the o'/g' apostrophe) and
# "0'zbekiston" (zero for capital O).
_DIGIT4_APOS_RE = re.compile(r"(?<=[oOgG])4(?=[a-zA-Z])")
_ZERO_O_RE = re.compile(rf"(?<![\w])0(?=[{re.escape(APOSTROPHES)}][a-zA-Z])")


def fix_glyph_errors(text: str) -> str:
    text = _DIGIT4_APOS_RE.sub("\u2018", text)
    return _ZERO_O_RE.sub("O", text)


def clean(text: str) -> str:
    """Clean PDF-extracted text for display (the original script is kept)."""
    text = unicodedata.normalize("NFC", text).replace("\u00ad", "").replace("\x00", "")
    text = fix_glyph_errors(text)
    # Join words hyphenated across line breaks: "hisob-\nlanadi" -> "hisoblanadi"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Keep paragraph breaks, turn hard line wraps into spaces
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = text.replace(" ", "\n\n")
    return text.strip()


def normalize(text: str) -> str:
    """Canonical form for search: Latin script, lowercase, a single apostrophe character."""
    text = cyr_to_lat(unicodedata.normalize("NFC", text))
    text = _APOS_RE.sub("'", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


_WORD_RE = re.compile(r"[\w']+", re.UNICODE)


def words(norm_text: str) -> list[str]:
    return [w.strip("'") for w in _WORD_RE.findall(norm_text) if w.strip("'")]


def fts_body(norm_text: str) -> str:
    """FTS5 input: drop apostrophes so o'quvchi -> oquvchi stays a single token."""
    return norm_text.replace("'", "")


def stem(word: str, n: int = 5) -> str:
    """Uzbek is agglutinative: the first n letters approximate the stem without suffixes."""
    return word[:n]


def query_terms(norm_query: str) -> list[str]:
    """Content words of the query (no stopwords, no duplicates)."""
    seen, terms = set(), []
    for w in words(norm_query):
        if w in STOPWORDS or (len(w) < 3 and not w.isdigit()):
            continue
        if w not in seen:
            seen.add(w)
            terms.append(w)
    return terms


def fts_query(norm_query: str) -> str:
    """FTS5 query: prefix match on each term's stem, OR-ed together."""
    parts = []
    for t in query_terms(norm_query):
        t = fts_body(t)
        if t.isdigit():
            parts.append(f'"{t}"')
        elif len(t) >= 3:
            parts.append(f'"{stem(t)}"*')
    return " OR ".join(dict.fromkeys(parts))


# ---------------- Chunking ----------------

_SENT_RE = re.compile(r"(?<=[.!?;:…])\s+(?=[\"«(\[]?[A-ZА-ЯЁЎҚҒҲ0-9])|\n\n")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s and s.strip()]


def _split_long(sentence: str, size: int) -> list[str]:
    parts, cur = [], ""
    for w in sentence.split():
        if cur and len(cur) + len(w) + 1 > size:
            parts.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        parts.append(cur)
    return parts


def chunk_text(text: str, size: int = 700, overlap: int = 150, min_len: int = 40) -> list[str]:
    """Split one page into ~size-char chunks on sentence boundaries, with ~overlap chars carried over."""
    sents = []
    for s in split_sentences(text):
        sents.extend(_split_long(s, size) if len(s) > size else [s])

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sents:
        if cur and cur_len + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            # Overlap: carry the trailing sentences (up to `overlap` chars) into the next chunk
            tail, tail_len = [], 0
            for prev in reversed(cur):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            cur, cur_len = tail, tail_len
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        last = " ".join(cur)
        # Don't leave a tiny trailing chunk on its own
        if chunks and len(last) < min_len * 3 and len(chunks[-1]) + len(last) < size * 1.3:
            chunks[-1] = chunks[-1] + " " + last
        else:
            chunks.append(last)
    # Drop chunks that only repeat the previous chunk's overlap
    result = []
    for c in chunks:
        if len(c) >= min_len and (not result or not result[-1].endswith(c)):
            result.append(c)
    return result


# ---------------- Section headings ----------------

_NUMBERED_HEADING_RE = re.compile(
    r"^(\d+[-–]\s?(modda|bob|bo'lim|mavzu|ma'ruza|dars|paragraf|amaliy mashg'ulot|seminar|laboratoriya)"
    r"|[ivx]+[-.\s]+(bob|bo'lim|modul|qism)"
    r"|§\s*\d+)\b"
)


def is_heading(line: str) -> bool:
    """Heuristic: numbered section titles ("257-modda.", "1-MAVZU:") or short ALL-CAPS lines."""
    line = line.strip()
    if not 5 <= len(line) <= 160:
        return False
    if _NUMBERED_HEADING_RE.match(normalize(line)):
        return True
    # Modifier letters such as U+02BB (the oʻ/gʻ apostrophe) are alphabetic but never uppercase.
    letters = [c for c in line if c.isalpha() and c not in APOSTROPHES]
    return len(letters) >= 8 and len(line.split()) >= 2 and all(c.isupper() for c in letters)


def headings_in(raw_page: str, max_len: int = 200) -> list[str]:
    """Heading lines of a page; consecutive heading lines (a wrapped title) are merged into one."""
    heads, prev_was_heading = [], False
    for ln in raw_page.splitlines():
        if not ln.strip():
            continue
        if is_heading(ln):
            line = re.sub(r"\s+", " ", clean(ln)).strip()
            if prev_was_heading and len(heads[-1]) + len(line) < max_len:
                heads[-1] = f"{heads[-1]} {line}"
            else:
                heads.append(line)
            prev_was_heading = True
        else:
            prev_was_heading = False
    return heads


def chunk_page(raw_page: str, carried_heading: str | None = None):
    """Chunk one page and attach the section heading in effect at each chunk's start.

    Returns ([(chunk_text, heading_or_None), ...], heading_in_effect_at_page_end).
    The heading is prepended to the text that gets embedded, so a passage deep inside
    "257-modda. O'rtacha ish haqi..." still carries that topic even if it never repeats it.
    """
    text = clean(raw_page)
    flat = re.sub(r"\s+", " ", text)
    heads, cursor = [], 0
    for h in headings_in(raw_page):
        pos = flat.find(h, cursor)
        if pos >= 0:
            heads.append((pos, h))
            cursor = pos + len(h)

    out, cursor = [], 0
    for piece in chunk_text(text):
        start = flat.find(re.sub(r"\s+", " ", piece)[:60], cursor)
        start = cursor if start < 0 else start
        cursor = start
        current = carried_heading
        for pos, h in heads:
            if pos <= start:
                current = h
        out.append((piece, None if current and current in piece else current))
    last = heads[-1][1] if heads else carried_heading
    return out, last


def embedding_text(piece: str, heading: str | None) -> str:
    """Normalized text used for embedding, BM25 and reranking (the display text stays as is)."""
    return normalize(f"{heading} — {piece}" if heading else piece)
