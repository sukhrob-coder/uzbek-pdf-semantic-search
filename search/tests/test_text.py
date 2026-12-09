from django.test import SimpleTestCase

from search.text import chunk_text, clean, cyr_to_lat, fts_query, normalize, query_terms


class NormalizeTests(SimpleTestCase):
    def test_apostrophe_variants_are_unified(self):
        for v in ["oʻquvchi", "o‘quvchi", "o’quvchi", "o`quvchi", "o'quvchi"]:
            self.assertEqual(normalize(v), "o'quvchi")

    def test_cyrillic_is_transliterated(self):
        self.assertEqual(normalize("Иш ҳақи қандай ҳисобланади"), "ish haqi qanday hisoblanadi")
        self.assertEqual(normalize("Ўқитувчи ғоя"), "o'qituvchi g'oya")

    def test_ye_rules(self):
        self.assertEqual(cyr_to_lat("ер"), "yer")
        self.assertEqual(cyr_to_lat("маъеъ"), "ma'ye'")
        self.assertEqual(cyr_to_lat("мевa"), "meva")

    def test_case_is_preserved_by_transliteration(self):
        self.assertEqual(cyr_to_lat("Шахс"), "Shaxs")

    def test_clean_joins_hyphenated_line_breaks(self):
        self.assertEqual(clean("ish haqi hisob-\nlanadi\nva to'lanadi"), "ish haqi hisoblanadi va to'lanadi")

    def test_clean_keeps_paragraphs(self):
        self.assertEqual(clean("Birinchi.\n\n\nIkkinchi"), "Birinchi.\n\nIkkinchi")


class QueryTests(SimpleTestCase):
    def test_stopwords_removed(self):
        self.assertEqual(query_terms("ish haqi qanday hisoblanadi"), ["ish", "haqi", "hisoblanadi"])

    def test_fts_query_uses_stem_prefixes(self):
        self.assertEqual(fts_query("ish haqi qanday hisoblanadi"), '"ish"* OR "haqi"* OR "hisob"*')

    def test_fts_query_strips_apostrophes_and_keeps_numbers(self):
        self.assertEqual(fts_query("o'quvchi 45"), '"oquvc"* OR "45"')

    def test_empty_query(self):
        self.assertEqual(fts_query("va bilan"), "")


class ChunkTests(SimpleTestCase):
    def _text(self, n):
        return " ".join(f"Bu {i}-gap bo'lib, unda ma'lum bir mazmun bor." for i in range(n))

    def test_chunks_respect_size(self):
        chunks = chunk_text(self._text(60), size=300, overlap=80)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 300 * 1.3 for c in chunks))

    def test_chunks_overlap(self):
        chunks = chunk_text(self._text(60), size=300, overlap=80)
        last_sentence = chunks[0].split(". ")[-1]
        self.assertIn(last_sentence.rstrip("."), chunks[1])

    def test_every_sentence_is_covered(self):
        text = self._text(40)
        joined = " ".join(chunk_text(text, size=250, overlap=60))
        for i in range(40):
            self.assertIn(f"Bu {i}-gap", joined)

    def test_long_sentence_without_punctuation_is_split(self):
        chunks = chunk_text("so'z " * 400, size=200, overlap=0)
        self.assertTrue(all(len(c) <= 200 for c in chunks))

    def test_short_page_is_one_chunk(self):
        self.assertEqual(chunk_text("Bitta qisqa sahifa matni, unda bir gap bor."), ["Bitta qisqa sahifa matni, unda bir gap bor."])

    def test_tiny_text_is_dropped(self):
        self.assertEqual(chunk_text("12"), [])
