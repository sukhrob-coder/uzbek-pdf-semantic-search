"""End-to-end tests of indexing, search, upload and delete using the fake embedder."""

import shutil
import tempfile
from unittest import mock

import fitz
from django.core.files.base import ContentFile
from django.test import TestCase, override_settings
from django.urls import reverse

from search import embeddings, engine
from search.indexer import index_document
from search.models import Chunk, Document

TMP_MEDIA = tempfile.mkdtemp()


def make_pdf(pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


SALARY = (
    "Ish haqi xodimning malakasi, bajarilgan ishning murakkabligi va sarflangan vaqtga "
    "qarab hisoblanadi. Ish haqi oyiga kamida bir marta to'lanadi."
)
LEAVE = "Har bir xodimga yiliga kamida yigirma bir ish kunidan iborat haq to'lanadigan yillik asosiy ta'til beriladi."
WEATHER = "Bahorda havo iliqlashadi, daraxtlar gullaydi va qushlar uchib keladi."


@override_settings(MEDIA_ROOT=TMP_MEDIA, EMBEDDER_BACKEND="fake", RERANK_ENABLED=False, OCR_ENABLED=False)
class PipelineTests(TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TMP_MEDIA, ignore_errors=True)

    def setUp(self):
        embeddings._embedder = None
        engine.invalidate()

    def _doc(self, name, pages):
        doc = Document.objects.create(name=name, file=ContentFile(make_pdf(pages), name="x.pdf"))
        index_document(doc.pk)
        doc.refresh_from_db()
        return doc

    def test_indexing_marks_ready_with_pages_and_chunks(self):
        doc = self._doc("mehnat.pdf", [WEATHER, SALARY, LEAVE])
        self.assertEqual(doc.status, Document.Status.READY)
        self.assertEqual((doc.pages_total, doc.pages_done), (3, 3))
        self.assertEqual(set(doc.chunks.values_list("page", flat=True)), {1, 2, 3})

    def test_search_finds_right_page_and_sorts_by_score(self):
        self._doc("mehnat.pdf", [WEATHER, SALARY, LEAVE])
        results = engine.search("ish haqi qanday hisoblanadi")
        self.assertEqual((results[0].document, results[0].page), ("mehnat.pdf", 2))
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertIn("<mark>", results[0].snippet_html)

    def test_cyrillic_query_matches_latin_document(self):
        self._doc("mehnat.pdf", [WEATHER, SALARY, LEAVE])
        self.assertEqual(engine.search("йиллик таътил")[0].page, 3)

    def test_top_k_limit(self):
        self._doc("a.pdf", [SALARY] * 15)
        self.assertEqual(len(engine.search("ish haqi")), 10)

    def test_unready_documents_are_not_searched(self):
        doc = self._doc("a.pdf", [SALARY])
        Document.objects.filter(pk=doc.pk).update(status=Document.Status.PROCESSING)
        engine.invalidate()
        self.assertEqual(engine.search("ish haqi"), [])

    def test_empty_pdf_is_marked_error(self):
        doc = self._doc("bo'sh.pdf", [""])
        self.assertEqual(doc.status, Document.Status.ERROR)

    def test_blend(self):
        self.assertAlmostEqual(engine.blend(1.0, 0.5), 0.85)
        self.assertAlmostEqual(engine.blend(None, 0.42), 0.42)
        self.assertAlmostEqual(engine.blend(0.0, -0.2), 0.0)

    @mock.patch("search.views.indexer.enqueue")
    def test_upload_accepts_pdf_and_rejects_other_files(self, enqueue):
        pdf = ContentFile(make_pdf([SALARY]), name="ok.pdf")
        txt = ContentFile(b"hello", name="bad.pdf")
        self.client.post(reverse("upload"), {"files": [pdf, txt]})
        self.assertEqual(list(Document.objects.values_list("name", flat=True)), ["ok.pdf"])
        enqueue.assert_called_once()

    def test_delete_removes_chunks_and_fts_rows(self):
        from django.db import connection

        doc = self._doc("a.pdf", [SALARY, LEAVE])
        self.client.post(reverse("delete", args=[doc.pk]))
        self.assertFalse(Chunk.objects.exists())
        with connection.cursor() as cur:
            cur.execute("SELECT count(*) FROM search_chunk_fts")
            self.assertEqual(cur.fetchone()[0], 0)
        self.assertEqual(engine.search("ish haqi"), [])

    def test_status_api_and_home_render(self):
        self._doc("a.pdf", [SALARY])
        data = self.client.get(reverse("documents_status")).json()
        self.assertEqual(data["documents"][0]["status"], "ready")
        page = self.client.get(reverse("home"), {"q": "maosh hisoblash"})
        self.assertContains(page, "Moslik")
        self.assertContains(page, "Sahifa 1")

    def test_result_links_to_pdf_page(self):
        doc = self._doc("a.pdf", [WEATHER, SALARY])
        page = self.client.get(reverse("home"), {"q": "ish haqi hisoblash"})
        self.assertContains(page, f"{reverse('document_file', args=[doc.pk])}#page=2")
        pdf = self.client.get(reverse("document_file", args=[doc.pk]))
        self.assertEqual(pdf["Content-Type"], "application/pdf")
        self.assertIn("inline", pdf["Content-Disposition"])
        self.assertTrue(b"".join(pdf.streaming_content).startswith(b"%PDF-"))

    @mock.patch("search.views.indexer.enqueue")
    def test_duplicate_upload_is_rejected_even_if_renamed(self, enqueue):
        data = make_pdf([SALARY])
        self.client.post(reverse("upload"), {"files": [ContentFile(data, name="a.pdf")]})
        resp = self.client.post(reverse("upload"), {"files": [ContentFile(data, name="b.pdf")]}, follow=True)
        self.assertEqual(Document.objects.count(), 1)
        self.assertContains(resp, "avval")
        self.assertEqual(enqueue.call_count, 1)

    def test_evaluate_command_reports_metrics(self):
        import json
        from io import StringIO

        from django.core.management import call_command

        self._doc("mehnat.pdf", [WEATHER, SALARY, LEAVE])
        qfile = f"{TMP_MEDIA}/q.json"
        with open(qfile, "w", encoding="utf-8") as f:
            json.dump([{"query": "ish haqi hisoblash", "file": "mehnat", "pages": [2]}], f)
        out = StringIO()
        call_command("evaluate", qfile, stdout=out)
        self.assertIn("| dense only (bge-m3 cosine) | 100% | 100% | 100% | 1.00 |", out.getvalue())

    @override_settings(EMBEDDER_BACKEND="model", RERANK_ENABLED=True)
    def test_search_path_never_waits_for_a_loading_reranker(self):
        embeddings._reranker = None
        with mock.patch("search.embeddings.Reranker") as reranker_cls:
            self.assertIsNone(embeddings.get_reranker(wait=False))
            reranker_cls.assert_not_called()

    def test_restart_requeues_interrupted_documents_as_pending_in_upload_order(self):
        from search import indexer

        first = Document.objects.create(name="a.pdf", file=ContentFile(make_pdf([SALARY]), name="a.pdf"))
        second = Document.objects.create(name="b.pdf", file=ContentFile(make_pdf([LEAVE]), name="b.pdf"))
        Document.objects.filter(pk=first.pk).update(status=Document.Status.PROCESSING, pages_done=3)
        with (
            mock.patch.object(indexer, "_executor", None),
            mock.patch.object(indexer, "ThreadPoolExecutor") as pool,
            mock.patch.object(indexer.threading, "Thread"),
        ):
            indexer.start()
        submitted = [c.args[1] for c in pool.return_value.submit.call_args_list]
        self.assertEqual(submitted, [first.pk, second.pk])
        first.refresh_from_db()
        self.assertEqual((first.status, first.pages_done), (Document.Status.PENDING, 0))

    def test_repeated_query_is_served_from_cache_until_index_changes(self):
        self._doc("a.pdf", [SALARY, LEAVE])
        first = engine.search("ish haqi")
        with mock.patch.object(embeddings.FakeEmbedder, "encode", side_effect=AssertionError("not cached")):
            self.assertEqual(engine.search("ish haqi"), first)
        engine.invalidate()
        with mock.patch.object(embeddings.FakeEmbedder, "encode", side_effect=RuntimeError("recomputed")):
            with self.assertRaisesMessage(RuntimeError, "recomputed"):
                engine.search("ish haqi")

    def test_models_load_from_local_cache_before_network(self):
        calls = []

        def load(local):
            calls.append(local)
            if local:
                raise OSError("not cached")
            return "model"

        self.assertEqual(embeddings._cached_first(load), "model")
        self.assertEqual(calls, [True, False])
        calls.clear()
        self.assertEqual(embeddings._cached_first(lambda local: calls.append(local) or "cached"), "cached")
        self.assertEqual(calls, [True])
