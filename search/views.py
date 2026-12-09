import hashlib
import logging
import time

from django.conf import settings
from django.contrib import messages
from django.http import FileResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from . import embeddings, engine, indexer
from .models import Document

log = logging.getLogger(__name__)

MAX_QUERY_LEN = 500


def _status_payload():
    docs = list(Document.objects.all())
    return {
        "documents": [d.as_dict() for d in docs],
        "models": embeddings.state,
        "all_ready": all(d.status in (Document.Status.READY, Document.Status.ERROR) for d in docs),
    }


@require_GET
def home(request):
    query = request.GET.get("q", "").strip()[:MAX_QUERY_LEN]
    results, elapsed = None, None
    if query:
        t0 = time.perf_counter()
        results = engine.search(query)
        elapsed = time.perf_counter() - t0
        log.info("query=%r results=%s took=%.2fs", query, len(results), elapsed)
    docs = Document.objects.all()
    return render(
        request,
        "search/index.html",
        {
            "query": query,
            "results": results,
            "elapsed": elapsed,
            "documents": docs,
            "has_ready": any(d.status == Document.Status.READY for d in docs),
            "ready_count": sum(d.status == Document.Status.READY for d in docs),
            "status": _status_payload(),
            "max_size_mb": settings.MAX_PDF_SIZE_MB,
        },
    )


def _sha256(upload):
    """Content hash so the same PDF uploaded twice (even renamed) is not indexed twice."""
    h = hashlib.sha256()
    for block in upload.chunks():
        h.update(block)
    upload.seek(0)
    return h.hexdigest()


@require_POST
def upload(request):
    files = request.FILES.getlist("files")
    if not files:
        messages.error(request, "Fayl tanlanmadi.")
        return redirect("home")
    limit = settings.MAX_PDF_SIZE_MB * 1024 * 1024
    for f in files:
        head = f.read(5)
        f.seek(0)
        if not f.name.lower().endswith(".pdf") or head != b"%PDF-":
            messages.error(request, f"«{f.name}» PDF fayl emas.")
            continue
        if f.size > limit:
            messages.error(request, f"«{f.name}» juda katta (maksimal {settings.MAX_PDF_SIZE_MB} MB).")
            continue
        digest = _sha256(f)
        existing = Document.objects.filter(sha256=digest).first()
        if existing:
            messages.error(request, f"«{f.name}» avval «{existing.name}» nomi bilan yuklangan.")
            continue
        doc = Document.objects.create(name=f.name[:255], file=f, size=f.size, sha256=digest)
        indexer.enqueue(doc.pk)
        messages.success(request, f"«{f.name}» yuklandi va navbatga qo'yildi.")
    return redirect("home")


@require_POST
def delete(request, pk):
    doc = get_object_or_404(Document, pk=pk)
    name = doc.name
    doc.file.delete(save=False)
    doc.delete()  # chunks cascade; the FTS trigger cleans the lexical index
    engine.invalidate()
    messages.success(request, f"«{name}» o'chirildi.")
    return redirect("home")


@require_GET
def document_file(request, pk):
    """Serve the original PDF inline; the browser's viewer honours the #page=N fragment."""
    doc = get_object_or_404(Document, pk=pk)
    return FileResponse(doc.file.open("rb"), content_type="application/pdf", filename=doc.name, as_attachment=False)


@require_GET
def documents_status(request):
    return JsonResponse(_status_payload())
