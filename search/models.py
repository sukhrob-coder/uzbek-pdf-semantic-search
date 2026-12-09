import uuid

from django.db import models


def upload_path(instance, filename):
    return f"docs/{uuid.uuid4().hex}.pdf"


class Document(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Navbatda"
        PROCESSING = "processing", "Tayyorlanmoqda"
        READY = "ready", "Qidiruvga tayyor"
        ERROR = "error", "Xatolik"

    name = models.CharField(max_length=255)
    file = models.FileField(upload_to=upload_path)
    size = models.PositiveBigIntegerField(default=0)
    sha256 = models.CharField(max_length=64, blank=True, db_index=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    pages_total = models.PositiveIntegerField(default=0)
    pages_done = models.PositiveIntegerField(default=0)
    ocr_pages = models.PositiveIntegerField(default=0)
    chunks_count = models.PositiveIntegerField(default=0)
    error = models.TextField(blank=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created"]

    def __str__(self):
        return self.name

    def as_dict(self):
        return {
            "id": self.pk,
            "name": self.name,
            "status": self.status,
            "status_label": self.get_status_display(),
            "pages_total": self.pages_total,
            "pages_done": self.pages_done,
            "ocr_pages": self.ocr_pages,
            "chunks": self.chunks_count,
            "error": self.error,
            "size": self.size,
        }


class Chunk(models.Model):
    """A text passage from a single page of a document, plus its embedding."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    page = models.PositiveIntegerField()
    text = models.TextField()  # original text (for display)
    norm_text = models.TextField()  # normalized, transliterated to Latin (for search)
    embedding = models.BinaryField()  # float32, L2-normalized

    class Meta:
        indexes = [models.Index(fields=["document", "page"])]

    def __str__(self):
        return f"{self.document_id}:p{self.page}"
