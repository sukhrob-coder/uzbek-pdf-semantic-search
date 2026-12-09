import django.db.models.deletion
from django.db import migrations, models

import search.models


class Migration(migrations.Migration):
    initial = True
    dependencies = []

    operations = [
        migrations.CreateModel(
            name="Document",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("name", models.CharField(max_length=255)),
                ("file", models.FileField(upload_to=search.models.upload_path)),
                ("size", models.PositiveBigIntegerField(default=0)),
                ("status", models.CharField(choices=[("pending", "Navbatda"), ("processing", "Tayyorlanmoqda"), ("ready", "Qidiruvga tayyor"), ("error", "Xatolik")], default="pending", max_length=16)),
                ("pages_total", models.PositiveIntegerField(default=0)),
                ("pages_done", models.PositiveIntegerField(default=0)),
                ("ocr_pages", models.PositiveIntegerField(default=0)),
                ("chunks_count", models.PositiveIntegerField(default=0)),
                ("error", models.TextField(blank=True)),
                ("created", models.DateTimeField(auto_now_add=True)),
            ],
            options={"ordering": ["-created"]},
        ),
        migrations.CreateModel(
            name="Chunk",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("page", models.PositiveIntegerField()),
                ("text", models.TextField()),
                ("norm_text", models.TextField()),
                ("embedding", models.BinaryField()),
                ("document", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="chunks", to="search.document")),
            ],
            options={"indexes": [models.Index(fields=["document", "page"], name="search_chun_documen_9ab133_idx")]},
        ),
        # FTS5 table for lexical (BM25) search; rowid = Chunk.id.
        # A trigger removes the FTS row when a chunk is deleted (Django's CASCADE issues a plain SQL DELETE, so it fires).
        migrations.RunSQL(
            sql=[
                "CREATE VIRTUAL TABLE search_chunk_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2')",
                "CREATE TRIGGER search_chunk_fts_ad AFTER DELETE ON search_chunk BEGIN "
                "DELETE FROM search_chunk_fts WHERE rowid = old.id; END",
            ],
            reverse_sql=[
                "DROP TRIGGER IF EXISTS search_chunk_fts_ad",
                "DROP TABLE IF EXISTS search_chunk_fts",
            ],
        ),
    ]
