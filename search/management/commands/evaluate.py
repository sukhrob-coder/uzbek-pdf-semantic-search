"""Measure retrieval quality on a labelled query set and compare pipeline variants.

    python manage.py evaluate eval/queries.json [--details]

Each query lists the document (substring of the file name) and the page(s) that answer it.
A result counts as relevant when both match. Reported per variant:
  Hit@1 / Hit@3 / Hit@10  share of queries with a relevant result in the top 1 / 3 / 10
  MRR@10                  mean of 1/rank of the first relevant result (0 if none in top 10)
  latency                 mean seconds per query
"""

import json
import time

from django.core.management.base import BaseCommand

from search import embeddings, engine

VARIANTS = [
    ("dense only (bge-m3 cosine)", {"lexical": False, "rerank": False}),
    ("dense + rerank", {"lexical": False, "rerank": True}),
    ("dense + BM25 + rerank (default)", {"lexical": True, "rerank": True}),
]


def first_relevant_rank(results, item):
    for rank, r in enumerate(results, start=1):
        if item["file"].lower() in r.document.lower() and r.page in item["pages"]:
            return rank
    return None


class Command(BaseCommand):
    help = "Evaluate search quality (Hit@k, MRR) for several pipeline variants."

    def add_arguments(self, parser):
        parser.add_argument("queries_file")
        parser.add_argument("--details", action="store_true", help="print the rank of every query")

    def handle(self, queries_file, details, **opts):
        with open(queries_file, encoding="utf-8") as f:
            items = json.load(f)
        variants = VARIANTS if embeddings.get_reranker() else VARIANTS[:1]
        embeddings.get_embedder()
        engine.search("warm up")

        rows = []
        for name, kwargs in variants:
            ranks, elapsed = [], 0.0
            for item in items:
                t0 = time.perf_counter()
                results = engine.search(item["query"], **kwargs)
                elapsed += time.perf_counter() - t0
                rank = first_relevant_rank(results, item)
                ranks.append(rank)
                if details:
                    top = results[0] if results else None
                    got = f"{top.document[:30]} p{top.page} {top.score:.0%}" if top else "-"
                    self.stdout.write(f"  [{name[:12]}] rank={rank or '-':>2}  {item['query'][:55]:<55} top1: {got}")
            n = len(items)
            rows.append(
                (
                    name,
                    sum(1 for r in ranks if r == 1) / n,
                    sum(1 for r in ranks if r and r <= 3) / n,
                    sum(1 for r in ranks if r) / n,
                    sum(1 / r for r in ranks if r) / n,
                    elapsed / n,
                )
            )

        self.stdout.write(f"\n{len(items)} queries\n")
        self.stdout.write("| Variant | Hit@1 | Hit@3 | Hit@10 | MRR@10 | s/query |")
        self.stdout.write("|---|---|---|---|---|---|")
        for name, h1, h3, h10, mrr, lat in rows:
            self.stdout.write(f"| {name} | {h1:.0%} | {h3:.0%} | {h10:.0%} | {mrr:.2f} | {lat:.1f} |")
