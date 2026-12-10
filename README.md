# Uzbek PDF Semantic Search

A Django web app that finds **where** in a set of Uzbek PDF documents a piece of information is,
even when the query uses different words than the document
(e.g. the query *"xodim uzoq kasal bo'lsa beriladigan pul yordami"* finds the page about
*"moddiy yordam … xodim o'n kundan ortiq kasal bo'lganda"*, although "pul yordami" never appears there).

- Upload PDFs, watch each file's indexing progress, delete files you no longer need.
- Type a word, phrase or sentence; get the **10 closest passages** with file name, page number,
  the passage itself and a **similarity percentage**, best match first.
- Runs fully offline after the first start: open-source models, no API keys, no paid services.
- UI is in Uzbek; Latin and Cyrillic Uzbek are both supported (queries and documents).
- Each result links to the original PDF opened at that page.

![Search results](docs/screenshots/01-ortacha-oylik.png)

---

## 1. Running it

Requirements: Linux with Docker (Compose v2), **~6 GB free RAM**, ~7 GB disk. No GPU needed.

```bash
git clone https://github.com/sukhrob-coder/uzbek-pdf-semantic-search.git && cd uzbek-pdf-semantic-search
docker compose up -d --build
```

Open **http://localhost:8000** (or `http://<server-ip>:8000`).

- The first start downloads two models (~4.5 GB) into the `models` Docker volume; a yellow banner
  is shown in the UI until they are loaded. Later starts reuse the volume.
- Uploaded files and the SQLite database live in `./data`, so they survive restarts/rebuilds.
- Low on RAM? `RERANK_ENABLED=0 docker compose up -d` disables the reranker (~2.5 GB less RAM,
  lower ranking quality; similarity is then plain cosine).
- Different port: `PORT=8080 docker compose up -d`.
- Tests: `docker compose run --rm -e EMBEDDER_BACKEND=fake web python manage.py test`
- Quality evaluation (after the sample PDFs are uploaded):
  `docker compose exec web python manage.py evaluate eval/queries.json --details`

### Hardware and speed
Everything runs on CPU. Measured on the laptop used for development (Intel Celeron N4020: 2 cores,
no AVX2, ~2 GB free RAM, so the models partly lived in swap):

| Step | Time on that laptop |
|---|---|
| Indexing | ~12 s per chunk (~2 chunks per page) |
| One search with reranking, while indexing runs in the background | ~13 min (first time); repeated query: instant (cache) |

That machine is far below the target: on a normal server CPU (4+ cores with AVX2, 8+ GB RAM) PyTorch
uses vectorised kernels and nothing is swapped, so both steps are expected to be many times faster.
I could not measure a server, so no number is claimed here. On weak hardware use
`RERANK_ENABLED=0` (much faster search, somewhat lower ranking quality).

Logs: `docker compose logs -f web`. Stop: `docker compose down` (add `-v` to also delete the downloaded models).

---

## 2. Approach and why

```
upload ─► extract text per page ─► clean + normalize ─► chunk (per page) ─► embed (bge-m3) ─► SQLite + FTS5
           (PyMuPDF, OCR fallback)  (apostrophes,       (~700 chars,        (1024-d vectors)
                                     Cyrillic→Latin)     150 overlap)

query ─► normalize ─► dense top-40 (cosine) ∪ lexical top-20 (BM25) ─► cross-encoder rerank ─► top-10
```

### Models
| Role | Model | Why |
|---|---|---|
| Retrieval (bi-encoder) | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | Strongest open multilingual embedding model of its size; trained on 100+ languages including Uzbek, handles long passages (8k tokens), MIT license. Smaller options (multilingual-e5-small/base) are faster but have less capacity for a low-resource language; quality was prioritised as the task asks. |
| Reranking (cross-encoder) | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Reads query and passage *together*, so it judges "does this passage answer the question" far better than comparing two independent vectors. Same multilingual backbone as bge-m3. |

Embeddings compress a passage into one vector, so they're good at *recall* (getting the right
passage into the top 40) but imprecise at the very top. The cross-encoder is too slow to run over
every chunk but cheap over ~50 candidates — the classic retrieve-then-rerank setup.

### Why also lexical (BM25) candidates
Dense models sometimes under-rank exact matches: article numbers ("257-modda"), names, rare terms.
SQLite's built-in **FTS5** gives BM25 for free. Uzbek is agglutinative
(*hisob → hisoblash, hisoblanadi, hisoblab*), so each query word is matched by a **5-letter stem
prefix** (`"hisob"*`), stop-words (*qanday, nima, uchun…*) removed. Lexical hits only add
candidates; the final order is decided by the reranker.

### Uzbek-specific text normalization (`search/text.py`)
Real Uzbek PDFs are messy, and these fixes matter more than any model choice:
- **Apostrophes**: `oʻ o‘ o’ o' o\`` (and the same for gʻ and the tutuq belgisi) are all mapped to one character.
- **Cyrillic → Latin** transliteration (with the *е → ye* rule), so a Latin query finds a
  Cyrillic document and vice versa. This also repairs Latin text with **Cyrillic look-alike letters**
  (one test book writes "kоmmunikatsiоn" with Cyrillic "о"), which would otherwise be different tokens.
- Words hyphenated across line breaks are joined; soft hyphens removed.
- **Broken text layers**: one test PDF writes `qo4shimcha`, `bo4lmagan` (a "4" instead of the
  apostrophe) and `0'zbekiston` (zero instead of O); both patterns are repaired.
- The original text is kept for display; the normalized copy is used for embedding/BM25.

### Chunking
Inside each page, sentence-aware windows of ~700 characters with ~150 characters of overlap.
Chunks never cross a page boundary, so **the page number of every result is exact**. ~700 chars
(~150–250 tokens) is small enough for a precise snippet and big enough to carry context; overlap
keeps a sentence that straddles a boundary findable.

**Section headings travel with the chunk.** Headings are detected (`257-modda. …`, `1-MAVZU: …`,
`II BOB`, short ALL-CAPS lines; wrapped titles merged) and the heading in effect is prepended to the
text that is embedded, indexed and reranked, also across page breaks. A passage in the middle of an
article about average pay rarely repeats "o'rtacha ish haqi", but with its heading it is still found
by that topic. The snippet shown to the user is unchanged.

### Storage and infrastructure
- **SQLite** (WAL mode): zero setup, one file. 7 docs × 100 pages ≈ 3–5k chunks, so embeddings are
  stored as float32 blobs and searched by **exact brute-force cosine** over an in-memory NumPy
  matrix (~20 MB, ~1 ms). A vector database (pgvector, FAISS, Qdrant) would add a service and
  approximation without any benefit at this size.
- **Background indexing** runs in a single worker thread inside the web process (no Celery/Redis):
  one document at a time, per-page progress shown in the UI, interrupted jobs re-queued on restart.
  Gunicorn uses **1 worker × 4 threads** so each model is loaded into RAM once.
- **Scanned PDFs**: a page with almost no text layer is rendered at 300 dpi and OCR'd with
  Tesseract (`uzb` + `uzb_cyrl`).
- **Docker**: one image with CPU-only PyTorch and Tesseract; `docker compose up` is the whole install.
- **Duplicates**: uploads are hashed (SHA-256); the same file uploaded again, even renamed, is refused.
- **Cache**: the last 128 queries are cached until a document is added or deleted (reranking is the
  expensive part on CPU).
- **Quality checks**: 38 unit/end-to-end tests run without downloading models (a hashing fake
  embedder), plus `ruff` and the Docker build in GitHub Actions. `eval/queries.json` holds 27
  paraphrased queries labelled with the file and page that answers them; `manage.py evaluate`
  reports Hit@1/3/10 and MRR for three variants (dense only / + reranker / + BM25) to show what each
  stage contributes.

---

## 3. How the similarity percentage is computed

For each candidate passage:

- `cos` — cosine similarity between the bge-m3 vectors of the query and the passage (vectors are
  L2-normalized, so it is a dot product).
- `r` — the cross-encoder's relevance probability, `sigmoid(logit)` ∈ [0, 1].

```
similarity = 0.7 · r + 0.3 · max(cos, 0)          shown as round(100 · similarity) %
```

Results are **sorted by this same number**, so the percentages always decrease down the list.

Why a blend: the reranker is the most accurate signal, but its probabilities are nearly binary
(good passages ≈ 0.9–1.0, others ≈ 0.0–0.1), which would make the top-10 look like "99, 98, 3, 2, 1…".
Mixing in 30 % cosine keeps the scale graded and still meaningful when the reranker is unsure.
In the test runs below, bge-m3 cosines of all top-10 passages fell between 0.50 and 0.70, so cosine
alone barely separates the answer from its neighbours. The reranker does: the passages that actually
answer the query scored 78–89 %, related passages from the same article 30–60 %, and passages the
reranker rejects bottom out at ~15–20 % (just the `0.3 · cos` part).
Hover over a percentage in the UI to see both components. With `RERANK_ENABLED=0`, similarity = cosine.

---

## 4. Test queries and results

Corpus at the time of testing (the other documents were still in the indexing queue on the test
laptop): **Mehnat kodeksi** (Labor Code, articles 195–330, 49 pages), **Xalq banki tarmoq jamoa
kelishuvi 2025** (a bank's collective agreement, 26 pages) and **Xorijliklar uchun o'zbek tili**
(an Uzbek course for foreigners with Russian/English/Turkish translations, 100 pages) — 640 chunks.
Sources are listed in [samples/SOURCES.md](samples/SOURCES.md).

The queries are deliberately worded **differently from the documents** (colloquial words, a question
instead of a legal phrase, Cyrillic script). "Expected" is the passage a person would want; the
search was run once with reranking on, results copied as shown.

| # | Query | Expected answer | Top 1 | Correct passage at |
|---|---|---|---|---|
| 1 | o'rtacha oylik qanday hisoblab chiqiladi | Labor Code art. 257, calculating average wage (p. 22–24) | Mehnat kodeksi p. 23 — **89 %** | 1 (9 of top 10 are art. 257) |
| 2 | kechasi ishlagani uchun qo'shimcha pul | Labor Code: pay for night work ("tungi vaqtdagi ish", p. 26) | Mehnat kodeksi p. 26 — **78 %** | 1 |
| 3 | ta'til o'rniga pul olsa bo'ladimi | Labor Code art. 234, replacing leave with monetary compensation (p. 14) | Mehnat kodeksi p. 14 — **44 %** | 1 |
| 4 | xodim uzoq kasal bo'lsa beriladigan pul yordami | Bank agreement §74, material aid when an employee is ill >10 days (p. 12) | Xalq banki p. 12 — **85 %** | 1 |
| 5 | salom berish va xayrlashish iboralari | Course lesson 2 "Salomlashish–xayrlashish" (p. 21–22) | Xorijliklar uchun o'zbek tili p. 22 — **79 %** | 1 and 2 |
| 6 | касал бўлган ходимга моддий ёрдам *(Cyrillic)* | Same as #4 | Xalq banki p. 12 — **89 %** | 1 |

### 1. "o'rtacha oylik qanday hisoblab chiqiladi" — *how is the average monthly pay calculated*

The document never says "o'rtacha oylik … hisoblab chiqiladi" as a phrase; it says
"o'rtacha ish haqi … hisoblab chiqariladi". Nine of the ten results come from article 257.

| % | File | Page | Passage starts |
|---|---|---|---|
| 89 | Mehnat kodeksi | 23 | Toʻliq boʻlmagan kalendar oydagi ish kunlarining soni … ish kunlarining oʻrtacha oylik soniga (25,3) boʻlish … |
| 88 | Mehnat kodeksi | 23 | Agar hisob-kitob davrining bir oyi … toʻliq ishlab berilmagan … |
| 82 | Mehnat kodeksi | 24 | … xodimning oʻrtacha oylik ish haqi qonunchilikda belgilangan … |
| 74 | Mehnat kodeksi | 22 | … Oʻrtacha ish haqini hisoblab chiqarish uchun … |
| 56 | Mehnat kodeksi | 23 | Oʻrtacha soatlik ish haqi … |
| 53 · 50 · 45 · 40 | Mehnat kodeksi | 23 | other parts of art. 257 (excluded periods, which payments count) |
| 37 | Mehnat kodeksi | 47 | 324-modda … yoʻqotilgan ish haqining oʻrnini qoplash … oylik toʻlovlar |

![Query 1](docs/screenshots/01-ortacha-oylik.png)

### 2. "kechasi ishlagani uchun qo'shimcha pul" — *extra money for working at night*

"Kechasi" (at night) and "qo'shimcha pul" (extra money) are everyday words; the law says
"tungi vaqtdagi ish uchun … qoʻshimcha toʻlov". The top hit is exactly that paragraph.

| % | File | Page | Passage |
|---|---|---|---|
| 78 | Mehnat kodeksi | 26 | … Tungi vaqtdagi, shuningdek koʻp smenali rejimdagi ish uchun ish haqiga doir qoʻshimcha toʻlovning aniq miqdori … |
| 61 | Mehnat kodeksi | 21 | Ish haqiga qoʻshimcha toʻlov … (definition of extra payments) |
| 37 | Xalq banki | 11 | … qo‘shimcha haq summasi … |
| 33–29 | Mehnat kodeksi | 4, 21, 25, 32, 24 | overtime pay (art. 262), extra breaks, guaranteed extra payments — related, not the answer |

![Query 2](docs/screenshots/02-tungi-ish.png)

### 3. "ta'til o'rniga pul olsa bo'ladimi" — *can I get money instead of a vacation?*

A spoken-style yes/no question. The right article is found and ranked first, but with a modest
score — see section 5, "colloquial questions".

| % | File | Page | Passage |
|---|---|---|---|
| 44 | Mehnat kodeksi | 14 | 234-modda. Har yilgi mehnat taʼtilini pulli kompensatsiya bilan almashtirish … |
| 38 | Mehnat kodeksi | 14 | Pulli kompensatsiya toʻlashda yakshanba kuni inobatga olinmaydi … (same article) |
| 34 · 32 | Mehnat kodeksi | 16 | social leave … "pulli kompensatsiya bilan almashtirishga yoʻl qoʻyilmaydi" |
| 28 | Mehnat kodeksi | 14 | 233-modda. … taʼtilda boʻlgan vaqti uchun oʻrtacha ish haqi toʻlash |
| 19–17 | Mehnat kodeksi / Xalq banki | 15, 25, 12, 6 | other leave types — rejected by the reranker (r < 0.03) |

![Query 3](docs/screenshots/03-tatil-kompensatsiya.png)

### 4. "xodim uzoq kasal bo'lsa beriladigan pul yordami" — *money help for an employee who is ill for a long time*

The bank agreement says "moddiy yordam … o'n kundan ortiq kasal bo'lganda"; neither "uzoq" nor
"pul yordami" appears there.

| % | File | Page | Passage |
|---|---|---|---|
| 85 | Xalq banki | 12 | 74. … xodimlarga quyidagi moddiy yordamlar … (includes illness over 10 days) |
| 57 | Xalq banki | 13 | … vaqtinchalik mehnat qobiliyatini yo‘qotganda oylik ish haqining … |
| 51 · 41 | Mehnat kodeksi | 47 | art. 323, 322 — payments for harm to an employee's health |
| 41–31 | Xalq banki / Mehnat kodeksi | 13, 36, 12, 22, 47 | sick-leave pay, related compensations |

![Query 4](docs/screenshots/04-kasallik-yordam.png)

### 5. "salom berish va xayrlashish iboralari" — *phrases for saying hello and goodbye*

Works on a completely different document type (a language textbook with four languages per page).

| % | File | Page | Passage |
|---|---|---|---|
| 79 | Xorijliklar uchun o'zbek tili | 22 | dialogue exercise: "O‘zingiz yaxshimisiz? … men ketishim kerak …" |
| 79 | Xorijliklar uchun o'zbek tili | 21 | 2. SALOMLASHISH-XAYRLASHISH … Assalomu alaykum … |
| 72 | Xorijliklar uchun o'zbek tili | 24 | Ismingiz nima? Tanishganimdan xursandman … |
| 57 · 54 | Xorijliklar uchun o'zbek tili | 22, 23 | exercises of the same lesson |
| 17–15 | various | 25, 90, 26, 21, 19 | rejected by the reranker |

![Query 5](docs/screenshots/05-salomlashish.png)

### 6. "касал бўлган ходимга моддий ёрдам" — *Cyrillic query, Latin documents*

The query is transliterated to Latin before BM25, and bge-m3 handles both scripts, so the same
passage as in query 4 comes first — with an even higher score, because "moddiy yordam" now matches.

| % | File | Page | Passage |
|---|---|---|---|
| 89 | Xalq banki | 12 | 74. … moddiy yordamlar … |
| 70 | Mehnat kodeksi | 46 | employer's liability for harm during work duties |
| 69 | Xalq banki | 13 | … vaqtinchalik mehnat qobiliyatini yo‘qotganda … |
| 62–51 | Mehnat kodeksi / Xalq banki | 47, 48, 36, 13 | art. 322–325, 291 — health-damage payments |

![Query 6](docs/screenshots/06-kirill-sorov.png)

### What the tests show

- In all 6 queries the expected passage is **rank 1**, although none of the queries copies the
  document's wording.
- Scores drop sharply after the real answers (e.g. 79 → 57 → 17 in query 5): the reranker cleanly
  separates "answers the question" from "same topic".
- The weakest case is query 3: correct rank, but only 44 %.

A larger labelled set (27 queries, Hit@1/3/10 and MRR, with and without BM25/reranker) is in
[eval/queries.json](eval/queries.json) and runs with
`docker compose exec web python manage.py evaluate eval/queries.json`. It was not run in full on the test laptop
because each reranked query took ~10 minutes there (see *Hardware and speed*).

---

## 5. Where it works poorly and how to improve it

| Case | Why it fails | How to improve |
|---|---|---|
| **Weak or no-AVX2 CPU** | bge-m3 (568M params) + a reranker of the same size are heavy for CPU; see the timings above. | Export both models to ONNX Runtime with int8 quantization (2–4× faster, ¼ of the RAM); rerank fewer candidates (e.g. 20); or use a GPU. A smaller embedder (multilingual-e5-small) is an option for very weak servers, at some cost in quality. |
| **Colloquial questions** ("ta'til o'rniga pul olsa bo'ladimi", query 3) | The reranker sees a spoken yes/no question against formal legal text ("pulli kompensatsiya bilan almashtirish"); it still ranks the right article first but is unsure (r = 0.38 → 44 %). | Rewrite the query into document style before reranking (a small local LLM, or a synonym list: pul ↔ pulli kompensatsiya, kechasi ↔ tungi vaqt), or fine-tune the reranker on Uzbek question–passage pairs. |
| **One- or two-word queries** ("tanaffus", "mukofot") | A single word gives the embedding little meaning to work with; ranking then leans on BM25 and on the reranker guessing the intent. | Query expansion with a small Uzbek synonym list (maosh ↔ ish haqi ↔ oylik), or show "did you mean" suggestions from document headings. |
| **Answer spread over several pages or a list** ("ta'tilning barcha turlari") | Each result is one ~700-char chunk, so the user gets fragments, not the whole list. | Parent-document retrieval (return the whole article/section the chunk belongs to), or group hits by heading. |
| **Tables, formulas, multi-column layouts** | PyMuPDF text order can interleave columns; table cells lose their headers, so numbers lose context. | Layout-aware extraction (e.g. `pdfplumber` tables, Docling) and turning table rows into sentences before embedding. |
| **Scanned PDFs** | Tesseract's Uzbek models make character errors, especially with oʻ/gʻ and on low-quality scans; OCR is also slow. | Image pre-processing (deskew, binarise), a stronger OCR model, and the same glyph-repair rules applied to OCR output. |
| **Other broken text layers** | Only the two patterns seen in the tests are repaired; others remain (e.g. "rn" read as "m": `lavozimlami`). | Dictionary-based correction against an Uzbek word list. |
| **Mixed-language pages** (the language course has Russian/English/Turkish translations side by side) | Chunks mix four languages; matching still works across languages, but snippets are noisy. | Detect language per line and keep only Uzbek lines for embedding (keep all for display). |
| **The percentage is not a calibrated probability** | It is comparable within one query, not across queries: 60 % for one query is not the "same quality" as 60 % for another. | Calibrate the blend on a labelled set (e.g. isotonic regression on `eval/queries.json`-style data). |
| **Scale** | One process, one indexing thread, brute-force search: fine for tens of documents, not for tens of thousands. | Separate worker process/queue for indexing, and an ANN index (FAISS / pgvector HNSW) beyond ~100k chunks. |
| **Heading heuristic** | Any short ALL-CAPS line counts as a heading (e.g. an anthem title), which can attach a wrong topic to the next chunks. | Use font size/bold information from the PDF instead of capitalisation. |

---

## Project layout

```
config/            Django settings / urls
search/
  text.py          normalization, transliteration, chunking, FTS query building
  extract.py       PyMuPDF per-page text + Tesseract OCR fallback
  embeddings.py    bge-m3 / reranker singletons (+ FakeEmbedder for tests)
  indexer.py       background indexing thread
  engine.py        hybrid retrieval, reranking, scoring, highlighting
  views.py         upload / delete / search / status API
  templates/, static/   Uzbek UI (status polling every 3 s)
  tests/           unit + end-to-end tests (no model download needed)
  management/commands/evaluate.py   Hit@k / MRR evaluation of pipeline variants
eval/queries.json  27 labelled test queries
scripts/           lex.uz → PDF converter
samples/SOURCES.md where the test PDFs come from (the PDFs themselves are not committed)
```
