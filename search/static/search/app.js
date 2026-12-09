// Renders per-document status and polls the server until every document is ready/failed.
(function () {
  const POLL_MS = 3000;
  let wasBusy = false;

  function label(d) {
    switch (d.status) {
      case "ready":
        return `✓ Qidiruvga tayyor · ${d.pages_total} sahifa, ${d.chunks} bo'lak` +
          (d.ocr_pages ? ` · OCR: ${d.ocr_pages} sahifa` : "");
      case "processing":
        return d.pages_total
          ? `⏳ Tayyorlanmoqda… ${d.pages_done}/${d.pages_total} sahifa`
          : "⏳ Tayyorlanmoqda…";
      case "pending":
        return "… Navbatda";
      default:
        return `✕ Xatolik: ${d.error || "noma'lum"}`;
    }
  }

  function render(data) {
    const byId = new Map(data.documents.map((d) => [String(d.id), d]));
    document.querySelectorAll(".doc-item").forEach((li) => {
      const d = byId.get(li.dataset.id);
      if (!d) return;
      const el = li.querySelector("[data-status]");
      el.textContent = label(d);
      el.className = `doc-status st-${d.status}`;
      if (d.status === "processing" && d.pages_total) {
        el.style.setProperty("--p", `${Math.round((100 * d.pages_done) / d.pages_total)}%`);
      }
    });

    const banner = document.getElementById("model-banner");
    const m = data.models;
    if (m.embedder === "loading" || m.reranker === "loading") {
      banner.hidden = false;
      banner.textContent =
        "Til modellari yuklanmoqda (birinchi ishga tushishda bir necha daqiqa olishi mumkin)…";
    } else if (m.embedder === "error") {
      banner.hidden = false;
      banner.textContent = "Modelni yuklashda xatolik. Server loglarini tekshiring.";
    } else {
      banner.hidden = true;
    }
    return !data.all_ready || m.embedder === "loading" || m.reranker === "loading";
  }

  async function poll() {
    try {
      const res = await fetch(window.STATUS_URL, { cache: "no-store" });
      const data = await res.json();
      const busy = render(data);
      // A document finished while the user was waiting: refresh to show the new state.
      if (wasBusy && !busy && data.documents.length) location.reload();
      wasBusy = busy;
      if (busy) setTimeout(poll, POLL_MS);
    } catch (e) {
      setTimeout(poll, POLL_MS * 2);
    }
  }

  const initial = JSON.parse(document.getElementById("initial-status").textContent);
  wasBusy = render(initial);
  if (wasBusy) setTimeout(poll, POLL_MS);
})();
