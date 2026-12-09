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
    const messages = {
      embedder: "Qidiruv modeli yuklanmoqda (faqat birinchi ishga tushishda). Hujjatlar model tayyor bo'lgach indekslanadi.",
      reranker: "Aniqlashtiruvchi model yuklanmoqda (faqat birinchi ishga tushishda). Hozircha natijalar faqat vektor o'xshashligi bo'yicha saralanadi.",
      error: "Modelni yuklashda xatolik. Server loglarini tekshiring.",
    };
    const text =
      m.embedder === "error" ? messages.error
      : m.embedder === "loading" ? messages.embedder
      : m.reranker === "loading" ? messages.reranker
      : "";
    banner.hidden = !text;
    banner.textContent = text;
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

  // Upload drop zone: show chosen file names and enable the button only when files are picked.
  const input = document.getElementById("file-input");
  const zone = document.getElementById("dropzone");
  const zoneText = document.getElementById("dz-text");
  const uploadBtn = document.getElementById("upload-btn");
  const defaultText = zoneText.innerHTML;
  input.addEventListener("change", () => {
    const names = Array.from(input.files).map((f) => f.name);
    uploadBtn.disabled = names.length === 0;
    zoneText.textContent = names.length
      ? names.length === 1 ? names[0] : `${names.length} ta fayl tanlandi`
      : "";
    if (!names.length) zoneText.innerHTML = defaultText;
    zone.title = names.join("\n");
  });
  ["dragenter", "dragover"].forEach((e) => zone.addEventListener(e, () => zone.classList.add("drag")));
  ["dragleave", "drop"].forEach((e) => zone.addEventListener(e, () => zone.classList.remove("drag")));
  uploadBtn.form.addEventListener("submit", () => {
    uploadBtn.disabled = true;
    uploadBtn.textContent = "Yuklanmoqda…";
  });
})();
