// Optional, pre-recorded examples. No inference or matching rules live here.
const modelGallery = (() => {
  const tr = (zh, en) => (locale.en() ? en : zh);
  const seen = new Map();
  const entries = JSON.parse(
    document.getElementById("galleryIndex").textContent,
  );
  let catalog;
  async function gallery(i, old = null) {
    try {
      if (!catalog) {
        const stream = new Blob([
          Uint8Array.from(atob($("galleryData").textContent), (c) =>
            c.charCodeAt(0),
          ),
        ])
          .stream()
          .pipeThrough(new DecompressionStream("gzip"));
        catalog = await new Response(stream).json();
      }
      const record = catalog[i].record;
      if (!seen.has(i)) {
        check(record);
        seen.set(i, records.length);
        records.push(record);
        options();
      }
      selectFile(seen.get(i));
      if (old) tensorDiff.go(old);
    } catch (e) {
      notify(String(e));
    }
  }
  function init() {
    const cards = entries.map((item, i) => [
      esc(item.title),
      esc(tr(item.zh, item.en)),
      String(i + 1).padStart(2, "0"),
    ]);
    $("gxList").innerHTML = cards
      .map(
        ([name, sub, id], i) =>
          '<button data-gx="' +
          i +
          '"><span>' +
          id +
          "　" +
          sub +
          "</span><b>" +
          name +
          "</b><i>↗</i></button>",
      )
      .join("");
    $("gxList").onclick = (ev) => {
      const el = ev.target.closest("[data-gx]");
      if (el) gallery(+el.dataset.gx);
    };
  }

  function description(report) {
    const activeExample = Array.from(seen).find(
      ([_, i]) => records[i].diff === report,
    )?.[0];
    if (entries[activeExample]?.swap != null) {
      return (
        '<div class="dxCase">' +
        esc(catalog[activeExample][locale.en() ? "en" : "zh"]) +
        '<button class="dxWide" data-action="swap">' +
        esc(tr(...entries[activeExample].action)) +
        " ↗</button></div>"
      );
    }

    return "";
  }
  function swap(report, key) {
    const activeExample = Array.from(seen).find(
      ([_, i]) => records[i].diff === report,
    )?.[0];
    if (entries[activeExample]?.swap != null)
      gallery(entries[activeExample].swap, key);
  }
  document.addEventListener("DOMContentLoaded", init);
  return { init, description, swap };
})();
