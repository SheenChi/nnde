// A shape record is attached only when the observed module invocation is unique.
const forwardView = (() => {
  let rows = [],
    byCall = new Map(),
    jump = new Map();
  const fmt = (a) => (a.length ? a.join("×") : "标量");
  const list = (a) =>
    a.map((x) => "<code>" + esc(fmt(x)) + "</code>").join("<br>") || "—";
  const changed = (r) =>
    r.inputs.length &&
    r.outputs.length &&
    fmt(r.inputs[0]) !== fmt(r.outputs[0]);
  function description(f) {
    const audio = f.notes.find((n) => n.startsWith("音频有效长度"));
    if (audio) return audio.replace("音频有效长度 ", "") + " 有效";
    const tokens = f.inputs.input_ids?.[1];
    return tokens
      ? tokens + " tokens"
      : Object.values(f.inputs).map(fmt).join(" / ");
  }
  function option(d) {
    return (
      (d.forward.assumptions?.length
        ? "[" + explorer.title(d.forward) + "] "
        : "") +
      (d.registrationOnly
        ? locale.en()
          ? "[Structure] "
          : "[仅结构] "
        : d.blocked || d.failure
          ? locale.en()
            ? "[Partial] "
            : "[部分] "
          : "") +
      d.name.split("/").at(-1) +
      " · " +
      description(d.forward)
    );
  }
  function bind() {
    $("shapes").hidden = !D.forward;
    rows = [];
    byCall.clear();
    jump.clear();
    if (!D.forward) return;
    rows = D.forward.rows;
    const modules = new Map(architecture.mods.map((m) => [m.path, m]));
    const groups = new Map();
    rows.forEach((r, i) => {
      if (!groups.has(r.path)) groups.set(r.path, []);
      groups.get(r.path).push(i);
    });
    for (const [path, indices] of groups) {
      const m = modules.get(path);
      const calls =
        m?.instances.filter(
          (c) => c.method === "forward" && callNodes.has(c.id),
        ) || [];
      if (calls.length !== indices.length) continue;
      calls
        .sort((a, b) => a.end - b.end || b.id - a.id)
        .forEach((c, j) => {
          jump.set(indices[j], c);
          byCall.set(c.id, rows[indices[j]]);
        });
    }
    $("shapeSearch").value = "";
    $("onlyChanges").checked = false;
    $("shapes").onclick = () => {
      $("shapeTitle").textContent = D.name + " · 前向形状";
      render();
      $("shapeDialog").showModal();
      $("shapeSearch").focus();
    };
    $("shapeClose").onclick = () => $("shapeDialog").close();
    $("shapeSearch").oninput = render;
    $("onlyChanges").onchange = render;
    $("shapeBody").onclick = (e) => {
      const b = e.target.closest("[data-hop]");
      if (!b) return;
      const c = jump.get(+b.dataset.hop);
      $("shapeDialog").close();
      reveal(callNodes.get(c.id));
      architecture.focusTree(c.m);
      showPanel();
    };
  }
  function render() {
    const q = $("shapeSearch").value.trim().toLowerCase();
    const items = rows
      .map((r, i) => [r, i])
      .filter(
        ([r]) =>
          (r.path + " " + r.kind).toLowerCase().includes(q) &&
          (!$("onlyChanges").checked || changed(r)),
      );
    $("shapeCount").textContent =
      items.length + " / " + rows.length + " 次调用";
    $("shapeBody").innerHTML = items
      .map(
        ([r, i]) =>
          "<tr><td>" +
          (i + 1) +
          "</td><td><button " +
          (jump.has(i) ? 'data-hop="' + i + '"' : "disabled") +
          ">" +
          esc(r.path || "模型入口") +
          "</button><small>" +
          esc(r.kind) +
          "</small></td><td>" +
          list(r.inputs) +
          '</td><td class="' +
          (changed(r) ? "changed" : "") +
          '">' +
          list(r.outputs) +
          "</td></tr>",
      )
      .join("");
    $("shapeScroll").scrollTop = 0;
  }
  function title(n) {
    if (n.slice || n.ordinal) return "";
    if (n.kind === "repeat")
      return n.name.replace(
        /^.*?(DecoderLayer|EncoderLayer|TransformerBlock)(?= ×)/,
        "$1",
      );
    const c = C[n.call];
    if (
      c &&
      c.attr &&
      c.method === "forward" &&
      /^(Linear|Embedding|Conv[123]d)$/.test(n.name)
    )
      return c.attr.split(".").at(-1);
    if (c && c.method !== "forward" && /^get_.*_features$/.test(c.method))
      return c.method.slice(4).replaceAll("_", " ");
    if (!c && n.len === 1 && n.kind === "op") {
      if (n.name.startsWith("masked_scatter")) return "按掩码融合";
      if (patterns.tags.get(n.start)?.includes("residual"))
        return "残差候选 · " + n.name.split(".")[0];
    }
    return "";
  }
  function inspector(n) {
    const r = byCall.get(n.call);
    if (!r) return "";
    let extra = "";
    if (rows.filter((x) => x.path === r.path).length === 1) {
      for (const other of records) {
        const f = other.forward;
        if (
          !f ||
          f === D.forward ||
          other.name !== D.name ||
          f.revision !== D.forward.revision ||
          f.model !== D.forward.model ||
          f.scope !== D.forward.scope
        )
          continue;
        const candidates = f.rows.filter(
          (x) => x.path === r.path && x.kind === r.kind,
        );
        if (candidates.length !== 1) continue;
        const match = candidates[0];
        if (
          !match.outputs.length ||
          !r.outputs.length ||
          fmt(match.outputs[0]) === fmt(r.outputs[0])
        )
          continue;
        extra +=
          '<div class="hooked compare"><b>同层首个输出 · ' +
          esc(description(f)) +
          "</b><br>" +
          list([match.outputs[0]]) +
          "</div>";
      }
    }
    return (
      '<div class="hooked"><b>Forward · 模块形状</b><br>输入<br>' +
      list(r.inputs) +
      "<br>输出<br>" +
      list(r.outputs) +
      "</div>" +
      extra
    );
  }
  function overview() {
    const f = D.forward;
    return (
      "<section><h3>无权重前向 · " +
      rows.length +
      " 次调用</h3><p>" +
      esc(f.model) +
      (f.scope ? " · " + esc(f.scope) : "") +
      "</p>" +
      f.notes.map((x) => "<p>" + esc(x) + "</p>").join("") +
      '<p class="note">使用合成输入，记录本次路径和形状，不包含激活值。</p>' +
      "<details><summary>本次追踪信息</summary><p>PyTorch " +
      esc(f.torch) +
      " · Transformers " +
      esc(f.transformers) +
      "</p><p>构建与追踪 " +
      esc(f.seconds) +
      " 秒" +
      (f.peakMiB ? " · 进程峰值 " + esc(f.peakMiB) + " MiB" : "") +
      "</p>" +
      (f.requestSeconds
        ? "<p>含启动与读取配置 " + esc(f.requestSeconds) + " 秒</p>"
        : "") +
      "<p>版本 " +
      esc(f.revision || "本地配置") +
      '</p></details><button id="saveForward" class="wide">保存追踪 JSON</button></section>'
    );
  }
  function connect() {
    $("saveForward").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(
        new Blob([JSON.stringify(records[+$("file").value])], {
          type: "application/json",
        }),
      );
      a.download = D.name.replaceAll("/", "-") + "-forward.json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };
  }
  return { bind, title, inspector, overview, connect, option };
})();
