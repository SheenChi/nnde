// Matched ports are keyed by the original trace. Graph compression never
// changes the reference order or the numerical acceptance test.
const tensorDiff = (() => {
  let report,
    rows = [],
    failures = [],
    byKey,
    prefix,
    counts,
    focus,
    colors = true;
  const tr = (zh, en) => (locale.en() ? en : zh);
  const idx = (r) => Number(r.key.split(":")[0]);
  const bad = (r) => !["ok", "unsupported"].includes(r.status);
  const fmt = (x) =>
    typeof x === "number"
      ? Number(x.toPrecision(5)).toString()
      : String(x ?? "—");
  const shape = (t) => t.shape.join(" × ") || tr("标量", "Scalar");
  const count = (v, n) => v[n.end + 1] - v[n.start];
  const button = (r, label, cls = "") =>
    '<button class="' +
    cls +
    '" data-dx="' +
    esc(r.key) +
    '">' +
    esc(label) +
    "</button>";
  function reset() {
    report =
      D.diff?.version === 1 && Array.isArray(D.diff.rows) ? D.diff : null;
    rows = [];
    failures = [];
    byKey = new Map();
    focus = null;
    colors = true;
    document.body.classList.toggle("comparing", !!report);
    if (!report) return;
    rows = report.rows
      .filter(
        (r) =>
          r &&
          typeof r.key === "string" &&
          T.has(r.key) &&
          r.other?.shape &&
          r.status !== "unsupported",
      )
      .sort((a, b) => idx(a) - idx(b));
    failures = rows.filter(bad);
    prefix = new Uint32Array(E.length + 1);
    counts = new Uint32Array(E.length + 1);
    for (const r of rows) {
      byKey.set(r.key, r);
      counts[idx(r) + 1]++;
      if (bad(r)) prefix[idx(r) + 1]++;
    }
    for (let i = 1; i <= E.length; i++) {
      counts[i] += counts[i - 1];
      prefix[i] += prefix[i - 1];
    }
  }
  function state(n) {
    if (!report || !colors) return "";
    if (!count(counts, n)) return "unknown";
    if (!count(prefix, n)) return "pass";
    const first = idx(failures[0]);
    return first >= n.start && first <= n.end ? "first" : "drift";
  }
  function badge(n) {
    if (!report || !colors || n.len !== 1) return "";
    const r = E[n.start].keys.map((k) => byKey.get(k)).find((r) => r && bad(r));
    if (!r) return "";
    if (r.status === "shape") return tr("形状不同", "Shape");
    if (r.status === "nonfinite") return "NaN / Inf";
    return r.maxAbs != null
      ? "Δ " + Number(Number(r.maxAbs).toPrecision(3))
      : "Δ";
  }
  function mark(n, s, y) {
    const [color, symbol] = {
      pass: ["#12836c", "✓"],
      unknown: ["#8591a7", "–"],
      first: ["#cf3044", "!"],
      drift: ["#bc6a14", "Δ"],
    }[s];
    return (
      '<g transform="translate(12 ' +
      (y - 14) +
      ')" pointer-events="none"><circle r="8.5" fill="' +
      color +
      '" stroke="white" stroke-width="1.4"/><text y="4" font-size="11" font-weight="750" fill="white" text-anchor="middle">' +
      symbol +
      "</text></g>"
    );
  }
  function go(key) {
    const r = byKey.get(key);
    if (!r) return;
    stop();
    traced = null;
    focus = key;
    reveal(leaves[idx(r)]);
    tkey = key;
    draw();
    inspect();
    showPanel();
  }
  function details(r) {
    const i = idx(r),
      a = T.get(r.key),
      b = r.other;
    const reason =
      {
        input: tr("同一输入", "Same input"),
        output: tr("模型输出", "Model output"),
        edge: tr("依赖与算子", "Dataflow + op"),
        scope: tr("模块路径与算子", "Scope + op"),
        "scope+edge": tr("路径与依赖", "Scope + edge"),
        fold: tr("卷积与归一化融合候选", "Possible Conv + BN fold"),
      }[r.method] || r.method;
    const pair = (label, pt, ort) =>
      "<div><span>" +
      esc(label) +
      "</span><b>" +
      esc(pt) +
      "</b><b>" +
      esc(ort) +
      "</b></div>";
    const equal = JSON.stringify(a.shape) === JSON.stringify(b.shape);
    const title =
      r.status === "shape"
        ? tr("形状不同", "Shape mismatch")
        : r.status === "nonfinite"
          ? tr("非有限值", "Non-finite")
          : bad(r)
            ? tr("超差", "Outside tolerance")
            : tr("通过", "Passed");
    let html =
      '<div class="dxOp"><b>#' +
      i +
      " · " +
      esc(E[i].op) +
      '</b><em class="' +
      (bad(r) ? "dxRed" : "dxGreen") +
      '">' +
      title +
      "</em></div>";
    html += '<div class="dxPath">' + esc(r.path || r.node || r.name) + "</div>";
    html +=
      '<div class="dxSmall">' + esc(reason) + " · ONNX " + esc(r.op) + "</div>";
    if (equal)
      html +=
        '<div class="dxShape">' +
        esc(shape(a)) +
        "　" +
        esc(a.dtype) +
        (a.dtype === b.dtype ? "" : " → " + esc(b.dtype)) +
        "</div>";
    html += '<div class="dxMatrix">' + pair("", "PyTorch", "ONNX");
    if (!equal) html += pair(tr("形状", "Shape"), shape(a), shape(b));
    if (r.index) html += pair(tr("偏差点", "At index"), fmt(r.pt), fmt(r.ort));
    html +=
      pair(tr("均值", "Mean"), fmt(a.stat?.[2]), fmt(b.stat?.[2])) +
      pair(tr("最大", "Max"), fmt(a.stat?.[1]), fmt(b.stat?.[1])) +
      "</div>";
    if (equal)
      html +=
        '<div class="dxSmall">' +
        (r.index
          ? tr("位置", "Index") +
            " [" +
            r.index.map((v) => esc(v)).join(", ") +
            "]　"
          : "") +
        tr("超差", "Failed") +
        " " +
        esc(r.bad) +
        " / " +
        esc(r.size) +
        '</div><div class="dxMetrics"><div>max |Δ|<b>' +
        esc(fmt(r.maxAbs)) +
        "</b></div><div>MAE<b>" +
        esc(fmt(r.mae)) +
        "</b></div></div>";
    if (r.cosine != null)
      html +=
        '<div class="dxSmall">' +
        tr("余弦相似度", "Cosine similarity") +
        "　" +
        esc(Number(r.cosine).toPrecision(7)) +
        "</div>";
    const producers = Array.from(new Set(E[i].inputs))
      .map((k) => byKey.get(k))
      .filter(Boolean);
    if (producers.length)
      html +=
        '<div class="dxParents">' +
        tr("输入来源", "Inputs") +
        " " +
        producers
          .map((q) => button(q, (bad(q) ? "Δ " : "✓ ") + "#" + idx(q)))
          .join(" ") +
        "</div>";
    html +=
      "<details><summary>" +
      tr("查看对齐依据", "Alignment details") +
      '</summary><div class="dxPath">ONNX · ' +
      esc(r.node || r.name) +
      "<br>" +
      esc(r.name) +
      "</div>" +
      tr(
        "匹配基于结构，不保证算子语义完全等价。",
        "Structural matching cannot prove identical semantics.",
      ) +
      "</details>";
    return html;
  }
  function render() {
    const d = $("diffDock");
    if (!report || !selected) {
      d.hidden = true;
      d.replaceChildren();
      return;
    }
    d.hidden = false;
    const n = selected,
      f = failures[0],
      all = n === root && !edge;
    const subset = all
      ? rows
      : edge
        ? edge.keys.map((k) => byKey.get(k)).filter(Boolean)
        : rows.filter((r) => idx(r) >= n.start && idx(r) <= n.end);
    const failed = subset.filter(bad);
    const r =
      subset.find((r) => r.key === focus) ||
      subset.find((r) => r.key === tkey) ||
      failed[0] ||
      subset.at(-1);
    focus = r?.key;
    let h =
      '<div class="dxTitle"><strong>Tensor Diff</strong><button data-action="toggle">' +
      (colors ? tr("隐藏标记", "Hide marks") : tr("显示标记", "Show marks")) +
      "</button></div>";
    h += '<div class="dxSmall">PyTorch　↔　' + esc(report.candidate) + "</div>";
    if (all) {
      h +=
        '<div class="dxCount"><b>' +
        rows.length +
        "</b> / " +
        esc(report.total) +
        " " +
        tr("个输出端口已对齐", "ports aligned") +
        "</div>";
      h +=
        '<div class="dxBar"><i style="width:' +
        (100 * (rows.length - failures.length)) / Math.max(1, report.total) +
        '%"></i><i style="width:' +
        (100 * failures.length) / Math.max(1, report.total) +
        '%"></i></div>';
      h +=
        '<div class="dxLegend"><span>✓ ' +
        (rows.length - failures.length) +
        " " +
        tr("通过", "pass") +
        "</span><span>Δ " +
        failures.length +
        " " +
        tr("超差", "fail") +
        "</span><span>– " +
        (report.total - rows.length) +
        " " +
        tr("未比", "unpaired") +
        "</span></div>";
    }
    if (f)
      h += button(
        f,
        tr("首个超差", "First deviation") +
          "　#" +
          idx(f) +
          " " +
          E[idx(f)].op +
          "　↗",
        "dxJump",
      );
    else
      h +=
        '<div class="dxOk">' +
        (rows.length
          ? tr("✓ 已比端口全部通过", "✓ All paired ports passed")
          : tr("没有可比端口", "No comparable ports")) +
        "</div>";
    if (!all && r) {
      if (subset.length > 1) {
        h +=
          '<div class="dxSmall">' +
          tr("所选范围", "In selection") +
          " · " +
          failed.length +
          " / " +
          subset.length +
          " " +
          tr("超差", "failed") +
          "</div>";
        h += button(
          failed[0] || subset[0],
          tr("进入本层", "Inspect layer") +
            " → #" +
            idx(failed[0] || subset[0]),
          "dxWide",
        );
      }
      const pos = rows.indexOf(r),
        prev = rows[pos - 1],
        next = rows[pos + 1];
      h +=
        '<div class="dxNav">' +
        (prev ? button(prev, tr("← 上一处", "← Prev")) : "<span></span>") +
        "<span>" +
        (pos + 1) +
        " / " +
        rows.length +
        "</span>" +
        (next ? button(next, tr("下一处 →", "Next →")) : "") +
        "</div>";
      h += details(r);
    } else if (!all) {
      const folded = report.folded?.[n.start + ":0"];
      h +=
        folded && byKey.has(folded)
          ? button(
              byKey.get(folded),
              tr("查看融合后输出", "Folded output") + " ↗",
              "dxWide",
            )
          : '<p class="dxSmall">' +
            tr("这里没有可靠对齐的输出。", "No aligned output here.") +
            "</p>";
    } else {
      if (f) h += '<div class="dxPath">' + esc(f.path || f.name) + "</div>";
      const final = rows.filter((r) => D.results.includes(r.key));
      h += final
        .map((r) =>
          button(
            r,
            tr("最终输出", "Output") +
              " #" +
              idx(r) +
              " · max |Δ| " +
              fmt(r.maxAbs),
            "dxWide",
          ),
        )
        .join("");
      h +=
        '<p class="dxSmall">' +
        tr(
          "按 PyTorch 执行顺序定位。红色标出首次超差所在范围，橙色表示其他超差。未对齐端口不参与判定。",
          "Red marks the first observed deviation in PyTorch order. Amber marks other mismatches. Unpaired ports are excluded.",
        ) +
        "</p>";
    }
    h += modelGallery.description(report);
    h +=
      "<details><summary>atol " +
      esc(fmt(report.atol)) +
      " · rtol " +
      esc(fmt(report.rtol)) +
      "</summary><p>|ONNX − PyTorch| ≤ atol + rtol × |PyTorch|</p>" +
      tr(
        "逐元素比较完整张量。非有限值和形状不同单独报错。",
        "Full element-wise comparison. Shape differences and non-finite values fail.",
      ) +
      "</details>";
    const list = failed.length ? failed : subset;
    h +=
      "<details><summary>" +
      tr("本范围", "Selection") +
      " · " +
      (failed.length
        ? tr("超差端口", "Failed ports")
        : tr("已比端口", "Paired ports")) +
      " (" +
      list.length +
      ')</summary><div class="dxList"></div></details>';
    d.innerHTML = h;
    const listBox = d.querySelector(".dxList");
    listBox.parentNode.ontoggle = () => {
      if (!listBox.childElementCount && listBox.parentNode.open)
        listBox.innerHTML = list
          .map((q) =>
            button(
              q,
              "#" + q.key + " " + E[idx(q)].op + " · " + fmt(q.maxAbs),
              "dxWide",
            ),
          )
          .join("");
    };
    d.onclick = (ev) => {
      const b = ev.target.closest("button");
      if (!b) return;
      if (b.dataset.action === "toggle") {
        colors = !colors;
        layout();
        draw();
        render();
      } else if (b.dataset.action === "swap")
        modelGallery.swap(report, all ? null : focus);
      else if (b.dataset.dx) go(b.dataset.dx);
    };
  }
  return { reset, state, mark, render, badge, go };
})();
