// The debugger reads the same tensor keys used by the graph. A module span
// has boundary ports, an operator has ordered ports (including duplicates).
const debugPanel = (() => {
  let enabled = false,
    flags = [],
    bad = [],
    changes = [],
    deltas = [],
    start = 0,
    history = [],
    current,
    port = [0, 0];
  const tr = (zh, en) => (locale.en() ? en : zh);
  const num = (v) =>
    Number.isFinite(v)
      ? Number(v.toPrecision(5)).toString()
      : v == null
        ? "—"
        : String(v);
  const dimensions = (t) => t?.shape?.join(" × ") || tr("标量", "Scalar");
  const same = (a, b) => a?.shape?.join() === b?.shape?.join();
  function reset() {
    port = [0, 0];
    history = [];
    current = null;
    flags = [];
    bad = [];
    changes = [];
    deltas = [];
    enabled =
      IR.source === "runtime" ||
      (IR.source === "onnx" &&
        (runtime.live() ||
          E.some((e) => e.keys.some((k) => IR.valueBasis(k) === "runtime"))));
    if (!enabled) return;
    flags = [0];
    start = E.findIndex((e) => e.kind !== "input" && e.inputs.length);
    if (start < 0) start = 0;
    for (const [i, e] of E.entries()) {
      const k = e.keys.find((key) => T.get(key)?.stat?.[3] > 0);
      if (k) bad.push(k);
      flags.push(flags[i] + (k || D.blocked?.event === i ? 1 : 0));
      const a = T.get(e.inputs[0]),
        b = T.get(e.keys[0]);
      if (a && b && !same(a, b)) changes.push(i);
      if (
        e.keys.some((key) => {
          const t = T.get(key),
            d = t.delta;
          return (
            d &&
            (d.changed > 0 ||
              d.dims.join() !== t.shape.join() ||
              (Number.isFinite(d.mean) &&
                Number.isFinite(t.stat?.[2]) &&
                t.stat[2] !== d.mean))
          );
        })
      )
        deltas.push(i);
    }
  }
  function alert(n) {
    return enabled && flags[n.end + 1] > flags[n.start];
  }
  function jump(i, caption, cls = "", via = "") {
    return (
      '<button class="' +
      cls +
      '" data-debug-via="' +
      esc(via) +
      '" data-debug-event="' +
      i +
      '" ' +
      (leaves[i] ? "" : "disabled") +
      ">" +
      esc(caption) +
      "</button>"
    );
  }
  function target(n, via, restore) {
    if (!n) return;
    stop();
    if (!restore && selected && selected !== n) {
      history.push({ node: selected, ports: port.slice(), key: tkey });
      if (history.length > 80) history.shift();
    }
    traced = null;
    if (n === root) home();
    else if (nodes.has(n.id)) select(n, null, null, true);
    else reveal(n);
    if (restore) port = restore.ports;
    else if (via && selected.len === 1) {
      const e = E[selected.start];
      for (const [dir, keys] of [e.inputs, e.keys].entries()) {
        const idx = keys.indexOf(via);
        if (idx >= 0) port[dir] = idx;
      }
    }
    if (via || restore) {
      tkey = via || restore.key;
      draw();
      inspect();
    }
    showPanel();
  }
  function back() {
    const last = history.pop();
    if (last) target(last.node, null, last);
  }
  function event(i, via) {
    target(leaves[i], via);
  }
  function section(title, arr, via = "") {
    if (!arr.length) return "";
    return (
      '<details class="dbList"><summary>' +
      esc(title) +
      " · " +
      arr.length +
      "</summary>" +
      arr
        .slice(0, 120)
        .map((i) =>
          jump(
            i,
            "#" +
              i +
              "  " +
              E[i].op +
              (E[i].inputs.length && E[i].keys.length
                ? "   " +
                  dimensions(T.get(E[i].inputs[0])) +
                  " → " +
                  dimensions(T.get(E[i].keys[0]))
                : ""),
            "",
            via,
          ),
        )
        .join("") +
      (arr.length > 120 ? tr("仅列出前 120 项", "First 120 shown") : "") +
      "</details>"
    );
  }
  function issues() {
    let s = "";
    if (D.blocked)
      s += jump(
        D.blocked.event,
        tr("算子失败", "Failed operation") +
          "  #" +
          D.blocked.event +
          "  " +
          D.blocked.op +
          " ↗",
        "dbAlert",
      );
    if (D.failure) s += '<div class="dbAlert">' + esc(D.failure) + "</div>";
    if (bad.length)
      s += jump(
        first(bad[0]),
        tr("首个非有限值", "First non-finite") +
          "  #" +
          first(bad[0]) +
          " · " +
          E[first(bad[0])].op +
          " ↗",
        "dbAlert",
      );
    return s;
  }
  function overview() {
    return (
      '<div class="dbTop"><strong>' +
      tr("逐层调试", "Tensor debugger") +
      "</strong><span>" +
      E.length +
      tr(" 个事件", " events") +
      "</span></div>" +
      issues() +
      jump(start, tr("开始调试", "Start debugging") + "   →", "dbStart") +
      section(
        tr("形状变化 · 首个输入和输出", "Shape changes · first ports"),
        changes,
      ) +
      section(tr("与上次推理有差异", "Changed since last run"), deltas) +
      section(
        tr("含 NaN 或 Inf 的事件", "Events with NaN or Inf"),
        bad.map(first),
      )
    );
  }
  function portLabel(k, i) {
    return i + 1 + " · " + (tname(k) || "#" + k) + "   " + dimensions(T.get(k));
  }
  function block(list, dir, max) {
    const key = list[port[dir]],
      t = T.get(key);
    if (!t) return "";
    const values = t.values?.flat().slice(0, 12) || [],
      stats = t.stat;
    const zeros = t.zeros ?? t.zeroCount;
    let s =
      '<div class="dbSide"><div class="dbHead"><b>' +
      (dir ? tr("输出", "Output") : tr("输入", "Input")) +
      "</b>";
    if (list.length > 1)
      s +=
        '<select data-debug-port="' +
        dir +
        '" aria-label="' +
        (dir ? "Output" : "Input") +
        '">' +
        list
          .map(
            (k, j) =>
              '<option value="' +
              j +
              '" ' +
              (port[dir] === j ? "selected" : "") +
              ">" +
              esc(portLabel(k, j)) +
              "</option>",
          )
          .join("") +
        "</select>";
    else
      s +=
        '<span title="' +
        esc(tname(key)) +
        '">' +
        esc(tname(key) || "#" + key) +
        "</span>";
    if (IR.source === "onnx" && runtime.live())
      s +=
        '<button data-debug-value="' +
        esc(key) +
        '">' +
        tr("数值", "Values") +
        "</button>";
    s +=
      '<button data-debug-pin="' +
      key +
      '" aria-pressed="' +
      (traced?.k === key) +
      '">' +
      (traced?.k === key ? tr("取消", "Clear") : tr("追踪", "Trace")) +
      "</button></div>";
    s +=
      '<div class="dbDims">' +
      esc(dimensions(t)) +
      " <small>" +
      esc(t.dtype) +
      (t.abs ? " · |x|" : "") +
      "</small></div>";
    if (stats) {
      s +=
        '<div class="dbStats">' +
        [tr("最小", "Min"), tr("均值", "Mean"), tr("最大", "Max")]
          .map(
            (caption, i) =>
              "<span>" +
              caption +
              "<b>" +
              esc(num(stats[[0, 2, 1][i]])) +
              "</b></span>",
          )
          .join("") +
        "</div>";
      if (stats[3])
        s +=
          '<div class="dbWarn">NaN × ' +
          esc(stats[4]) +
          " · Inf × " +
          (stats[3] - stats[4]) +
          "</div>";
      if (values.length) {
        s +=
          '<div class="dbStrip" aria-label="' +
          tr(
            "预览，蓝为正，橙为负",
            "Preview, blue positive, orange negative",
          ) +
          '">' +
          values
            .map((v, i) => {
              const finite = Number.isFinite(v);
              const color = !finite ? "#d74751" : v < 0 ? "#de8436" : "#456be1";
              const size = finite
                ? Math.max(3, Math.min(100, (100 * Math.abs(v)) / max))
                : 100;
              return (
                '<i title="' +
                esc(num(v)) +
                '" style="background:' +
                color +
                ";opacity:" +
                (!finite ? 1 : v === 0 ? 0.08 : 0.18 + (0.82 * size) / 100) +
                '"></i>'
              );
            })
            .join("") +
          '</div><div class="dbNumbers">' +
          esc(values.slice(0, 4).map(num).join("   ")) +
          (tsize(key) > 4 ? " …" : "") +
          "</div>";
      }
      if (zeros != null && tsize(key) > 0)
        s +=
          '<span class="dbZero">' +
          tr("零值 ", "Zeros ") +
          ((100 * zeros) / tsize(key)).toFixed(1) +
          "%</span>";
    } else
      s +=
        '<div class="dbZero">' +
        tr("无数值快照", "No value snapshot") +
        "</div>";
    const delta = t.delta;
    if (delta) {
      let msg = tr("对比第 " + delta.run + " 次", "vs run " + delta.run);
      if (delta.dims.join() !== t.shape.join())
        msg += " · " + tr("原形状 ", "was ") + delta.dims.join("×");
      else if (delta.changed != null)
        msg +=
          " · " +
          tr("变化 ", "changed ") +
          delta.changed +
          "/" +
          tsize(key) +
          (delta.max == null ? "" : " · max |Δ| " + num(delta.max));
      else msg += " · " + tr("上次均值 ", "prior mean ") + num(delta.mean);
      s += '<div class="dbDelta">' + esc(msg) + "</div>";
    }
    return s + "</div>";
  }
  function render() {
    const dock = $("debugDock");
    if (!enabled || staticModule || bundleId || !selected) {
      dock.hidden = true;
      dock.replaceChildren();
      return;
    }
    const n = selected;
    dock.hidden = false;
    const fresh = current !== n;
    current = n;
    if (n === root && !edge) {
      dock.innerHTML = overview();
      bind();
      return;
    }
    ports(n);
    const e = n.len === 1 ? E[n.start] : null;
    const inputs = edge ? edge.keys : e ? e.inputs : n.ins;
    const outputs = edge ? [] : e ? e.keys : n.outs;
    const groups = [inputs, outputs];
    if (fresh)
      port = groups.map((list) =>
        Math.max(
          0,
          list.findIndex((k) => T.get(k)?.stat?.[3] > 0),
        ),
      );
    for (let j = 0; j < 2; j++) if (!groups[j][port[j]]) port[j] = 0;
    const left = inputs[port[0]],
      right = outputs[port[1]],
      a = T.get(left),
      b = T.get(right);
    const max = Math.max(
      1e-30,
      ...[a, b].flatMap(
        (t) =>
          t?.values
            ?.flat()
            .slice(0, 12)
            .filter(Number.isFinite)
            .map(Math.abs) || [],
      ),
    );
    let s =
      '<div class="dbTop"><button data-debug-back ' +
      (history.length ? "" : "disabled") +
      ">" +
      tr("↶ 返回", "↶ Back") +
      "</button><span>" +
      esc(n.len === 1 ? "#" + n.start : " #" + n.start + "–" + n.end) +
      "</span><strong>" +
      esc(edge ? tr("连线", "Edge") : e ? e.op : title(n)) +
      "</strong></div>";
    s +=
      '<div class="dbNav">' +
      jump(n.start - 1, tr("上个算子", "Previous")) +
      (n.len > 1
        ? jump(n.start, tr("进入层", "Step in"))
        : "<button data-debug-parent>" + tr("上层", "Parent") + "</button>") +
      jump(
        n.end + 1,
        n.len > 1 ? tr("跳过此层", "Step over") : tr("下个算子", "Next"),
      ) +
      "</div>";
    if (alert(n)) s += issues();
    if (D.blocked && D.blocked.event === n.end)
      s +=
        '<div class="dbWarn">' +
        esc(D.blocked.error || D.blocked.op) +
        "</div>";
    const loc = e?.projectSite || e?.src;
    if (loc?.[1] && IR.source === "runtime")
      s +=
        '<div class="dbSource">' +
        esc(loc.join(":")) +
        "<br>" +
        esc(D.lines?.[loc.join(":")] || "") +
        "</div>";
    if (e?.weights?.length)
      s +=
        '<div class="dbSource">' +
        esc(
          e.weights
            .map(([name, shape]) => name + " [" + shape.join(" × ") + "]")
            .join(" · "),
        ) +
        "</div>";
    s += block(inputs, 0, max);
    if (a && b) {
      const da = tsize(left),
        db = tsize(right);
      const diff =
        (same(a, b)
          ? tr("形状不变", "Same shape")
          : tr("形状变化", "Shape changed")) +
        (da !== db && da
          ? " · " + tr("元素量", "Elements") + " × " + num(db / da)
          : "") +
        (a.dtype !== b.dtype ? " · " + a.dtype + " → " + b.dtype : "");
      s += '<div class="dbFlow">↓　' + esc(diff) + "</div>";
    }
    s += block(outputs, 1, max);
    if (a?.values || b?.values)
      s +=
        '<div class="dbLegend">' +
        tr(
          "预览 · 蓝正橙负 · 统一色阶",
          "Preview · blue + / orange − · shared scale",
        ) +
        "</div>";
    const source = left ? first(left) : null;
    const uses = [...new Set(U.get(edge ? left : right) || [])].filter(
      (i) => edge || i > n.end,
    );
    const links = (ids, cap, via) =>
      ids.length
        ? '<div class="dbDeps"><span>' +
          cap +
          "</span>" +
          ids.map((i) => jump(i, "#" + i + " " + E[i].op, "", via)).join("") +
          "</div>"
        : "";
    if (source != null) s += links([source], tr("来源", "From"), left);
    s += links(uses.slice(0, 12), tr("流向", "To"), edge ? left : right);
    if (uses.length > 12)
      s += section(
        tr("更多下游", "More consumers"),
        uses.slice(12),
        edge ? left : right,
      );
    if (n.len > 1 && n.last && !edge)
      s +=
        '<div class="dbSource">' +
        tr(
          "未识别模块出口，显示最后一次运算。",
          "No boundary output identified. Showing the last operation.",
        ) +
        "</div>";
    dock.innerHTML = s;
    bind();
  }
  function bind() {
    const dock = $("debugDock");
    dock.onchange = (ev) => {
      if (ev.target.dataset.debugPort == null) return;
      const d = +ev.target.dataset.debugPort;
      port[d] = +ev.target.value;
      render();
      dock
        .querySelector('[data-debug-port="' + d + '"]')
        ?.focus({ preventScroll: true });
    };
    dock.onclick = (ev) => {
      const b = ev.target.closest("button");
      if (!b) return;
      const d = b.dataset;
      if (d.debugEvent != null) event(+d.debugEvent, d.debugVia);
      else if (d.debugBack != null) back();
      else if (d.debugParent != null) target(selected.parent || root);
      else if (d.debugValue) runtime.viewKey(d.debugValue);
      else if (d.debugPin) {
        stop();
        tkey = d.debugPin;
        if (traced?.k === tkey) traced = null;
        else traceKey(tkey);
        draw();
        inspect();
      }
    };
  }
  function key(ev) {
    if (!enabled || !selected || staticModule || bundleId) return false;
    if (ev.key === "[" || ev.key === "]") {
      ev.preventDefault();
      event(
        selected === root
          ? start
          : ev.key === "["
            ? selected.start - 1
            : selected.end + 1,
      );
      return true;
    }
    return false;
  }
  return { reset, alert, render, key };
})();
