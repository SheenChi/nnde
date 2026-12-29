// File handles and live tensors never enter the portable JSON trace.
const runtime = (() => {
  const sessions = new WeakMap();
  let state, worker;
  function register(doc, file) {
    const inputs = [],
      names = new Set(doc.outputNames),
      params = new Set();
    for (const e of doc.events) {
      if (e.kind === "input") {
        const { name, dtype, shape } = e.outputs[0];
        names.delete(name);
        inputs.push({
          name,
          dtype,
          shape,
          dims: shape.map((v) => (typeof v === "number" ? v : 1)),
          mode: "manual",
          text: "",
        });
      } else {
        for (const t of e.outputs) names.add(t.name);
        for (const [name] of e.weights || []) {
          params.add(name);
          names.add(name);
        }
      }
    }
    sessions.set(doc, { doc, file, inputs, params, names: [...names], run: 0 });
  }
  function live() {
    return !!state?.tensors;
  }
  function activate(doc) {
    state = sessions.get(doc);
    $("run").hidden = !state;
  }
  function apply() {
    if (!state) return;
    const live = state.tensors;
    D.engine = live ? "ONNX · Web CPU" : "ONNX · Static";
    $("run").textContent = live ? "▶ 重新推理" : "▶ 运行推理";
    $("engine").textContent = D.engine;
    E.forEach((e, i) => {
      e.outputs = e.outputs.map((_, j) => {
        const t = state.doc.events[i].outputs[j],
          item = live?.get(t.name);
        const updated = item
          ? {
              name: t.name,
              dtype: item.type,
              device: "Web CPU",
              shape: item.dims,
              stat: item.stat,
              zeroCount: item.zeros,
              delta: item.delta,
              sample: item.sample,
              values: item.values,
            }
          : t;
        T.set(i + ":" + j, updated);
        return updated;
      });
    });
  }
  function refresh() {
    stop();
    apply();
    debugPanel.reset();
    pause();
    updateSummary();
    for (const n of overviewNodes) summaries.set(n.id, summarize(n));
    layout();
    draw();
    inspect();
    timeline();
    if (selected === root) frame(null);
    else if (!staticModule) frame(selected, true);
  }
  function render() {
    $("feedRows").innerHTML =
      state.inputs
        .map((s, i) => {
          const manual = s.mode === "manual",
            fromFile = ["npz", "file"].includes(s.mode);
          return (
            '<div class="feed"><div class="row"><strong>' +
            esc(s.name) +
            '</strong><span class="tag">' +
            esc(s.dtype) +
            '</span><span class="flex"></span><button class="bare" data-edit="' +
            i +
            '">手填</button><button data-fileinput="' +
            i +
            '">NPY / JSON</button><input type="file" hidden accept=".npy,.json" data-input="' +
            i +
            '"></div>' +
            '<div class="row dims">形状 ' +
            (s.shape
              .map((v, j) =>
                fromFile
                  ? esc(v)
                  : typeof v === "number"
                    ? v
                    : "<label>" +
                      esc(v) +
                      ' <input type="number" min="0" step="1" data-dim="' +
                      j +
                      '" data-i="' +
                      i +
                      '" value="' +
                      s.dims[j] +
                      '" ' +
                      (fromFile ? "disabled" : "") +
                      "></label>",
              )
              .join(" × ") || "标量") +
            (fromFile ? " · 从文件读取实际维度" : "") +
            "</div>" +
            (manual
              ? '<textarea data-text="' +
                i +
                '" rows="2" placeholder="输入 JSON 数组，嵌套数组自动识别形状">' +
                esc(s.text) +
                "</textarea>"
              : '<div class="sourceTag">' +
                esc(
                  s.mode === "file"
                    ? s.file.name
                    : s.mode === "npz"
                      ? state.npz.name + " → " + s.name
                      : s.mode === "random" &&
                          ["FLOAT", "DOUBLE", "FLOAT16"].includes(s.dtype)
                        ? "可复现的随机浮点数 · −1 到 1"
                        : "全零 / 空字符串",
                ) +
                "</div>") +
            "</div>"
          );
        })
        .join("") || "<p>此模型无需输入。</p>";
    $("discard").hidden = !state.tensors;
    $("restoreInput").hidden = !state.embedded;
  }
  function open() {
    stop();
    $("runName").textContent =
      state.file.name +
      " · " +
      state.inputs.length +
      " 个输入 · " +
      state.doc.outputNames.length +
      " 个输出";
    $("runStatus").textContent = "";
    render();
    $("runner").showModal();
  }
  function busy(on) {
    $("execute").disabled = $("discard").disabled = $("feeds").disabled = on;
    $("cancelRun").textContent = on ? "取消推理" : "关闭 ×";
  }
  function cancel() {
    worker?.terminate();
    worker = null;
    busy(false);
  }
  function fail(message) {
    cancel();
    $("runStatus").className = "failure";
    $("runStatus").textContent =
      (state.tensors ? "本次未更新，仍显示上次结果。" : "未生成结果。") +
      message;
  }
  function run() {
    if (worker) return;
    if (state.doc.externalWeights)
      return fail("需要内嵌权重的单文件 ONNX。当前文件引用了外部权重。");
    if (state.file.size >= 2 ** 31)
      return fail("模型文件达到 2 GiB，无法在浏览器中保留全部中间张量。");
    const status = $("runStatus");
    status.className = "";
    status.textContent = "正在检查输入…";
    busy(true);
    const url = URL.createObjectURL(
      new Blob(
        [$("compression").textContent, "\n;\n", $("computation").textContent],
        { type: "text/javascript" },
      ),
    );
    try {
      const w = (worker = new Worker(url));
      w.onerror = (e) => {
        if (worker === w)
          fail(
            e.message || "无法启动 WebAssembly，请尝试新版 Chrome 或 Edge。",
          );
      };
      w.onmessage = ({ data }) => {
        if (w !== worker) return;
        if (data.status) {
          status.textContent = data.status;
          return;
        }
        if (data.error) {
          fail(
            /^\d+$/.test(data.error)
              ? "推理引擎无法执行该图，请检查输入形状、算子集版本和浏览器可用内存。错误码 " +
                  data.error
              : data.error,
          );
          return;
        }
        cancel();
        // Only keep the previous run's summaries. Bound synchronous work
        // and do not retain any buffer from the previous inference.
        let budget = 2000000;
        for (const t of data.items) {
          const before = state.tensors?.get(t.name);
          if (!before || state.params.has(t.name)) continue;
          const delta = (t.delta = {
            run: state.run,
            dims: before.dims,
            mean: before.stat?.[2],
          });
          if (
            t.data.length > budget ||
            t.type !== before.type ||
            t.dims.join() !== before.dims.join()
          )
            continue;
          budget -= t.data.length;
          let changed = 0,
            max = 0;
          for (let i = 0; i < t.data.length; i++) {
            const a = t.data[i],
              b = before.data[i];
            if (a === b || (Number.isNaN(a) && Number.isNaN(b))) continue;
            changed++;
            const diff =
              typeof a === "bigint" ? Math.abs(Number(a - b)) : Math.abs(a - b);
            if (!Number.isFinite(diff)) max = NaN;
            else max = Math.max(max, diff);
          }
          delta.changed = changed;
          if (Number.isFinite(max) && t.type !== "string") delta.max = max;
        }
        state.tensors = new Map(data.items.map((t) => [t.name, t]));
        state.run++;
        state.usedExample =
          !!state.embedded &&
          state.npz === state.embedded &&
          state.inputs.every((s) => s.mode === "npz");
        for (const spec of state.inputs)
          spec.dims = state.tensors.get(spec.name).dims.slice();
        $("runner").close();
        refresh();
        notify(
          "推理完成 · " + state.tensors.size + " 份张量 · 点算子或连线查看数值",
        );
      };
      const { file, doc, names, inputs, npz } = state;
      w.postMessage({
        file,
        graph: doc.graph,
        names,
        outputs: doc.outputNames,
        inputs,
        npz: inputs.some((s) => s.mode === "npz") ? npz : null,
        code: $("ortCode").textContent,
        binary: $("ortBinary").textContent,
      });
    } catch (e) {
      fail(e.message);
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  function preview(t, n) {
    return (
      Array.from(t.data.slice(0, n), (x) =>
        t.type === "bool" ? String(!!x) : fmt(x),
      ).join(", ") + (t.data.length > n ? ", …" : "")
    );
  }
  function edgePreview(k) {
    const t = state?.tensors?.get(tname(k));
    if (!t || !t.data.length || t.type === "string") return "";
    return "  [" + cut(preview(t, 2), 24) + "]";
  }
  // Navigation uses the original producer/consumer keys even across folded groups.
  function journey(n, link) {
    function jump(i, caption) {
      return (
        '<button data-op-jump="' +
        i +
        '" title="' +
        esc(E[i].src[0]) +
        '">' +
        esc(caption) +
        "</button>"
      );
    }
    if (n === root) {
      const firstOp = E.findIndex((e) => e.kind === "op" && e.inputs.length);
      const firstParam = E.findIndex(
        (e) => e.weights?.length && e.inputs.length,
      );
      return (
        '<div class="journey">' +
        (state.usedExample
          ? "<small>内置输入 · " +
            esc(state.embedded.name.slice(0, -4)) +
            "</small>"
          : "") +
        (firstOp >= 0 ? jump(firstOp, "从输入开始 →") : "") +
        (firstParam >= 0 && firstParam !== firstOp
          ? jump(firstParam, "首个参数层 · " + cut(E[firstParam].op, 12))
          : "") +
        "</div>"
      );
    }
    const prev = link ? link.keys.map(first) : n.ins.map(first);
    const next = (link ? link.keys : n.outs).flatMap((k) =>
      U.get(k).filter((i) => (link ? ownerAt[i] === link.b : i > n.end)),
    );
    function list(ids, prefix) {
      return [...new Set(ids)].map((i) =>
        jump(i, prefix + cut(E[i].op, 15) + " #" + i),
      );
    }
    const choices = [...list(prev, "← "), ...list(next, "→ ")];
    if (!choices.length) return "";
    return (
      '<div class="journey">' +
      choices.slice(0, 4).join("") +
      (choices.length > 4
        ? "<details><summary>其他相邻算子 · " +
          (choices.length - 4) +
          "</summary>" +
          choices.slice(4).join("") +
          "</details>"
        : "") +
      "</div>"
    );
  }
  function panel(n, link) {
    if (!state) return "";
    if (!state.tensors)
      return n === root
        ? '<section><button data-run class="wide dark">▶　提供输入，运行推理</button><div class="note">当前为静态结构。推理后可查看各算子实测值。</div></section>'
        : "";
    const names = (keys) => keys.map(tname);
    const e = n.len === 1 ? E[n.start] : null;
    const groups = link
      ? [["传递", names(link.keys)]]
      : n === root
        ? [
            ["模型输入", state.inputs.map((s) => s.name)],
            ["模型输出", state.doc.outputNames],
          ]
        : [
            ["输入", e?.inputNames || names(n.ins)],
            ["输出", e?.outputNames || names(n.outs)],
          ];
    const port = (name, i) => {
      const t = state.tensors.get(name);
      if (!t)
        return (
          '<div class="note">[' +
          i +
          "] " +
          (name ? esc(name) + " · 无数据" : "可选端口未连接") +
          "</div>"
        );
      return (
        '<button class="livePort" data-live="' +
        esc(name) +
        '" title="' +
        esc(name) +
        '"><span>[' +
        i +
        "] " +
        (state.params.has(name) ? "参数 · " : "") +
        esc(name) +
        "</span><b>" +
        esc(t.dims.join("×") || "标量") +
        " · " +
        esc(t.type) +
        " ↗</b><code>" +
        esc(cut(preview(t, 4) || "空张量", 95)) +
        "</code></button>"
      );
    };
    return (
      '<section class="live"><div class="row"><strong>实测张量</strong><span class="flex"></span><span class="tag">第 ' +
      state.run +
      " 次 · CPU</span></div>" +
      journey(n, link) +
      groups
        .map(([title, list]) =>
          list.length
            ? "<h4>" +
              title +
              " · " +
              list.length +
              "</h4>" +
              list.slice(0, 4).map(port).join("") +
              (list.length > 4
                ? "<details><summary>其余 " +
                  (list.length - 4) +
                  " 份</summary>" +
                  list
                    .slice(4)
                    .map((name, i) => port(name, i + 4))
                    .join("") +
                  "</details>"
                : "")
            : "",
        )
        .join("") +
      "</section>"
    );
  }
  function download(t) {
    const dtype = (t.data.BYTES_PER_ELEMENT === 1 ? "|" : "<") + t.format;
    let h =
      "{'descr': '" +
      dtype +
      "', 'fortran_order': False, 'shape': (" +
      t.dims.join(", ") +
      (t.dims.length ? "," : "") +
      "), }";
    h += " ".repeat((64 - ((11 + h.length) % 64)) % 64) + "\n";
    const prefix = new Uint8Array([
      147,
      78,
      85,
      77,
      80,
      89,
      1,
      0,
      h.length % 256,
      h.length >> 8,
    ]);
    const a = document.createElement("a");
    a.download = t.name.replace(/[^\w.-]/g, "_").slice(-120) + ".npy";
    a.href = URL.createObjectURL(new Blob([prefix, h, t.data]));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }
  function view(t) {
    const field = $("offset"),
      count = t.data.length,
      size = 64;
    $("valueTitle").textContent = t.name;
    $("valueMeta").textContent =
      (t.dims.join(" × ") || "标量") +
      " · " +
      t.type +
      " · " +
      compact(count) +
      " 个值" +
      (t.stat
        ? "　最小 " +
          fmt(t.stat[0]) +
          "　均值 " +
          fmt(t.stat[2]) +
          "　最大 " +
          fmt(t.stat[1]) +
          (t.stat[3] ? "　非有限值 " + t.stat[3] : "")
        : "");
    field.max = Math.max(0, count - 1);
    function page(start) {
      const pos = Math.min(+field.max, Math.max(0, Math.floor(start) || 0));
      field.value = pos;
      $("backPage").disabled = pos === 0;
      $("nextPage").disabled = pos + size >= count;
      $("numbers").innerHTML =
        Array.from(t.data.slice(pos, pos + size), (x, i) => {
          let v = pos + i;
          const indices = t.dims
            .slice()
            .reverse()
            .map((d) => {
              const j = v % d;
              v = Math.floor(v / d);
              return j;
            })
            .reverse();
          return (
            "<div><small>[" +
            indices.join(", ") +
            "]</small>" +
            esc(t.type === "bool" ? !!x : x) +
            "</div>"
          );
        }).join("") || "空张量";
      $("numbers").scrollTop = 0;
    }
    field.onchange = () => page(+field.value);
    $("backPage").onclick = () => page(+field.value - size);
    $("nextPage").onclick = () => page(+field.value + size);
    $("saveTensor").hidden = !t.format;
    $("saveTensor").onclick = () => download(t);
    page(0);
    $("valuesDialog").showModal();
  }
  function useArchive(file) {
    state.npz = file;
    for (const input of state.inputs) {
      input.mode = "npz";
      input.file = null;
    }
    render();
  }
  function startBundle(file, archive) {
    if (state?.file !== file) return;
    state.embedded = archive;
    useArchive(archive);
    open();
    run();
  }
  function init() {
    $("run").onclick = open;
    $("execute").onclick = run;
    $("cancelRun").onclick = () => {
      cancel();
      $("runner").close();
    };
    $("runner").oncancel = cancel;
    $("discard").onclick = () => {
      state.tensors = null;
      $("runner").close();
      refresh();
    };
    $("archive").onclick = () => $("npz").click();
    $("npz").onchange = (e) => {
      const f = e.target.files[0];
      if (!f) return;
      e.target.value = "";
      useArchive(f);
    };
    $("restoreInput").onclick = () => useArchive(state.embedded);
    for (const mode of ["random", "zero"])
      $(mode).onclick = () => {
        for (const s of state.inputs) {
          s.mode = mode;
          s.file = null;
        }
        render();
      };
    $("feedRows").onclick = (e) => {
      const a = e.target.dataset;
      if (a.edit != null) {
        state.inputs[a.edit].mode = "manual";
        state.inputs[a.edit].file = null;
        render();
      }
      if (a.fileinput != null)
        $("feedRows")
          .querySelector('[data-input="' + a.fileinput + '"]')
          .click();
    };
    $("feedRows").oninput = (e) => {
      const a = e.target.dataset;
      if (a.dim != null) state.inputs[a.i].dims[a.dim] = e.target.valueAsNumber;
      if (a.text != null) state.inputs[a.text].text = e.target.value;
    };
    $("feedRows").onchange = (e) => {
      const s = state.inputs[e.target.dataset.input],
        f = e.target.files?.[0];
      if (s && f) {
        s.file = f;
        s.mode = "file";
        render();
      }
    };
    $("inspect").addEventListener("click", (e) => {
      const step = e.target.closest("[data-op-jump]");
      if (step) {
        reveal(leaves[Number(step.dataset.opJump)]);
        return;
      }
      if (e.target.closest("[data-run]")) open();
      const el = e.target.closest("[data-live]");
      if (el) view(state.tensors.get(el.dataset.live));
    });
    $("closeValues").onclick = () => $("valuesDialog").close();
    $("valuesDialog").onclose = () => {
      for (const id of ["saveTensor", "backPage", "nextPage"])
        $(id).onclick = null;
      $("offset").onchange = null;
      $("numbers").replaceChildren();
    };
  }
  return {
    init,
    startBundle,
    isActive: (file) => state?.file === file,
    startManual(values, autoRun) {
      if (!state || state.inputs.length !== values.length) return;
      state.inputs.forEach((input, i) =>
        Object.assign(input, { text: values[i], mode: "manual", file: null }),
      );
      open();
      if (autoRun) run();
    },
    live,
    register,
    activate,
    apply,
    panel,
    edgePreview,
    viewKey(key) {
      const tensor = state?.tensors?.get(T.get(key)?.name);
      if (tensor) view(tensor);
    },
  };
})();
