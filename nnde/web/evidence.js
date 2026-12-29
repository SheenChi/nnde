// Evidence is derived from the current graph, never from display labels.
const evidencePanel = (() => {
  const tr = (a, b) => (locale.en() ? b : a);
  const name = (k) =>
    ({
      runtime: tr("运行记录", "Runtime"),
      scenario: tr("条件模拟", "Simulated path"),
      meta: tr("Meta 形状追踪", "Meta trace"),
      registration: tr("仅注册结构", "Registration only"),
      onnx: tr("ONNX 声明", "ONNX graph"),
      unresolved: tr("未知来源", "Unresolved"),
      sourceHint: tr("源码线索", "Source hint"),
      hypothesis: tr("静态假设", "Hypothesis"),
      localOnly: tr("内部定义，未找到入口", "Local definition, entry unknown"),
      inactive: tr("当前条件关闭", "Disabled for these inputs"),
      conditional: tr("条件分支", "Conditional"),
      static: tr("源码推断", "Inferred"),
      storage: tr("共享存储写入", "Storage write"),
      unknown: tr("来源未确认", "Unverified"),
    })[k] || k;
  function save() {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(IR.exportGraph())], {
        type: "application/json",
      }),
    );
    a.download = "nnde-graph.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }
  function update() {
    const panel = $("evidence");
    panel.hidden = false;
    const ghost = coverage.highlighted;
    const kind = ghost
      ? ghost.status === "inferred"
        ? "static"
        : "registration"
      : staticModule
        ? "registration"
        : IR.simulated &&
            (selected === root || selected?.end >= IR.conditionalFrom)
          ? "scenario"
          : IR.source;
    const key = selected === root || staticModule || ghost ? null : tkey;
    const list = edge?.reads || (key && IR.byTensor.get(key));
    const subset = edge && key ? list.filter((r) => r.key === key) : list;
    const value = key && IR.valueBasis(key);
    const measured =
      IR.source === "onnx" &&
      (value === "runtime" || (!value && runtime.live()));
    const status = IR.partial
      ? tr("部分记录", "Partial")
      : measured
        ? tr("已取值", "Measured")
        : "";
    panel.dataset.kind = kind;
    panel.querySelector("summary").textContent =
      tr("证据", "Evidence") +
      " · " +
      name(kind) +
      (status ? " · " + status : "");
    const body = $("evidenceBody");
    // Do not walk all consumers while stepping through a long trace.
    panel.ontoggle = () => {
      if (panel.open) update();
    };
    if (!panel.open) {
      body.replaceChildren();
      return;
    }
    const reason = {
      onnx: tr(
        "连线来自主图端口。运行后仅为取得的张量标注实测值，模块层级由名称和拓扑恢复。",
        "Edges follow declared ports. Only fetched tensors count as measured. Scopes are reconstructed.",
      ),
      hypothesis: tr(
        "权重目录提供层级。连线和形状是候选解释，源码行也不能证明实际执行。",
        "Weights supply paths. Edges and shapes are hypotheses, even when a source line is available.",
      ),
      scenario: tr(
        "首次假设及后续路径按条件标记，未验证真实分支或激活值。",
        "From the first assumption onward, paths are conditional. Branches and activations are unverified.",
      ),
      meta: tr(
        "合成输入经过前向计算。仅验证本次路径与形状，未验证预测值。",
        "Synthetic forward pass. Shapes and this path only, no predictions.",
      ),
      runtime: tr(
        "来自算子采集。存储写入表示别名依赖，不能确定实际读取的元素。",
        "Captured operations. Storage dependencies do not resolve individual elements.",
      ),
      registration: tr(
        "仅能确认模块存在。",
        "Only module registration is known.",
      ),
      static: tr(
        "来自本地源码分析，不参与张量播放。",
        "Local source analysis, excluded from tensor playback.",
      ),
      unknown: tr("记录缺少可靠的来源标记。", "Source metadata is missing."),
    }[kind];
    const add = (tag, text) => {
      const node = document.createElement(tag);
      node.textContent = text;
      body.append(node);
      return node;
    };
    body.replaceChildren();
    add("p", reason);
    if (key) add("b", key + " · " + name(value));
    if (subset?.length) {
      for (const r of subset.slice(0, 12)) {
        add(
          "code",
          r.key +
            " → #" +
            r.to +
            (r.port == null ? " · " : " [" + r.port + "] · ") +
            name(r.basis) +
            (r.attempt ? tr(" · 未返回", " · failed") : ""),
        );
      }
      if (subset.length > 12) add("p", "+" + (subset.length - 12));
    } else if (ghost) {
      const ids = new Set(ghost.members.map((m) => m.id));
      for (const [a, b, line] of IR.inferred
        .filter(([a, b]) => ids.has(a) || ids.has(b))
        .slice(0, 6))
        add(
          "code",
          name(IR.staticBasis(a, b, line)) +
            " · " +
            IR.modules[a].path +
            " → " +
            IR.modules[b].path +
            " · L" +
            line,
        );
    } else {
      add(
        "code",
        IR.modules.length +
          tr(" 个模块", " modules") +
          " · " +
          IR.tensors.size +
          tr(" 个张量", " tensors"),
      );
      add(
        "code",
        IR.reads.length +
          tr(" 次端口引用", " port reads") +
          " · " +
          IR.inferred.length +
          tr(" 条源码推断", " static relations"),
      );
    }
    if (D.registeredCount != null && D.registeredCount < IR.modules.length)
      add(
        "p",
        tr("注册模块 ", "Registered modules ") +
          D.registeredCount +
          tr(" · 运行时额外发现 ", " · Additional runtime modules ") +
          (IR.modules.length - D.registeredCount),
      );
    if (D.forward?.controlRetry)
      add(
        "p",
        D.forward.controlRetry.accepted
          ? tr(
              "已用显式控制输入重新执行。首次标量读取中断。",
              "Reran with explicit controls after a scalar read stopped the first pass.",
            )
          : tr(
              "控制输入重试未完成，保留原路径。",
              "Retry incomplete. Showing original path.",
            ),
      );
    if (IR.staticPaths.length) {
      const m =
        staticModule ||
        (selected && selected !== root ? moduleOf(selected) : null);
      const ids = ghost
        ? new Set(ghost.members.map((x) => x.id))
        : m
          ? new Set([m.id])
          : null;
      const group = ids
        ? IR.staticPaths.filter((r) => r.sites.some(([id]) => ids.has(id)))
        : IR.staticPaths;
      if (group.length) {
        add("b", tr("源码路径", "Source paths") + " · " + group.length);
        const site = ([id, j]) =>
          (IR.modules[id].path || "#" + id) + " 〔" + j + "〕";
        for (const r of group.slice(0, 3)) {
          const middle =
            r.kind === "via"
              ? tr(
                  " 经 " + (r.sites.length - 2) + " 个调用 ",
                  " via " + (r.sites.length - 2) + " calls ",
                )
              : " → ";
          const el = add(
            "code",
            name(r.basis) +
              " · " +
              site(r.sites[0]) +
              middle +
              site(r.sites.at(-1)) +
              " · L" +
              r.lines.at(-1),
          );
          el.title = r.sites.map(site).join(" → ");
        }
        add(
          "p",
          tr(
            "〔序号〕区分源码调用点。途经的子层保留在导出文件中。",
            "Brackets distinguish source calls. Export includes intermediate sites.",
          ),
        );
      }
    }
    if (IR.warnings.length) add("p", IR.warnings[0]);
    add("button", tr("导出图与证据 JSON", "Export evidence JSON")).onclick =
      save;
  }
  return { update, name };
})();
