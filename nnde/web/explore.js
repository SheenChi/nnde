// Both navigators address recorded event spans. Names never select a branch.
const explorer = (() => {
  const tr = (a, b) => (locale.en() ? b : a);
  let previous,
    point = 0,
    position = 0,
    focus;
  function title(f) {
    const mode = f.scenario;
    return mode === "spread"
      ? tr("模拟分散", "Simulated spread")
      : mode === "compact"
        ? tr("模拟集中", "Simulated compact")
        : tr("模拟分支", "Simulated branch");
  }
  function controls() {
    const panel = $("controlPanel"),
      seq = IR.controls;
    panel.hidden = !seq.length;
    if (panel.hidden) {
      panel.replaceChildren();
      return;
    }
    const names = {
      scalar: tr("标量", "Scalar"),
      mask: tr("掩码", "Mask"),
      capacity: tr("容量过滤", "Capacity"),
      transfer: tr("索引传输", "Transfer"),
      selection: tr("索引求值", "Index"),
    };
    const j = seq.findIndex(
      (r) => r.event >= selected.start && r.event <= selected.end,
    );
    if (j >= 0) point = j;
    const render = () => {
      const r = seq[point],
        conditional = r.event >= IR.conditionalFrom;
      let info = "";
      if (r.kind === "capacity") {
        info =
          '<div class="routeStats"><span>' +
          tr("容量 ", "Limit ") +
          r.limit +
          "</span><b>" +
          tr("保留 ", "Kept ") +
          r.selected +
          " / " +
          r.total +
          '</b></div><div class="capacityBar"><i style="width:' +
          (r.total ? (100 * r.selected) / r.total : 0) +
          '%"></i></div><small>' +
          tr("过滤 ", "Dropped ") +
          r.dropped +
          tr(" 个分配 · 轴 ", " assignments · axis ") +
          r.axis +
          "</small>";
      } else {
        info = "<code>" + esc(r.expression) + "</code>";
        if (r.kind === "scalar")
          info += "<strong> → " + String(r.value) + "</strong>";
        if (r.kind === "mask")
          info += "<b> · " + r.selected + " / " + r.total + "</b>";
      }
      panel.innerHTML =
        '<div class="routeStats"><strong>' +
        (conditional
          ? tr("条件下求值", "Conditional evaluation")
          : tr("表达式求值", "Evaluated expression")) +
        "</strong><span>" +
        (point + 1) +
        " / " +
        seq.length +
        '</span></div><div class="choiceNav"><select aria-label="' +
        tr("控制运算", "Control operation") +
        '">' +
        seq
          .map(
            (c, i) =>
              "<option " +
              (point === i ? "selected" : "") +
              ">#" +
              c.event +
              " · " +
              names[c.kind] +
              "</option>",
          )
          .join("") +
        '</select><button id="goControl">' +
        tr("定位", "Locate") +
        " ↗</button></div>" +
        info;
      panel.querySelector("select").onchange = (e) => {
        point = e.target.selectedIndex;
        render();
      };
      $("goControl").onclick = () => locate(r.event);
    };
    render();
  }
  function update() {
    const panel = $("scenarioPanel");
    panel.hidden = !IR.simulated;
    if (previous !== IR) {
      previous = IR;
      point = 0;
      position = 0;
      focus = null;
      panel.replaceChildren();
    }
    controls();
    if (panel.hidden) return;
    const list = IR.assumptions;
    if (focus !== selected) {
      const inside = list.findIndex(
        (a) => a.event >= selected.start && a.event <= selected.end,
      );
      if (inside >= 0) position = inside;
      focus = selected;
    }
    function render() {
      const a = list[position],
        r = a.kind !== "predicate";
      let stats = "";
      if (r) {
        const stride = Math.ceil(a.width / 100),
          bars = [];
        let high = 1,
          active = 0;
        for (let i = 0; i < a.width; i += stride) {
          const value = a.counts.slice(i, i + stride).reduce((sum, n) => {
            if (n) active++;
            return n + sum;
          }, 0);
          high = Math.max(high, value);
          bars.push(value);
        }
        stats =
          '<div class="routeStats"><span>' +
          a.rows +
          tr(" 行", " rows") +
          " × " +
          a.k +
          "</span><b>" +
          tr("命中 ", "Used ") +
          active +
          " / " +
          a.width +
          '</b></div><div class="routeBars">' +
          bars
            .map(
              (n, i) =>
                '<i title="' +
                i * stride +
                (stride > 1
                  ? "–" + (Math.min(a.width, (i + 1) * stride) - 1)
                  : "") +
                " · " +
                n +
                '" style="height:' +
                Math.max(8, (100 * n) / high) +
                "%;opacity:" +
                (n ? 1 : 0.16) +
                '"></i>',
            )
            .join("") +
          "</div>";
      } else
        stats =
          "<b>" +
          tr("布尔假设", "Assumed predicate") +
          " · " +
          String(a.value) +
          "</b>";
      panel.innerHTML =
        '<div class="routeStats"><strong>' +
        title(D.forward) +
        "</strong><span>" +
        (position + 1) +
        " / " +
        list.length +
        '</span></div><div class="choiceNav"><select aria-label="' +
        tr("选择假设", "Select assumption") +
        '">' +
        list
          .map(
            (q, i) =>
              "<option " +
              (i === position ? "selected" : "") +
              ">#" +
              q.event +
              " · " +
              ({ topk: "Top-K", argmax: "Argmax", "max.dim": "Max · index" }[
                q.kind
              ] || String(q.value)) +
              "</option>",
          )
          .join("") +
        '</select><button id="goAssumption">' +
        tr("定位", "Locate") +
        " ↗</button></div>" +
        stats +
        "<small>" +
        tr(
          "按假设执行，真实分支未验证。",
          "Assumptions applied. Actual path unverified.",
        ) +
        "</small>";
      panel.querySelector("select").onchange = (e) => {
        position = e.target.selectedIndex;
        render();
      };
      $("goAssumption").onclick = () => locate(a.event);
    }
    render();
  }
  function locate(event) {
    const v = leaves[event];
    reveal(v);
    // Frame direct tensor neighbors, not every node in the same layer.
    const span = [v];
    for (const l of links.values()) {
      if (l.a === v.id) span.push(nodes.get(l.b));
      if (l.b === v.id) span.push(nodes.get(l.a));
    }
    const [w, h] = dims();
    const bounds = (axis, size) => {
      const min = Math.min(...span.map((n) => n[axis] - n[size] / 2));
      const max = Math.max(...span.map((n) => n[axis] + n[size] / 2));
      return [max - min, (max + min) / 2];
    };
    const [width, cx] = bounds("x", "w"),
      [height, cy] = bounds("y", "h");
    z = Math.max(0.73, Math.min(1, (w - 50) / width, (h - 82) / height));
    x0 = w / 2 - (width * z > w - 42 ? v.x : cx) * z;
    y0 = (h - 28) / 2 - (height * z > h - 70 ? v.y : cy) * z;
    transform();
  }
  function window(rep, n) {
    const a =
      chosenRepeats.get(rep.id) ??
      Math.max(
        0,
        rep.children.findIndex((c) => c.start <= n.start && c.end >= n.end),
      );
    const out = [];
    rep.children.forEach((c, i) => {
      if (
        rep.children.length <= 12 ||
        i === 0 ||
        i === rep.children.length - 1 ||
        Math.abs(i - a) <= 2
      )
        out.push([c, i]);
      else if (out.at(-1)?.length) out.push([]);
    });
    return out;
  }
  function trail(crumbs) {
    const bar = $("trail");
    const reps = crumbs.filter(
      (c) => c.kind === "repeat" && c.children.length >= 5,
    );
    bar.innerHTML =
      '<div class="crumbLine">' +
      crumbs
        .map((v, i) =>
          i > 0 && i < crumbs.length - 2
            ? i === 1
              ? '<button data-reveal="' +
                crumbs.at(-3).id +
                '" title="' +
                esc(crumbs.slice(1, -2).map(label).join(" / ")) +
                '">…</button>'
              : ""
            : '<button data-reveal="' +
              v.id +
              '" title="' +
              esc(label(v)) +
              '">' +
              esc(cut(label(v), 22)) +
              "</button>",
        )
        .filter(Boolean)
        .join(icon("right", 12)) +
      "</div>";
    if (!reps.length) return;
    const nav = document.createElement("div");
    nav.className = "depthNav";
    bar.append(nav);
    function show(rep) {
      const i = chosenRepeats.get(rep.id) ?? 0,
        size = rep.children.length;
      nav.innerHTML =
        '<select aria-label="' +
        tr("重复组", "Repeated group") +
        '">' +
        reps
          .map(
            (r) =>
              "<option " +
              (rep === r ? "selected" : "") +
              ">" +
              esc(label(r).replace(/\s*×\s*\d+$/, "")) +
              "</option>",
          )
          .join("") +
        "</select><button " +
        (!i ? "disabled" : "") +
        ' aria-label="' +
        tr("上一层", "Previous layer") +
        '">‹</button><input type="number" aria-label="' +
        tr("层序号", "Layer number") +
        '" min="1" max="' +
        size +
        '" value="' +
        (i + 1) +
        '"><span>/ ' +
        size +
        "</span><button " +
        (i === size - 1 ? "disabled" : "") +
        ' aria-label="' +
        tr("下一层", "Next layer") +
        '">›</button>';
      const input = nav.querySelector("input"),
        btn = nav.querySelectorAll("button");
      nav.querySelector("select").onchange = (e) =>
        show(reps[e.target.selectedIndex]);
      const jump = (j) => {
        if (!Number.isInteger(j) || j < 0 || j >= size) {
          input.value = i + 1;
          return;
        }
        reveal(rep.children[j], true);
      };
      btn[0].onclick = () => jump(i - 1);
      btn[1].onclick = () => jump(i + 1);
      input.onchange = () => jump(input.valueAsNumber - 1);
      input.onkeydown = (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          input.blur();
        }
      };
    }
    show(reps.at(-1));
  }
  return { title, update, trail, window };
})();
