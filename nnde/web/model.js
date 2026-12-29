// Module registration and execution have different hierarchies. Join on
// the recorded object id and the exact event interval for a given call.
const architecture = (() => {
  let mods = [],
    calls = [],
    roots = [],
    expanded = new Set(),
    focus;
  const asArray = (v) => (Array.isArray(v) ? v : []);
  const amount = (t) => t.shape?.reduce((s, x) => s * x, 1) ?? 0;
  function weights(m) {
    if (!m) return [];
    if (m.weights) return m.weights;
    const unique = new Map();
    for (const t of m.tensors) if (!t.buffer) unique.set(t.id, t);
    for (const c of m.children) for (const t of weights(c)) unique.set(t.id, t);
    m.weights = [...unique.values()];
    m.total = m.weights.reduce((a, t) => a + amount(t), 0);
    return m.weights;
  }
  function lineage(n) {
    const a = [];
    while (n) {
      a.unshift(n);
      n = n.up;
    }
    return a;
  }
  const parentModel = (m) => lineage(m)[0];
  const within = (a, b) => b && a.start >= b.start && a.end <= b.end;
  function ports(a) {
    if (a.ins) return a;
    const ins = new Set(),
      outs = new Set();
    for (let i = a.start; i <= a.end; i++) {
      for (const key of E[i].inputs) if (first(key) < a.start) ins.add(key);
      for (const key of E[i].keys)
        if (U.get(key).some((j) => j > a.end) || D.results?.includes(key))
          outs.add(key);
    }
    const sorted = (v) => [...v].sort((x, y) => tsize(y) - tsize(x));
    a.ins = sorted(ins);
    a.outs = sorted(outs);
    if (!a.outs.length) {
      a.last = true;
      a.outs = E[a.end]?.keys.slice() || [];
    }
    return a;
  }
  function load() {
    focus = null;

    $("search").value = "";
    mods = IR.modules.map((m, id) => ({
      ...m,
      id,
      children: [],
      instances: [],
      tensors: asArray(m.tensors),
      weights: null,
      up: null,
    }));
    roots = IR.roots.map((id) => mods[id]);
    for (const m of mods) {
      m.up = mods[m.parent] || null;
      m.children = IR.children[m.id].map((id) => mods[id]);
    }
    if (D.hf)
      for (const m of mods)
        m.children.sort((a, b) =>
          a.name.localeCompare(b.name, "en", { numeric: true }),
        );
    for (const m of roots) weights(m);
    calls = C.map((c, id) => ({
      ...c,
      id,
      m: mods[c.module],
      children: [],
      ...IR.spans[id],
    }));
    for (const c of calls) {
      c.up = calls[c.parent];
      if (c.up) c.up.children.push(c);
      c.len = c.end < 0 ? 0 : c.end - c.start + 1;
      if (c.m && c.len) c.m.instances.push(c);
    }
    roots.sort((a, b) => b.total - a.total);
    expanded = new Set(roots.map((v) => v.id));
    for (const r of roots)
      for (const child of r.children)
        if (
          child.children.length &&
          (r.children.length <= 6 || child.total > 0)
        )
          expanded.add(child.id);
  }
  function treeView() {
    const q = $("search").value.trim().toLowerCase();
    const hit = (m) =>
      [m.path, m.type, ...asArray(m.aliases)]
        .join(" ")
        .toLowerCase()
        .includes(q);
    function line(m, d) {
      const sub = m.children.length > 0;
      const show = expanded.has(m.id);
      return (
        '<div class="mrow ' +
        (focus === m ? "here" : "") +
        '" style="padding-left:' +
        Math.min(55, d * 13) +
        'px" title="' +
        esc((m.path || m.type) + " · " + m.type) +
        '">' +
        (sub && !q
          ? '<button class="twist" data-foldm="' +
            m.id +
            '">' +
            icon(show ? "down" : "right", 13) +
            "</button>"
          : '<span class="twist"></span>') +
        '<button data-mid="' +
        m.id +
        '"><span class="mname">' +
        coverage.marker(m) +
        esc(q ? m.path || m.type : m.name || m.type) +
        "</span>" +
        (sub ? "<small>" + m.children.length + "</small>" : "") +
        (m.name ? '<span class="mclass">' + esc(m.type) + "</span>" : "") +
        "</button></div>" +
        (!q && show ? m.children.map((v) => line(v, d + 1)).join("") : "")
      );
    }
    $("moduleList").innerHTML = q
      ? mods
          .filter(hit)
          .map((m) => line(m, 0))
          .join("") || '<div class="empty">无匹配层</div>'
      : roots.map((m) => line(m, 0)).join("");
  }
  function focusTree(m, scroll = true) {
    focus = m;
    for (const a of lineage(focus).slice(0, -1)) expanded.add(a.id);
    treeView();
    if (scroll)
      $("moduleList")
        .querySelector(".here")
        ?.scrollIntoView({ block: "nearest" });
  }
  function context(c) {
    let p = path(leaves[c.start]);
    const labels = p
      .filter(
        (n) =>
          n.start <= c.start &&
          n.end >= c.end &&
          noteOf(n)?.label &&
          n.kind !== "repeat",
      )
      .map((n) => noteOf(n).label);
    if (labels.length) return uniq(labels).slice(-3).join(" / ");
    return (c.method || c.name) + " · #" + c.start;
  }
  function instance(m, anchor) {
    let choices = m.instances.filter((c) => c.method === "forward");
    if (!choices.length) choices = m.instances.filter((c) => c.up?.m !== m);
    if (!choices.length) choices = m.instances;
    return (
      choices.find((c) => within(c, anchor)) ||
      choices.find((c) => within(anchor || {}, c)) ||
      choices[0]
    );
  }
  function details(m) {
    if (!m) return "";
    const entries = Object.entries(m.config || {});
    return (
      '<div class="totals"><div><span>' +
      (m.hf ? "权重条目" : m.inferred ? "初始化器元素" : "模块参数量") +
      "</span><b>" +
      compact(m.hf ? m.weights.length : m.total) +
      "</b></div><div><span>直接子模块</span><b>" +
      m.children.length +
      "</b></div></div>" +
      (m.aliases?.length ? row("共享路径", m.aliases.join(", ")) : "") +
      (entries.length
        ? '<div class="spec">' +
          entries
            .map(([k, v]) =>
              row(k, Array.isArray(v) ? JSON.stringify(v) : String(v)),
            )
            .join("") +
          "</div>"
        : "") +
      (m.tensors.length
        ? "<h4>权重与缓冲区</h4>" +
          m.tensors
            .map(
              (t) =>
                '<div class="param"><b>' +
                esc(t.name) +
                "</b><code>" +
                esc(t.shape?.join(" × ") || (t.shape ? "scalar" : "未读形状")) +
                "</code><small>" +
                esc(
                  m.hf
                    ? t.key
                    : t.dtype +
                        " · " +
                        t.device +
                        " · " +
                        (t.buffer ? "缓冲区" : compact(amount(t)) + " 参数"),
                ) +
                "</small></div>",
            )
            .join("")
        : "")
    );
  }
  function tree() {
    treeView();
    const q = $("search").value.trim().toLowerCase(),
      list = $("moduleList");
    if (!q && roots.length) return;
    const index = q.startsWith("#") ? +q.slice(1) : null;
    const found =
      index != null
        ? leaves[index]
          ? [leaves[index]]
          : []
        : q
          ? allNodes.filter(
              (n) =>
                n !== root &&
                (
                  n.name +
                  " " +
                  sub(n) +
                  " " +
                  (noteOf(n)?.label || "") +
                  " " +
                  (!n.children.length
                    ? E[n.start].keys.map(tname).join(" ")
                    : "")
                )
                  .toLowerCase()
                  .includes(q) &&
                path(n)[0] === root,
            )
          : root.children;
    if (!roots.length || list.querySelector(".empty")) list.innerHTML = "";
    list.insertAdjacentHTML(
      "beforeend",
      '<div class="caption">调用与运算 · ' +
        compact(found.length) +
        "</div>" +
        found
          .slice(0, 100)
          .map(
            (n) =>
              '<button class="result" data-reveal="' +
              n.id +
              '">' +
              icon(n.kind, 14, colors[n.kind]) +
              "<span>" +
              esc(title(n)) +
              "</span><code>#" +
              n.start +
              "</code></button>",
          )
          .join(""),
    );
  }
  function toggle(id) {
    expanded.has(id) ? expanded.delete(id) : expanded.add(id);
    tree();
  }
  function collapse(initial = false) {
    expanded = new Set(roots.map((v) => v.id));
    if (initial && D.hf)
      for (const m of mods) {
        if (
          m.children.length <= 12 &&
          lineage(m).length <= 3 &&
          !/^\d+$/.test(m.name)
        )
          expanded.add(m.id);
      }
    tree();
  }
  return {
    load,
    tree,
    toggle,
    collapse,
    focusTree,
    context,
    details,
    ports,
    instance,
    get roots() {
      return roots;
    },
    get calls() {
      return calls;
    },
    get mods() {
      return mods;
    },
  };
})();
