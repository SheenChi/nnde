"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const cut = (s, n) =>
  String(s).length > n ? String(s).slice(0, n - 1) + "…" : String(s);
const compact = (n) => Number(n).toLocaleString("en-US");
const fmt = (x) =>
  x == null
    ? "—"
    : typeof x === "number"
      ? String(+x.toPrecision(4))
      : String(x);
const uniq = (a) => [...new Set(a)];
const base = (file) => String(file).split("/").at(-1);
const glyphs = {
  search: "M16 16l5 5 M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0",
  up: "M5 15l7-7 7 7",
  down: "M6 9l6 6 6-6",
  right: "M9 6l6 6-6 6",
  go: "M5 12h14m-6-6 6 6-6 6",
  leftPanel: "M3 4h18v16H3z M9 4v16",
  rightPanel: "M3 4h18v16H3z M15 4v16",
  export: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  open: "M3 19V5h7l2 3h9v4M3 19l3-7h16l-3 7Z",
  prev: "M6 5v14M18 5l-9 7 9 7Z",
  next: "M18 5v14M6 5l9 7-9 7Z",
  play: "M6 4l13 8-13 8Z",
  pause: "M8 5v14m8-14v14",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  locate: "M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0",
  axis: "M4 17V5h12M12 2l4 3-4 3M9 19h11V9m-3 4 3-4 3 4",
  full: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  project: "M3 4h7v6H3z M14 14h7v6h-7z M6 10v7h8m0-10h6m-3-3v6",
  module: "M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10",
  function: "M5 19h2q2 0 3-5l2-6q1-4 3-4h3M6 10h10m0 4 5 6m0-6-5 6",
  op: "M4 12h16M12 4v16M5 5l14 14M5 19 19 5",
  repeat: "M4 9V6h14m-3-3 3 3-3 3M20 15v3H6m3-3-3 3 3 3",
  range: "M3 4h18v4H3z M3 12h18v3H3z M3 19h18",
  input: "M3 12h14m-5-5 5 5-5 5M16 4h5v16h-5",
  compiled: "M5 5h14v14H5z M9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3",
  bridge: "M3 7h18l-4-4m4 14H3l4 4",
  array: "M3 4h18v16H3zM9 4v16m6-16v16M3 12h18",
  portal: "M5 19 19 5M7 5h12v12",
};
const icon = (kind, size = 16, color = "currentColor") =>
  '<svg width="' +
  size +
  '" height="' +
  size +
  '" viewBox="0 0 24 24" fill="none" stroke="' +
  color +
  '" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  (glyphs[kind] || glyphs.op) +
  '"/></svg>';
const kinds = {
  project: "项目全图",
  module: "模型模块",
  function: "函数",
  input: "输入",
  op: "算子",
  range: "运算组",
  repeat: "重复调用",
  portal: "跨层连接",
  bridge: "格式转换",
  array: "数组处理",
  compiled: "融合调用",
};
const colors = {
  project: "#116f58",
  module: "#4b60ad",
  function: "#0c8162",
  input: "#a36c24",
  op: "#47718b",
  range: "#526897",
  repeat: "#8051aa",
  portal: "#7b8996",
  bridge: "#a95b37",
  array: "#307b86",
  compiled: "#8159a7",
};
let IR,
  D,
  E,
  C,
  T,
  U,
  leaves,
  root,
  allNodes,
  selected,
  edge,
  tkey,
  visible,
  links,
  nodes,
  W,
  H,
  timer = null,
  z = 1,
  x0 = 0,
  y0 = 0;
function check(d) {
  if (
    d?.version !== 2 ||
    !Array.isArray(d.events) ||
    (!d.events.length &&
      !(
        d.registrationOnly === true &&
        d.modules?.length &&
        d.failure &&
        d.forward?.complete === false &&
        !d.calls?.length &&
        d.results?.length === 0
      )) ||
    !Array.isArray(d.calls)
  )
    throw Error("请选择由 nnde 生成的 v2 JSON 记录");
  if (d.forward) {
    const shapes = (a) =>
      Array.isArray(a) &&
      a.every((s) => Array.isArray(s) && s.every(Number.isSafeInteger));
    if (
      !Array.isArray(d.forward.rows) ||
      !d.forward.rows.every(
        (r) =>
          typeof r?.path === "string" &&
          typeof r.kind === "string" &&
          shapes(r.inputs) &&
          shapes(r.outputs),
      ) ||
      !Array.isArray(d.forward.notes) ||
      !d.forward.notes.every((n) => typeof n === "string") ||
      !d.forward.inputs ||
      !shapes(Object.values(d.forward.inputs))
    )
      throw Error("无效的 Forward 形状记录");
  }
  const known = new Set();
  d.calls.forEach((c, i) => {
    if (
      !Number.isInteger(c.parent) ||
      c.parent >= i ||
      c.parent < -1 ||
      typeof c.name !== "string" ||
      !["function", "script", "module"].includes(c.kind)
    )
      throw Error("无效调用 #" + i);
  });
  d.events.forEach((e, i) => {
    if (
      !Number.isInteger(e.call) ||
      e.call >= d.calls.length ||
      e.call < -1 ||
      typeof e.op !== "string" ||
      !Array.isArray(e.src) ||
      !Array.isArray(e.inputs) ||
      !e.inputs.every((k) => known.has(k)) ||
      !Array.isArray(e.outputs) ||
      !["op", "array", "input", "bridge", "compiled"].includes(e.kind)
    )
      throw Error("无效事件 #" + i);
    e.outputs.forEach((t, j) => {
      if (
        (t.sample &&
          (!Array.isArray(t.sample) ||
            !t.sample.every((r) => Array.isArray(r)))) ||
        !Array.isArray(t.shape) ||
        !t.shape.every((n) => typeof n === "string" || Number.isInteger(n)) ||
        (t.values && !t.values.every((r) => Array.isArray(r)))
      )
        throw Error("无效张量");
      known.add(i + ":" + j);
    });
  });
}
const first = (k) => +k.split(":")[0],
  shape = (k) => T.get(k)?.shape.join("×") || "scalar";
const briefShape = (k) =>
  T.get(k)
    ?.shape.map((v) => (typeof v === "string" && v.length > 10 ? "?" : v))
    .join("×") || "scalar";
const tsize = (k) => T.get(k).shape.reduce((v, d) => v * Number(d), 1) || 0;
const tname = (k) => D.names?.[k] || T.get(k)?.name || "";
const source = (n) => (n.call != null ? C[n.call].file : E[n.start].src[0]);
function newNode(name, kind, children = [], props = {}) {
  let n = { id: allNodes.length, name, kind, children, ...props };
  if (children.length) {
    n.start = children[0].start;
    n.end = children.at(-1).end;
    for (const sub of children) sub.parent = n;
  }
  n.len = n.end - n.start + 1;
  allNodes.push(n);
  return n;
}
function assign(parent, children) {
  parent.children = children;
  for (let c of children) c.parent = parent;
}
function pack(children, name, kind = "range") {
  return newNode(name, kind, children);
}
function spanName(arr) {
  const ops = uniq(arr.map((n) => n.name.split(".")[0]));
  const last = ops.at(-1);
  return ops.length === 1 ? last + " × " + arr.length : ops[0] + " → " + last;
}
function groupLong(arr) {
  while (arr.length > 16) {
    const step = Math.min(
      16,
      Math.ceil(arr.length / Math.min(9, Math.ceil(arr.length / 10))),
    );
    const out = [];
    for (let i = 0; i < arr.length; i += step) {
      const sub = arr.slice(i, i + step);
      out.push(sub.length === 1 ? sub[0] : pack(sub, inference.phrases(sub)));
    }
    arr = out;
  }
  return arr;
}
// Group repeated sibling calls by identity and occurrence, never by tensor shapes alone.
function sequences(arr) {
  // Only numbered siblings or repeated calls to the same module form a stack.
  // Distinct projections may share a class and implementation.
  const family = (n) => {
    const c = C[n.call],
      attr = String(c.attr || "");
    if (c.inferred && /^(Stage|Sequence) /.test(n.name)) return attr;
    if (!c.inferred && Number.isInteger(c.module)) {
      const m = IR.modules[c.module];
      // Repeated call sites and indexed containers are identities, not
      // coincidentally similar names of parallel projections.
      if (m && IR.children[m.parent]?.length && /^\d+$/.test(m.name))
        return "siblings:" + m.parent;
      return "module:" + c.module;
    }
    return c.inferred ? attr.replace(/\d+$/, "#") : inference.family(attr);
  };
  const out = [];
  for (let i = 0; i < arr.length;) {
    const a = arr[i];
    let j = i + 1;
    if (a.call != null)
      while (
        j < arr.length &&
        arr[j].call != null &&
        (arr[j].name === a.name ||
          (C[a.call].inferred &&
            inference.family(arr[j].name) === inference.family(a.name))) &&
        family(arr[j]) === family(a) &&
        story.signature(arr[j]) === story.signature(a) &&
        (!C[a.call].inferred ||
          /^\d+$/.test(a.name) ||
          (a.children.length === arr[j].children.length &&
            (a.children[0]?.kind !== "repeat" ||
              a.children[0].children.length ===
                arr[j].children[0]?.children.length) &&
            (a.len > 1 || E[a.start].op === E[arr[j].start].op))) &&
        source(arr[j]) === source(a)
      )
        j++;
    if (
      j - i >= 3 ||
      (j - i === 2 &&
        (a.name.endsWith("Block") || C[a.call]?.inferred) &&
        a.len > 1)
    ) {
      let sub = arr.slice(i, j);
      for (let k = 0; k < sub.length; k++) sub[k].ordinal = k + 1;
      const title = C[a.call].inferred
        ? a.name.replace(/[_-]?\d+$/, "") ||
          C[a.call].attr.split(".").at(-2) ||
          "Block"
        : a.name;
      out.push(pack(sub, title + " × " + sub.length, "repeat"));
      i = j;
    } else {
      out.push(a);
      i++;
    }
  }
  if (out.length < 12) return out;
  const order = new Map();
  out.forEach((n, i) => {
    if (n.call != null) {
      if (C[n.call].inferred && n.len < 2) return;
      // Concatenating a new feature after each iteration can increase
      // the next block's input width. Match the operation DAG in that case.
      const next = out[i + 1];
      const growing =
        next?.kind === "op" &&
        /^(cat|concat)$/i.test(E[next.start].op) &&
        E[next.start].inputs.some(
          (k) => first(k) >= n.start && first(k) <= n.end,
        );
      const k =
        source(n) +
        ":" +
        C[n.call].line +
        ":" +
        family(n) +
        ":" +
        story.signature(n, growing);
      if (!order.has(k)) order.set(k, []);
      order.get(k).push(i);
    }
  });
  const marks = [...order.values()]
    .filter(
      (ix) =>
        ix.length >= 3 &&
        ix.at(-1) - ix[0] >= out.length * 0.38 &&
        ix.every((k, i) => !i || k - ix[i - 1] === ix[1] - ix[0]),
    )
    .sort((a, b) => a[0] - b[0])[0];
  if (!marks) return out;
  const groups = [];
  const width = marks[1] - marks[0];
  // Prevent a final, unrelated pooling/output head being absorbed by a
  // repeated exported scope with interleaved helper ops.
  {
    const token = (v) =>
      v?.call != null ? family(v) + ":" + story.signature(v) : v?.name;
    for (const start of marks)
      for (let j = 1; j < width; j++)
        if (token(out[start + j]) !== token(out[marks[0] + j])) return out;
  }
  let end = Math.min(
    out.length,
    marks.at(-1) + Math.max(width, marks.at(-1) - marks.at(-2)),
  );
  // Keep the collection of all iterations outside the final iteration.
  const tail = out[end - 1];
  if (tail.kind === "range" && tail.children.every((v) => v.len === 1)) {
    const cutAt = tail.children.findIndex((v) => {
      const inputs = E[v.start].inputs.map(first);
      return (
        inputs.length >= 3 &&
        inputs.some(
          (i) => i >= out[marks[0]].start && i < out[marks[1]].start,
        ) &&
        inputs.some((i) => i >= out[marks.at(-1)].start)
      );
    });
    if (cutAt > 0) {
      const left = tail.children.slice(0, cutAt),
        right = tail.children.slice(cutAt);
      out.splice(
        end - 1,
        1,
        pack(left, spanName(left)),
        pack(right, spanName(right)),
      );
    }
  }
  marks.forEach((start, i) => {
    const seg = out.slice(start, marks[i + 1] ?? end);
    const title = seg.reduce((a, b) => (a.len >= b.len ? a : b)).name;
    groups.push(pack(seg, title + " · " + (i + 1)));
  });
  return [
    ...out.slice(0, marks[0]),
    pack(
      groups,
      (out[marks[0]].name.replace(/[_-]?\d+$/, "") || "Block") +
        " × " +
        groups.length,
      "repeat",
    ),
    ...out.slice(end),
  ];
}
// Adaptive ranges preserve the complete source interval. Only group
// sequential features whose recorded spatial dimensions really agree.
function spatialStages(parent, arr) {
  if (arr.length < 9 || !arr.some((v) => v.kind === "module")) return arr;
  // Keep existing numbered stage boundaries when the model provides them.
  if (
    arr.filter((v) =>
      /^(stage|layer|level)[ _-]?\d+$/i.test(
        C[v.call]?.attr?.split(".").at(-1) || v.name,
      ),
    ).length >= 2
  )
    return arr;
  const spans = [];
  for (const v of arr) {
    const dims = story.dimsOf(v).b;
    if (dims.length !== 4 || !dims.every(Number.isInteger)) break;
    const id = dims.slice(-2).join("×");
    if (spans.at(-1)?.id !== id) spans.push({ id, parts: [] });
    spans.at(-1).parts.push(v);
  }
  const count = spans.reduce((a, v) => a + v.parts.length, 0);
  if (
    spans.length < 3 ||
    spans.length > 8 ||
    count < arr.length - 2 ||
    !E.slice(parent.start, parent.end + 1).some((e) => /conv/i.test(e.op)) ||
    spans.some(({ parts }) =>
      parts.some(
        (v, i) =>
          i &&
          !ports(v).ins.some(
            (k) =>
              first(k) >= parts[i - 1].start && first(k) <= parts[i - 1].end,
          ),
      ),
    )
  )
    return arr;
  parent.showStages = true;
  return [
    ...spans.map(({ parts, id }, i) => {
      const child = pack(parts, "阶段 " + (i + 1) + " · " + id);
      child.spatial = id;
      return child;
    }),
    ...arr.slice(count),
  ];
}
function foldControls(arr) {
  // An unused scalar random draw between layers is not a data branch.
  // Group it alongside the call without changing the invocation span.
  if (arr.length < 12) return arr;
  const parts = [];
  for (let i = 0; i < arr.length; i++) {
    const n = arr[i],
      next = arr[i + 1],
      e = E[n.start];
    if (
      next?.kind === "module" &&
      n.kind === "op" &&
      n.len === 1 &&
      /^rand(\.|$)/.test(e.op) &&
      e.outputs[0]?.shape.length === 0 &&
      e.keys.every((k) => !U.get(k).length && !D.results?.includes(k))
    ) {
      parts.push(newNode(next.name, "range", [n, next], { call: next.call }));
      i++;
    } else parts.push(n);
  }
  return parts;
}
function sourceGroups(n, arr) {
  const spans = C[n.call]?.iterationSpans;
  if (spans?.length > 1) {
    const steps = [];
    let i = 0;
    for (const [k, [lo, hi]] of spans.entries()) {
      const start = i;
      while (i < arr.length && arr[i].start >= lo && arr[i].end < hi) i++;
      if (i === start) continue;
      const parts = arr.slice(start, i);
      if (parts.length === 1) steps.push(parts[0]);
      else {
        const node = pack(parts, spanName(parts));
        node.iteration = k + 1;
        steps.push(node);
      }
    }
    if (i === arr.length) arr = steps;
  }
  if (arr.length <= 11) return arr;
  const out = [];
  for (let i = 0; i < arr.length;) {
    const head = arr[i];
    let j = i + 1;
    // Pack unary functions with their sole producer. Preserve independent
    // inputs, joins and branch boundaries as separate selectable nodes.
    while (head.kind !== "input" && j < arr.length && j - i < 5) {
      const next = arr[j],
        ev = E[next.start],
        last = arr[j - 1];
      if (
        next.len !== 1 ||
        !ev.functional ||
        ev.inputs.length !== 1 ||
        first(ev.inputs[0]) !== last.end
      )
        break;
      j++;
    }
    if (j - i > 1) out.push(pack(arr.slice(i, j), spanName(arr.slice(i, j))));
    else out.push(head);
    i = j;
  }
  if (out.length <= 11) return out;
  let firstStage = out.findIndex((x) => x.kind !== "input");
  if (firstStage < 0 || firstStage > 4) firstStage = 0;
  const groups = out.slice(0, firstStage);
  const loops = out.filter((v) => C[v.call]?.iterations);
  if (loops.length && loops.length <= 4) {
    // Keep zipped containers in view. Group only the dense stretches
    // between loop boundaries, never fold a loop into its neighbours.
    let parts = [];
    const flush = () => {
      if (parts.length < 3) groups.push(...parts);
      else groups.push(pack(parts, spanName(parts)));
      parts = [];
    };
    for (const node of out.slice(firstStage, -1)) {
      if (loops.includes(node)) {
        flush();
        groups.push(node);
      } else parts.push(node);
    }
    flush();
    groups.push(out.at(-1));
    if (groups.length <= 11) return groups;
    groups.length = firstStage;
  }
  // Keep an independent conditioning projection apart from the main stream.
  while (firstStage + 1 < out.length && firstStage < 4) {
    const x = out[firstStage],
      y = out[firstStage + 1];
    if (
      !E[y.start].inputs.length ||
      E[y.start].inputs.some((k) => first(k) >= x.start)
    )
      break;
    groups.push(x);
    firstStage++;
  }
  const step = Math.ceil((out.length - firstStage - 1) / (10 - firstStage));
  for (let i = firstStage; i < out.length - 1; i += step) {
    const parts = out.slice(i, Math.min(i + step, out.length - 1));
    groups.push(parts.length === 1 ? parts[0] : pack(parts, spanName(parts)));
  }
  groups.push(out.at(-1));
  return groups;
}
function normalize(n) {
  let arr = n.children;
  if (!arr.length) return n;
  arr = arr.map(normalize);
  if (D.hf) {
    if (C[n.call]?.stack) n.kind = "repeat";
    if (D.hf.analysis?.entry && arr.length >= 10) {
      // Only compress consecutive numbered siblings with the same source
      // definition. Their individual reads remain available on expansion.
      const out = [];
      for (let i = 0; i < arr.length;) {
        const c = C[arr[i].call],
          m = c && /^(.*?)([0-9]+)$/.exec(c.attr);
        let j = i + 1;
        if (m && c.definition && c.method === "forward") {
          while (j < arr.length) {
            const next = C[arr[j].call];
            if (
              next?.definition?.join(":") !== c.definition.join(":") ||
              next.attr !== m[1] + (+m[2] + j - i)
            )
              break;
            j++;
          }
        }
        if (j - i >= 3) {
          out.push(
            pack(arr.slice(i, j), m[1].split(".").pop() + " × " + (j - i)),
          );
          i = j;
        } else out.push(arr[i++]);
      }
      arr = out;
    }
    if (n.kind === "module" && arr.length === 1 && arr[0].kind === "op") {
      leaves[n.start] = n;
      arr = [];
    }
    if (D.hf.analysis?.entry) arr = sourceGroups(n, arr);
    assign(n, n.kind === "repeat" ? arr : groupLong(arr));
    return n;
  }
  if (
    arr.length === 1 &&
    arr[0].children.length &&
    n.kind !== "project" &&
    n.kind !== "module" &&
    n.kind !== "project"
  )
    return arr[0];
  if (arr.some((a) => a.call != null)) {
    const res = [];
    for (let i = 0; i < arr.length;) {
      if (arr[i].call != null) {
        res.push(arr[i++]);
        continue;
      }
      let j = i + 1;
      while (j < arr.length && arr[j].call == null) j++;
      const seg = arr.slice(i, j);
      if (seg.length >= 3 && !seg.every((v) => v.kind === "input"))
        res.push(pack(groupLong(seg), spanName(seg)));
      else res.push(...seg);
      i = j;
    }
    arr = spatialStages(n, story.fold(sequences(foldControls(res))));
    // Repeated calls to the same projection can have different input
    // strides. Fold consecutive instances without inventing a serial edge.
    if (D.forward && arr.length > 5) {
      const compact = [];
      function singleModule(node) {
        if (node.call != null) return C[node.call];
        if (node.kind !== "range") return;
        const calls = node.children.filter((v) => v.call != null);
        if (
          calls.length === 1 &&
          node.children.every((v) => v.call != null || v.kind === "op")
        )
          return C[calls[0].call];
      }
      for (let i = 0; i < arr.length;) {
        let j = i + 1;
        const c = singleModule(arr[i]);
        if (c && Number.isInteger(c.module) && c.method === "forward")
          while (
            j < arr.length &&
            singleModule(arr[j])?.module === c.module &&
            singleModule(arr[j]).method === c.method
          )
            j++;
        if (j - i >= 5) {
          const items = arr.slice(i, j);
          items.forEach((child, i) => (child.ordinal = i + 1));
          compact.push(
            pack(items, arr[i].name + " × " + items.length, "repeat"),
          );
        } else compact.push(...arr.slice(i, j));
        i = j;
      }
      arr = compact;
    }
    function semantic(parts, title, role) {
      const v = pack(parts, title);
      v.semantic = true;
      v.flowRole = role;
      return v;
    }
    if (D.blocked && n.end === D.blocked.event) {
      const start = arr.findIndex(
        (v) => v.kind === "range" && /arange/.test(v.name),
      );
      if (start >= 0) {
        let j = start + 1;
        while (
          j < arr.length &&
          ["range", "function", "op"].includes(arr[j].kind) &&
          arr[j].end < n.end
        )
          j++;
        if (j - start > 1)
          arr.splice(
            start,
            j - start,
            semantic(arr.slice(start, j), "位置与掩码", "aux"),
          );
      }
    }
    // Keep independent outputs visible even with a long auxiliary tail.
    const aux = arr.findIndex((v) => /router_logits/.test(v.name));
    if (
      aux > 0 &&
      arr.length - aux >= 3 &&
      arr[aux].start > n.start + n.len * 0.8
    )
      arr.splice(
        aux,
        arr.length - aux,
        semantic(arr.slice(aux), "路由统计", "aux"),
      );
    // Fold feature extraction bookkeeping without hiding the projection.
    if (/get_.*features/i.test(n.name) && arr.length <= 8) {
      const j = arr.findIndex((v) => /projector|projection/i.test(v.name));
      if (j > 0 && arr[0].len > 0.75 * n.len)
        arr.splice(1, arr.length - 1, semantic(arr.slice(1), "特征投影"));
    }
    if (arr.some((v) => v.kind === "op" && /^masked_scatter/.test(v.name))) {
      for (let i = 0; i + 1 < arr.length; i++)
        if (
          /^cat/.test(arr[i].name) &&
          /^_to_copy/.test(arr[i + 1].name) &&
          E[arr[i + 1].start].inputs.includes(E[arr[i].end].keys[0])
        ) {
          arr.splice(i, 2, semantic(arr.slice(i, i + 2), "整理特征"));
          break;
        }
    }
    if (
      arr.length >= 4 &&
      /embed/i.test(n.name) &&
      /text/i.test(arr[0].name) &&
      /visual|vision|image/i.test(arr[1].name)
    ) {
      const cat = E.slice(arr[2].start, n.end + 1).find(
        (e) =>
          /^cat/.test(e.op) &&
          e.inputs.length > 1 &&
          e.outputs[0]?.shape.length === 3,
      );
      if (cat) {
        arr.splice(
          2,
          arr.length - 2,
          semantic(arr.slice(2), "序列拼接", "join"),
        );
        n.showJoin = true;
      }
    }
    if (arr.some((v) => v.kind === "op" && /^masked_scatter/.test(v.name))) {
      n.fusion = true;
      // Keep a single-port layout conversion available as one step.
      for (let i = 1; i < arr.length; i++) {
        if (
          arr[i].kind === "op" &&
          /^cat/.test(arr[i].name) &&
          E[arr[i].start].inputs.length === 1 &&
          /^squeeze/.test(arr[i - 1].name)
        ) {
          const block = pack(arr.slice(i - 1, i + 1), "整理特征");
          block.semantic = true;
          arr.splice(i - 1, 2, block);
        }
      }
    }
    if (D.forward && arr.some((v) => v.kind === "repeat")) {
      // Fold consecutive framework helpers, preserving each event underneath.
      const parts = [];
      let helpers = [];
      const flush = () => {
        if (helpers.length > 1) {
          const names = E.slice(
            helpers[0].start,
            helpers.at(-1).end + 1,
          ).flatMap((e) => e.keys.map((k) => D.names?.[k] || ""));
          const title = names.some((v) => /mask/.test(v))
            ? names.some((v) => /position/.test(v))
              ? "位置与掩码"
              : "生成掩码"
            : spanName(helpers);
          parts.push(pack(helpers, title));
        } else parts.push(...helpers);
        helpers = [];
      };
      for (const v of arr) {
        if (["function", "range", "op"].includes(v.kind)) helpers.push(v);
        else {
          flush();
          parts.push(v);
        }
      }
      flush();
      arr = parts;
    }
  }
  // At the exported graph boundary, keep major stages as separate units
  // while folding their neighboring projections and formatting operations.
  if (C[n.call]?.inferred && C[n.call].parent === -1 && arr.length > 10) {
    const parts = [];
    let run = [];
    const flush = () => {
      if (run.length)
        parts.push(
          run.length === 1
            ? run[0]
            : pack(groupLong(run), inference.phrases(run)),
        );
      run = [];
    };
    for (const v of arr) {
      if (v.len >= n.len * 0.08 || v.kind === "repeat") {
        flush();
        parts.push(v);
      } else run.push(v);
    }
    flush();
    if (parts.length >= 3 && parts.length < arr.length) arr = parts;
  }
  assign(n, groupLong(arr));
  return n;
}
function hierarchy() {
  allNodes = [];
  leaves = [];
  T = IR.tensors;
  U = IR.uses;
  root = newNode("项目全图", "project", [], { start: 0, end: E.length - 1 });
  const calls = C.map((a, i) =>
    newNode(a.name, a.kind === "script" ? "function" : a.kind, [], {
      call: i,
      start: Infinity,
      end: -1,
    }),
  );
  for (let i = 0; i < E.length; i++) {
    const e = E[i];
    e.keys = IR.keys[i];
    const leaf = newNode(e.op, e.kind, [], { start: i, end: i });
    leaves.push(leaf);
    let parent = calls[e.call] || root;
    parent.children.push(leaf);
    if (parent !== root) {
      parent.start = Math.min(parent.start, i);
      parent.end = i;
    }
  }
  for (let i = calls.length - 1; i >= 0; i--) {
    const n = calls[i],
      p = calls[C[i].parent] || root;
    if (n.end < 0) continue;
    n.len = n.end - n.start + 1;
    n.children.sort((a, b) => a.start - b.start);
    p.children.push(n);
    p.start = Math.min(p.start, n.start);
    p.end = Math.max(p.end, n.end);
  }
  root.children.sort((a, b) => a.start - b.start);
  while (
    root.children.length === 1 &&
    root.children[0].children.length &&
    root.children[0].kind === "function"
  )
    assign(root, root.children[0].children);
  normalize(root);
  while (
    root.children.length === 1 &&
    root.children[0].children.length &&
    root.children[0].kind === "function"
  )
    assign(root, root.children[0].children);
  for (const n of allNodes) {
    if (
      n.children.length === 1 &&
      n.children[0].kind === "op" &&
      n.kind !== "project"
    )
      n.single = n.children[0];
  }
}
function path(n) {
  const a = [];
  for (; n; n = n.parent) a.unshift(n);
  return a;
}
function title(n) {
  if (n.kind === "range" && !n.name.startsWith("#")) {
    const name = tname(keysFor(n)[0]);
    if (n.name.includes("→") && E[n.start].kind === "compiled")
      return E[n.start].op;
    if (name && name.length > 1 && !["input", "output", "out"].includes(name))
      return name;
  }
  if (n.ordinal) return String(n.ordinal).padStart(2, "0") + "  " + n.name;
  if (n.call != null) {
    const c = C[n.call];
    if (c.run > 1) return n.name + " · " + c.run;
  }
  return n.name;
}
function sub(n) {
  if (n.call != null) {
    const c = C[n.call];
    return c.attr ? c.attr.split(".").slice(-2).join(".") : base(c.file);
  }
  if (n.kind === "repeat") return n.children.length + " 次调用";
  if (n.kind === "range") return base(source(n)) + " · " + n.len + " 项";
  return base(source(n)) || kinds[n.kind];
}
function keysFor(n) {
  if (n.keys) return n.keys;
  const a = [],
    b = [];
  for (let i = n.start; i <= n.end; i++)
    for (let k of E[i].keys) {
      let u = U.get(k);
      if (u.length && u.at(-1) > n.end) a.push(k);
      else if (!u.length) b.push(k);
    }
  const sort = (arr) => arr.sort((k, l) => tsize(l) - tsize(k));
  n.keys = [...sort(a), ...b.reverse()];
  return n.keys;
}
function pathLine(p) {
  let d = "M" + p[0].join(" ");
  for (let i = 1; i < p.length - 1; i++) {
    const b = p[i],
      near = (a) => {
        const r = Math.min(
          0.45,
          15 / (Math.hypot(a[0] - b[0], a[1] - b[1]) || 1),
        );
        return b.map((v, j) => v + (a[j] - v) * r).join(" ");
      };
    d += " L" + near(p[i - 1]) + " Q" + b.join(" ") + " " + near(p[i + 1]);
  }
  return d + " L" + p.at(-1).join(" ");
}
function row(k, v) {
  return (
    '<div class="keyrow"><span>' +
    esc(k) +
    "</span><code>" +
    esc(v) +
    "</code></div>"
  );
}
let spread = true;
function matrix(t) {
  const wide = t.sample && spread;
  const rows = wide ? t.sample : t.values;
  if (!rows?.length)
    return (
      '<div class="note">仅元数据 · ' +
      (t.shape.includes(0) ? "空张量" : "未保存切片") +
      "</div>"
    );
  const vals = rows.flat(),
    max = Math.max(
      1e-12,
      ...vals.map((x) => (Number.isFinite(+x) ? Math.abs(+x) : 0)),
    ),
    cols = rows[0].length;
  let s =
    '<div class="row"><strong>' +
    (wide ? "全景采样" : "张量切片") +
    "</strong>" +
    (t.sample
      ? '<button id="spread" class="bare">' +
        (wide ? "看切片" : "看全景") +
        "</button>"
      : "") +
    '<span class="flex"></span><span class="mono" id="sample">' +
    rows.length +
    " × " +
    cols +
    '</span></div><div class="matrix" style="grid-template-columns:repeat(' +
    cols +
    ",1fr);--ht:" +
    Math.max(4, Math.min(26, 155 / rows.length)) +
    'px">';
  vals.forEach((v, i) => {
    const pos = (u, count, size) =>
      !wide ? u : Math.floor((u * (size - 1)) / Math.max(1, count - 1));
    const label =
      "[" +
      pos(
        Math.floor(i / cols),
        rows.length,
        t.shape.slice(0, -1).reduce((a, b) => a * b, 1),
      ) +
      ", " +
      pos(i % cols, cols, t.shape.at(-1)) +
      "] " +
      v;
    const color = Number.isFinite(+v)
      ? "rgba(" +
        (+v < 0 ? "59,110,183" : "219,111,55") +
        "," +
        (0.065 + 0.91 * Math.sqrt(Math.abs(+v) / max)) +
        ")"
      : "#946596";
    s +=
      '<div class="cell" style="background:' +
      color +
      '" data-sample="' +
      esc(label) +
      '" title="' +
      esc(label) +
      '"></div>';
  });
  s +=
    '</div><div class="row mono">−' +
    esc(fmt(max)) +
    '<div class="ramp"></div>+' +
    esc(fmt(max)) +
    "</div>";
  return (
    s +
    '<details><summary>预览数值</summary><div class="table"><table>' +
    rows
      .map(
        (r) =>
          "<tr>" + r.map((x) => "<td>" + esc(x) + "</td>").join("") + "</tr>",
      )
      .join("") +
    "</table></div></details>"
  );
}
function notify(message) {
  $("notice").textContent = message;
  $("notice").hidden = false;
  setTimeout(() => ($("notice").hidden = true), 3600);
}
const records = JSON.parse($("data").textContent);
function selectFile(i) {
  try {
    load(records[i]);
    $("file").value = i;
    for (const b of $("quick").children)
      b.setAttribute("aria-pressed", String(+b.dataset.file === i));
  } catch (e) {
    notify(e.message);
    console.error(e);
  }
}
function options() {
  $("quick").innerHTML = records
    .map((d, i) =>
      d.shortName
        ? '<button data-file="' +
          i +
          '" title="' +
          esc(d.name) +
          '">' +
          esc(cut(String(d.shortName), 17)) +
          "</button>"
        : "",
    )
    .filter(Boolean)
    .slice(0, 4)
    .join("");
  $("quick").onclick = (e) => {
    const b = e.target.closest("[data-file]");
    if (b) selectFile(+b.dataset.file);
  };
  $("file").innerHTML = records
    .map(
      (d, i) =>
        '<option value="' +
        i +
        '">' +
        esc(d.forward ? forwardView.option(d) : d.name) +
        "</option>",
    )
    .join("");
}
async function read(file) {
  if (!file || $("import").disabled) return;
  $("import").disabled = true;
  $("import").textContent = "正在解析…";
  try {
    const doc = /\.onnx$/i.test(file.name)
      ? await openOnnx(file)
      : JSON.parse(await file.text());
    check(doc);
    if (/\.onnx$/i.test(file.name)) runtime.register(doc, file);
    records.push(doc);
    options();
    selectFile(records.length - 1);
  } catch (e) {
    notify("导入失败 · " + e.message);
  } finally {
    $("import").disabled = false;
    $("import").innerHTML = icon("open") + "打开 ONNX / JSON";
  }
}
const units = (s) =>
  Array.from(s).reduce(
    (a, c) => a + (/[^\x00-\x7F]/.test(c) ? 1 : /[MW@]/.test(c) ? 0.9 : 0.58),
    0,
  );
function fitText(s, limit) {
  if (units(s) <= limit) return s;
  let v = "";
  for (const c of s) {
    if (units(v + c) > limit - 1) break;
    v += c;
  }
  return v + "…";
}
const glossary = new Map(
  Object.entries({
    concat: "拼接张量",
    batchnormalization: "批归一化",
    layernormalization: "层归一化",
    conv: "卷积",
    gemm: "矩阵乘加",
    globalaveragepool: "全局平均池化",
    maxpool: "最大池化",
    conv1d: "一维卷积",
    conv2d: "二维卷积",
    conv3d: "三维卷积",
    convolution: "卷积",
    linear: "线性变换",
    relu: "截断负值",
    gelu: "GELU 激活",
    sigmoid: "映射到 0 到 1",
    softmax: "计算概率分布",
    _softmax: "计算概率分布",
    add: "逐元素相加",
    mul: "逐元素相乘",
    sub: "逐元素相减",
    div: "逐元素相除",
    cat: "沿已有维度拼接",
    stack: "沿新维度堆叠",
    view: "调整视图",
    reshape: "重排形状",
    transpose: "交换两个维度",
    permute: "调整维度顺序",
    slice: "截取一段",
    select: "选取指定位置",
    sum: "求和",
    mean: "计算均值",
    mm: "矩阵乘法",
    bmm: "批量矩阵乘法",
    matmul: "矩阵乘法",
    addmm: "矩阵乘加",
    squeeze: "移除长度为 1 的维度",
    unsqueeze: "插入一个维度",
    layernorm: "层归一化",
    batchnorm2d: "批归一化",
    maxpool2d: "最大池化",
    adaptiveavgpool2d: "自适应平均池化",
    upsample: "上采样",
    embedding: "查找嵌入向量",
    multiheadattention: "多头注意力",
    flex_attention: "注意力计算",
    zeros: "创建全零张量",
    zeros_like: "按原形状创建零张量",
    empty: "分配张量空间",
    clone: "复制张量",
    detach: "分离梯度",
    from_numpy: "数组转为张量",
    "tensor.numpy": "张量转为数组",
    randn: "生成正态随机数",
    lstm: "长短期记忆网络",
    transformerencoderlayer: "Transformer 编码层",
    transformerencoder: "Transformer 编码器",
  }),
);
let overlay = null,
  annotations = false,
  patterns;
const noteOf = (n) =>
  annotations ? overlay?.notes?.[n.start + "-" + n.end] : null;
function labelFor(n) {
  if (D.hf?.analysis && n.len === 1 && E[n.start]?.alternatives)
    return locale.en() ? "φ · Select" : "φ · 条件选择";
  if (n.target) return (n.in.length ? "流向" : "来自") + "其他层";
  const note = noteOf(n);
  if (typeof note?.label === "string") return note.label;
  if (n.kind === "range" && !n.name.startsWith("#")) return n.name;
  if (n.kind === "repeat") return "重复执行 " + n.children.length + " 次";
  if (n.parent?.kind === "repeat")
    return "第 " + (n.parent.children.indexOf(n) + 1) + " 次调用";
  if (n.kind === "input") return tname(E[n.start].keys[0]) || "输入数据";
  const k = title(n).split(" · ")[0].toLowerCase();
  const gloss =
    glossary.get(k) || (!n.children.length && glossary.get(k.split(".")[0]));
  if (gloss) return gloss;
  if (n.kind === "range" && n.name.includes("→")) {
    let [a, b] = n.name.split(" → ").map((s) => glossary.get(s.toLowerCase()));
    if (a && b && a !== b) return a + "、" + b;
  }
  return title(n);
}
const nameKey = (k) => tname(k) || E[first(k)].op;

// One nested graph. All visible nodes partition the original event stream.
// Expanding a module only changes the endpoints used for rendering its edges.
const openGroups = new Set(),
  slices = new Map(),
  callNodes = new Map();
let groups = [],
  layoutDir = "TB",
  passNode = null,
  anchor,
  allPasses = [],
  frameById,
  ownerAt,
  staticModule = null;
const callOf = (n) => architecture.calls[n?.call];
const moduleOf = (n) => callOf(n)?.m || n?.implicit;
const ports = architecture.ports;
let wave = null,
  waves = [],
  beat = 0,
  bundleId = null,
  traced = null;
// Trace exact tensor keys first, then project onto whichever layers are open.
// Collapsing two independent operations together must not join their paths.
function traceKey(k) {
  const before = new Set(),
    upPairs = new Set(),
    after = new Set([k]);
  let stack = [k];
  while (stack.length) {
    const key = stack.pop();
    for (const input of E[first(key)].inputs) {
      upPairs.add(ownerAt[first(input)] + "_" + ownerAt[first(key)]);
      if (!before.has(input)) {
        before.add(input);
        stack.push(input);
      }
    }
  }
  stack = [k];
  while (stack.length) {
    const key = stack.pop();
    for (const i of U.get(key))
      for (const output of E[i].keys)
        if (!after.has(output)) {
          after.add(output);
          stack.push(output);
        }
  }
  const related = new Set([ownerAt[first(k)]]);
  for (const l of links.values()) {
    const dir = l.keys.some((x) => after.has(x))
      ? 1
      : upPairs.has(l.id)
        ? 2
        : 0;
    l.mark = dir;
    if (dir) {
      related.add(l.a);
      related.add(l.b);
    }
  }
  traced = { k, related };
}

function joinShape(n) {
  const e = E[n.start];
  if (
    !/^(cat|concat)$/i.test(e.op.split(".")[0]) ||
    e.inputs.length < 2 ||
    e.inputs.length > 5 ||
    !e.outputs.length
  )
    return "";
  const dims = e.inputs.map((k) => T.get(k).shape),
    target = e.outputs[0].shape;
  const axis = target.findIndex(
    (v, i) =>
      dims.every(
        (d) =>
          d.length === target.length &&
          d.every((x, j) => j === i || x === target[j]),
      ) && dims.reduce((a, d) => a + d[i], 0) === v,
  );
  return axis < 0
    ? ""
    : dims.map((d) => d[axis]).join(" + ") + " → " + target[axis];
}
const label = (n) =>
  (D.forward && forwardView.title(n)) ||
  (n.slice
    ? n.name
    : noteOf(n)?.label ||
      (n.kind === "repeat"
        ? n.name
        : n.ordinal
          ? title(n)
          : n.kind === "module"
            ? callOf(n)?.inferred && /^\d+$/.test(n.name)
              ? sub(n)
              : n.name
            : labelFor(n)));
function subtitle(n) {
  if (D.hf) {
    const c = callOf(n),
      ev = E[n.start];
    if (n.kind === "input") return "模型输入";
    if (D.hf.analysis && !D.hf.inventory && n.kind !== "range") {
      const guard = ev.guards?.at(-1);
      const caption =
        (c?.m?.type !== "Module" && c?.m?.type) || "L" + (c?.line || ev.src[1]);
      return ev.predicate && n.len === 1
        ? ev.predicate
        : (guard ? (locale.en() ? "Branch · " : "条件 · ") : "") + caption;
    }
    if (c?.caption) return c.caption;
    if (ev.op === "Masked Scatter" && !c) return "按掩码融合嵌入";
    if (ev.explain && !c && ev.op !== "Masked Scatter") return "计算示意";
    if (n.kind === "range") return n.len + " 个静态节点";
    if (c?.m) return c.m.type;
    return ev.src[1] ? "源码线索 · L" + ev.src[1] : "结构推断";
  }
  const c = callOf(n),
    m = c?.m;
  if (n.slice) return "点击展开这组调用";
  if (n.kind === "input") return E[n.start].outputs[0]?.dtype || n.name;
  if (!n.children.length && patterns.tags.get(n.start)?.length)
    return (
      patterns.tags
        .get(n.start)
        .map((t) => patternTitles[t])
        .join(" · ") +
      " / " +
      n.name
    );
  if (c?.inferred) {
    if (n.children.length === 1 && n.children[0].kind === "repeat")
      return n.children[0].name;
    return n.len === 1 ? E[n.start].op : inference.phrases(n.children);
  }
  if (n.kind === "range" && /^\d+$/.test(title(n))) return n.len + " 个算子";
  if (m && n.kind === "repeat")
    return m.path + " · " + n.children.length + " 层";
  if (n.kind === "repeat")
    return inference.phrases(
      n.children[0].children.length ? n.children[0].children : n.children,
    );
  if (c?.method === "forward" && m)
    return m.path?.split(".").slice(-2).join(".") || m.type;
  if (c && m) {
    const major = n.children.find(
      (x) => callOf(x)?.method === "forward" && x.len > 0.55 * n.len,
    );
    if (major) {
      const repeat = findStack(n);
      return repeat
        ? repeat.children[0].name + " × " + repeat.children.length
        : major.name;
    }
  }
  if (label(n) !== title(n)) return title(n);
  return n.kind === "range" ? n.name : sub(n) || kinds[n.kind];
}
function findStack(n) {
  let v = n;
  for (let i = 0; i < 6 && v; i++) {
    const repeat = v.children.find(
      (k) =>
        k.kind === "repeat" &&
        (k.children[0]?.kind === "module" ||
          (v.kind === "module" &&
            k.children[0]?.children[0]?.kind === "module")),
    );
    if (repeat) return repeat;
    v = v.children.find((k) => k.len > n.len * 0.5);
  }
}
function prep() {
  callNodes.clear();
  const walk = (n) => {
    if (n.call != null) callNodes.set(n.call, n);
    for (const c of n.children) walk(c);
  };
  walk(root);
  allPasses = [];
  const main = architecture.roots[0];
  const candidates =
    main?.instances.filter((v) => callNodes.has(v.id) && v.up?.m !== main) ||
    [];
  const totals = new Map();
  for (const v of candidates)
    totals.set(v.method, (totals.get(v.method) || 0) + v.len);
  const primary =
    candidates.sort((a, b) => totals.get(b.method) - totals.get(a.method))[0] ||
    architecture.instance(main || { instances: [] });
  if (primary?.m)
    allPasses = primary.m.instances.filter(
      (v) => v.method === primary.method && callNodes.has(v.id),
    );
  $("pass").hidden = allPasses.length < 2;
  $("pass").innerHTML =
    '<option value="">选择调用 · 共 ' +
    allPasses.length +
    " 次</option>" +
    allPasses
      .map(
        (v, i) =>
          '<option value="' +
          v.id +
          '">' +
          esc(
            i + 1 + " / " + allPasses.length + "　" + architecture.context(v),
          ) +
          "</option>",
      )
      .join("");

  entry = allPasses[0] || primary;
  if (allPasses.length === 1) prepareStages(callNodes.get(entry?.id));
}
// Open a dominant backbone if its children expose several substantial
// stages. Keep the real invocation tree inside every presentation range.
function prepareStages(main) {
  if (
    !main ||
    main.len < E.length * 0.8 ||
    main.children.length < 3 ||
    main.children.length > 16
  )
    return;
  const stages = main.children.filter(
    (n) => n.kind === "module" && n.len >= Math.max(4, main.len * 0.08),
  );
  if (stages.length < 3 || stages.length > 8) return;
  const shapes = new Set(
    stages.map((n) => story.dimsOf(n).b.join("×")).filter(Boolean),
  );
  const residuals = stages.filter((n) =>
    patterns.hits.residual.some((h) => h.i >= n.start && h.i <= n.end),
  );
  if (shapes.size < 2 && residuals.length < 2) return;
  main.showStages = true;
  if (main.children.length <= 7 || callOf(main)?.inferred) return;
  const parts = [];
  let run = [];
  function flush() {
    if (run.length > 1) parts.push(pack(run, spanName(run)));
    else parts.push(...run);
    run = [];
  }
  for (const n of main.children) {
    if (n.len <= 2 && n.kind !== "input" && n.kind !== "repeat") run.push(n);
    else {
      flush();
      parts.push(n);
    }
  }
  flush();
  assign(main, parts);
}
function load(d) {
  check(d);
  traced = null;
  runtime.activate(d);
  stop();
  const { notes, description, initialCall, ...raw } = d;
  overlay = { notes, description };
  annotations = false;
  $("annotate").hidden = !(notes || description);
  $("annotate").setAttribute("aria-pressed", "false");
  D = {
    ...raw,
    events: raw.events.map((e) => ({ ...e })),
    calls: raw.calls.slice(),
  };
  patterns = inference.detect(D.events);
  inference.restore(D, patterns.hits);
  IR = graphIR.compile(D);
  document.querySelector("footer").style.display = D.hf?.inventory
    ? "none"
    : "";
  D.results = IR.results;
  C = IR.calls;
  E = IR.events;
  document.body.classList.remove("emptyViewer");
  $("landing").hidden = true;
  layoutDir = "TB";
  slices.clear();
  openGroups.clear();
  $("play").disabled = !IR.canStep;
  $("prev").disabled = $("next").disabled = !IR.canStep;
  pause();
  story.init();
  hierarchy();
  runtime.apply();
  tensorDiff.reset();
  debugPanel.reset();
  architecture.load();
  prep();
  coverage.bind();
  forwardView.bind();
  // Static graphs already identify the complete attention motif. Counting
  // individual projections by their names would miss rotary-free encoders.
  if (D.hf && C.some((c) => c.algebra)) {
    patterns.hits.attention = [];
    for (const [i, tags] of patterns.tags) {
      const keep = tags.filter((t) => t !== "attention");
      if (keep.length) patterns.tags.set(i, keep);
      else patterns.tags.delete(i);
    }
    for (const [id, node] of callNodes)
      if (C[id].algebra) {
        patterns.hits.attention.push({ node, i: node.start, why: C[id].attr });
      }
  }
  function index(n) {
    if (n.kind === "repeat") {
      // ModuleList and other passive containers may have no forward call.
      // Match the registered common parent of this specific run of children.
      const kids = n.children.map(
        (v) => moduleOf(v) || moduleOf(v.children[0]),
      );
      const common = kids[0]?.up;
      if (
        common &&
        !common.instances.length &&
        kids.every((m) => m?.up === common)
      ) {
        n.implicit = common;
        (common.ranges ??= []).push(n);
      }
      patterns.hits.repeat.push({
        node: n,
        i: n.start,
        why: n.children.length + " 个重复单元",
      });
    }
    for (const v of n.children) index(v);
  }
  index(root);
  document.title = d.name + " · Dataflow Explorer";
  updateSummary();
  home();
}
function updateSummary() {
  const d = D;
  $("engine").textContent = d.engine;
  if (d.hf) {
    $("summary").innerHTML =
      "<strong>" +
      compact(d.modules.length) +
      " 个模块 · " +
      compact(d.hf.weights) +
      " 个权重条目</strong><div class='note'>静态推断 · 未加载完整权重</div>";
    return;
  }
  $("summary").innerHTML =
    "<strong>" +
    compact(architecture.mods.length) +
    " 个模块　" +
    compact(E.length) +
    ' 个事件</strong><div class="note">' +
    compact(T.size) +
    " 份张量 · " +
    esc(d.engine) +
    "</div>" +
    (d.warnings?.length
      ? '<div class="warn">' + esc(d.warnings.join(" · ")) + "</div>"
      : "");
}
function rangeNode(n, a, b) {
  if (a === b) return n.children[a];
  const id = n.id + "-" + a + "-" + b;
  if (!slices.has(id)) {
    const children = n.children.slice(a, b + 1);
    const s = {
      id: allNodes.length,
      name: a + 1 + " – " + (b + 1) + " · " + n.name.split(" × ")[0],
      kind: "range",
      parent: n,
      slice: true,
      children,
      start: children[0].start,
      end: children.at(-1).end,
    };
    s.len = s.end - s.start + 1;
    allNodes.push(s);
    slices.set(id, s);
  }
  return slices.get(id);
}
const chosenRepeats = new Map();
function pieces(n) {
  if (
    n.kind === "repeat" &&
    D.forward &&
    n.children.length > 8 &&
    !chosenRepeats.has(n.id) &&
    n.children[0].call != null &&
    n.children.every((c) => C[c.call]?.module === C[n.children[0].call].module)
  )
    chosenRepeats.set(n.id, 0);
  if (n.kind !== "repeat" || !chosenRepeats.has(n.id)) return n.children;
  const a = chosenRepeats.get(n.id),
    out = [];
  if (a > 0) out.push(rangeNode(n, 0, a - 1));
  out.push(n.children[a]);
  if (a < n.children.length - 1)
    out.push(rangeNode(n, a + 1, n.children.length - 1));
  return out;
}
function project() {
  groups = [];
  visible = [];
  nodes = new Map();
  ownerAt = new Int32Array(E.length);
  frameById = new Map();
  function walk(n, outer) {
    n.container = outer;
    nodes.set(n.id, n);
    if (n.children.length && openGroups.has(n.id)) {
      groups.push(n);
      frameById.set(n.id, n);
      for (const c of pieces(n)) walk(c, n);
    } else {
      visible.push(n);
      ownerAt.fill(n.id, n.start, n.end + 1);
      n.in = [];
      n.out = [];
    }
  }
  for (const c of root.children) walk(c, null);
  links = IR.project(ownerAt);
  for (const l of links.values()) {
    nodes.get(l.a).out.push(l);
    nodes.get(l.b).in.push(l);
  }
  for (const l of links.values())
    l.keys = [...l.set].sort((a, b) => tsize(b) - tsize(a));
  if (traced) traceKey(traced.k);
}
function edgeName(l) {
  if (D.hf?.analysis?.entry) {
    const names = [...new Set(l.keys.map((k) => tname(k)).filter(Boolean))];
    return l.keys.length === 1
      ? cut(names[0] || "·", 19)
      : (names.length === 1
          ? cut(names[0], 14) + " × "
          : locale.en()
            ? "Values × "
            : "数据 × ") + l.keys.length;
  }
  if (D.hf)
    return (
      briefShape(l.keys[0]) +
      (l.keys.length > 1 ? "  +" + (l.keys.length - 1) : "")
    );
  const k = l.keys[0],
    v = tname(k);
  if (!isDetailed() && !runtime.live())
    return (
      briefShape(k) + (l.keys.length > 1 ? "  +" + (l.keys.length - 1) : "")
    );
  if (
    l.keys.length === 2 &&
    v &&
    tname(l.keys[1]) &&
    v !== tname(l.keys[1]) &&
    shape(k) === shape(l.keys[1]) &&
    v.length + tname(l.keys[1]).length < 11
  )
    return v + " / " + tname(l.keys[1]) + "  " + shape(k);
  return (
    (v &&
    !/^\d+$/.test(v) &&
    !["x", "out", "input", "output", "tensor"].includes(v)
      ? cut(
          v
            .split(/[./]/)
            .at(-1)
            .replace(/_output_0$/, ""),
          19,
        ) + "  "
      : "") +
    briefShape(k) +
    runtime.edgePreview(k) +
    (l.keys.length > 1 ? "  +" + (l.keys.length - 1) : "")
  );
}
// Layout small graphs bottom-up. The bounding box of each expansion is a
// node in its parent's graph. Wires cross a boundary only for real tensors.
function layout() {
  const top = { parts: [], links: new Map() };
  for (const n of nodes.values()) {
    n.parts = [];
    n.links = new Map();
    n.entries = [];
    (n.container || top).parts.push(n);
    if (!openGroups.has(n.id)) story.measure(n);
  }
  function ancestry(n) {
    const chain = [];
    for (; n; n = n.container) chain.unshift(n);
    return chain;
  }
  for (const l of links.values()) {
    const a = ancestry(nodes.get(l.a)),
      b = ancestry(nodes.get(l.b));
    let i = 0;
    while (a[i] === b[i]) i++;
    const p = a[i - 1] || top,
      key = a[i].id + "_" + b[i].id;
    if (!p.links.has(key))
      p.links.set(key, { from: a[i], to: b[i], edges: [], keys: new Set() });
    const ref = p.links.get(key);
    ref.edges.push(l);
    l.keys.forEach((k) => ref.keys.add(k));
    l.section = ref;
    l.from = a.slice(i);
    l.to = b.slice(i);
  }
  coverage.prepare(top);
  const down = layoutDir === "TB";
  const compactOverview =
    down &&
    ((!isDetailed() &&
      (visible.length > 8 || visible.some((n) => n.design?.slim))) ||
      (visible.length + coverage.boxes.length >= 6 &&
        visible.some((v) => v.through)));
  function measure(n) {
    if (!n.parts.length) return;
    const g = new dagre.graphlib.Graph()
      .setGraph({
        rankdir: down ? "BT" : "RL",
        ranksep: compactOverview ? 8 : 19,
        nodesep: 18,
        edgesep: 13,
        marginx: n === top ? 12 : 20,
        marginy: compactOverview ? 4 : 12,
        ranker: "longest-path",
      })
      .setDefaultEdgeLabel(() => ({}));
    const tray = new Set(coverage.tray(n));
    for (const v of n.parts) {
      measure(v);
      if (tray.has(v)) continue;
      g.setNode(String(v.id), { width: v.w, height: v.h });
    }
    for (const r of n.links.values()) {
      if (r.ghost) {
        g.setEdge(String(r.to.id), String(r.from.id), {
          labelpos: "c",
          width: 66,
          height: 18,
        });
        continue;
      }
      r.keys = [...r.keys].sort((a, b) => tsize(b) - tsize(a));
      r.text =
        r.edges.length === 1
          ? edgeName(r)
          : locale.en()
            ? r.edges.length +
              " links · " +
              r.keys.length +
              " tensor" +
              (r.keys.length === 1 ? "" : "s")
            : r.edges.length + " 条支路 · " + r.keys.length + " 个张量";
      r.w = Math.ceil(units(r.text) * 12.4) + 15;
      g.setEdge(String(r.to.id), String(r.from.id), {
        labelpos: "c",
        width: r.w,
        height: 22,
      });
    }
    if (D.hf?.inventory && !n.links.size && !tray.size) {
      // File paths imply containment only. Pack independent siblings into
      // width-bounded rows without inventing graph edges for layout.
      const bound = Math.max(400, Math.min(920, dims()[0] - 84)),
        rows = [];
      for (const v of n.parts) {
        let r = rows.at(-1);
        if (!r || r.w + 14 + v.w > bound) {
          r = { w: 0, h: 0, cards: [] };
          rows.push(r);
        }
        if (r.cards.length) r.w += 14;
        r.cards.push(v);
        r.w += v.w;
        r.h = Math.max(r.h, v.h);
      }
      n.w = Math.max(...rows.map((r) => r.w)) + 36;
      let y = n === top ? 12 : 40;
      for (const r of rows) {
        let x = (n.w - r.w) / 2;
        for (const v of r.cards) {
          v.dx = x + v.w / 2;
          v.dy = y + r.h / 2;
          x += v.w + 14;
        }
        y += r.h + 14;
      }
      n.h = y + 4;
      return;
    }
    if (g.nodeCount()) dagre.layout(g);
    const head =
      n === top ? 0 : down && n.parts.length > 1 && !compactOverview ? 36 : 24;
    n.w = g.graph().width || 0;
    n.h = (g.graph().height || 0) + head;

    for (const v of n.parts) {
      if (tray.has(v)) continue;
      const p = g.node(String(v.id));
      v.dx = p.x;
      v.dy = p.y + head;
    }
    coverage.grid(n, [...tray], head);
    for (const r of n.links.values()) {
      const p = g.edge(String(r.to.id), String(r.from.id));
      r.points = p.points.reverse().map((v) => [v.x, v.y + head]);
      r.x = p.x;
      r.y = p.y + head;
    }
  }
  function place(n, x, y) {
    for (const v of n.parts) {
      v.x = x + v.dx;
      v.y = y + v.dy;
      place(v, v.x - v.w / 2, v.y - v.h / 2);
    }
    for (const r of n.links.values()) {
      r.points = r.points.map(([u, v]) => [u + x, v + y]);
      r.x += x;
      r.y += y;
      if (!Number.isFinite(r.x + r.y))
        [r.x, r.y] = r.points[Math.floor(r.points.length / 2)];
    }
  }
  measure(top);
  place(top, 0, 0);
  W = top.w;
  H = top.h;
  // Continue an external connection to its actual producer or consumer.
  function extend(chain, pt, sign) {
    const out = [];
    for (let i = 1; i < chain.length; i++) {
      const p = chain[i - 1],
        v = chain[i];
      const left = p.x - p.w / 2,
        top = p.y - p.h / 2;
      const side = sign > 0 ? 1 : -1;
      let x = down ? v.x : v.x + (side * v.w) / 2,
        y = down ? v.y + (side * v.h) / 2 : v.y;
      if (down) {
        // Parallel inputs must not converge at the top of a nested
        // frame when their actual consumers are different.
        if (v.parts.length)
          x = Math.max(v.x - v.w / 2 + 40, Math.min(v.x + v.w / 2 - 12, pt[0]));
        const near = Math.abs(pt[1] - y) < 75;
        // Route bypass inputs on their own side of the frame. Keep the
        // central port free for the preceding layer in a sequential stack.
        const right = pt[0] > p.x || (pt[0] === p.x && side > 0);
        const rail = right ? left + p.w - 11 : left + 11;
        if (!near && side < 0 && v.in?.length > 1)
          x += (right ? 1 : -1) * v.w * 0.34;
        // Independent inputs enter a row of siblings on different tracks.
        // Reserve the lower track for a tensor shared by several children.
        const split =
          near && side < 0 && p.parts.filter((s) => s.y === v.y).length > 1;
        const last = y + side * (split && pt[0] >= p.x - 1 ? 18 : 9),
          first = pt[1] + (side > 0 ? -8 : 26);
        if (near) out.push([pt[0], last], [x, last]);
        else out.push([pt[0], first], [rail, first], [rail, last], [x, last]);
      } else {
        const rail = side > 0 ? top + p.h - 8 : top + 39;
        const last = x + side * 11,
          first = pt[0] - side * 10;
        if (Math.abs(pt[0] - x) < 55) out.push([last, pt[1]], [last, y]);
        else out.push([first, pt[1]], [first, rail], [last, rail], [last, y]);
      }
      pt = [x, y];
      out.push(pt);
    }
    return out;
  }
  for (const l of links.values()) {
    const r = l.section;
    const incoming = extend(l.to, r.points.at(-1), -1);
    if (down) {
      const ports = [r.points.at(-1), ...incoming];
      for (const frame of l.to) {
        if (!frame.parts.length) continue;
        const p = ports.find(
          ([, y]) => Math.abs(frame.y - frame.h / 2 - y) < 0.1,
        );
        if (p) frame.entries.push(p[0] - frame.x + frame.w / 2);
      }
    }
    const outgoing = extend(l.from, r.points[0], 1);
    l.path = pathLine([
      ...outgoing.slice().reverse(),
      ...r.points,
      ...incoming,
    ]);
    if (r.edges.length > 1) {
      // Nested frames can have a common run on either side of the trunk.
      // Only hit-test the portion traversed by every member of this group.
      const prefix = (old, points) => {
        if (!old) return points;
        let i = 0;
        while (
          i < old.length &&
          i < points.length &&
          old[i][0] === points[i][0] &&
          old[i][1] === points[i][1]
        )
          i++;
        return old.slice(0, i);
      };
      r.sharedIn = prefix(r.sharedIn, incoming);
      r.sharedOut = prefix(r.sharedOut, outgoing);
    }
    l.x = r.x;
    l.y = r.y;
    l.w = r.w;
    l.text = r.edges.length === 1 ? r.text : edgeName(l);
  }
}
const palette = ["#8091aa", "#098679", "#4361d5", "#6782a5"];
function hot(l) {
  if (wave && coverage.emptyLink(l)) return 0;
  if (wave) return wave.has(l.a) ? 1 : wave.has(l.b) ? 2 : 0;
  if (traced) return l.mark;
  if (bundleId) return l.section === links.get(bundleId)?.section ? 1 : 0;
  if (edge) return l === edge ? 1 : 0;
  if (!selected || selected === root) return 0;
  const a = nodes.get(l.a),
    b = nodes.get(l.b),
    inside = (n) => n.start >= selected.start && n.end <= selected.end;
  return inside(a) && !inside(b)
    ? 1
    : inside(b) && !inside(a)
      ? 2
      : inside(a) && inside(b)
        ? 3
        : 0;
}
function toggler(n, x, y, minus) {
  return (
    '<g data-toggle="' +
    n.id +
    '" class="toggler" transform="translate(' +
    x +
    " " +
    y +
    ')"><rect x="-13" y="-13" width="26" height="26" rx="7" fill="#e5f2ef" stroke="#c6e4da"/><path d="M-6 0H6' +
    (minus ? "" : " M0 -6V6") +
    '" stroke="#14725d" stroke-width="1.8"/><title>' +
    (minus ? "收起" : "原位展开") +
    "</title></g>"
  );
}
function box(n) {
  const a =
    wave?.has(n.id) ||
    selected === n ||
    (edge && (edge.a === n.id || edge.b === n.id));
  const x = n.x - n.w / 2,
    y = n.y - n.h / 2,
    open = frameById.has(n.id);
  const start =
    '<g opacity="' +
    (traced && !wave && !open && !traced.related.has(n.id) ? 0.33 : 1) +
    '" data-node="' +
    n.id +
    '" class="' +
    (open ? "frame" : "node") +
    '" transform="translate(' +
    x +
    " " +
    y +
    ')"><title>' +
    esc(title(n) + " · " + n.len + " 个事件") +
    "</title>";
  const state = canvas.state(n, open);
  return coverage.decorate(
    n,
    story.box(n, start.replace('class="', 'class="' + state + " "), a, open),
    open,
  );
}
function draw() {
  canvas.beginFrame();
  const pin = $("pin");
  pin.hidden = !traced;
  if (traced) {
    pin.textContent =
      (locale.en() ? "Pinned" : "固定追踪") +
      " · " +
      cut(nameKey(traced.k), 23) +
      "  #" +
      traced.k +
      "  " +
      briefShape(traced.k) +
      "  ×";
    pin.title = (locale.en() ? "Stop tracing" : "取消追踪") + " · Esc";
  }
  const defs = palette
    .map(
      (c, i) =>
        '<marker id="arr' +
        i +
        '" viewBox="0 0 12 12" refX="11" refY="6" orient="auto" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11"><path d="M0 1L11 6L0 11Z" fill="' +
        c +
        '"/></marker>',
    )
    .join("");
  let trunks = "",
    lines = "",
    tags = "";
  for (const l of [...links.values()].sort((a, b) => hot(a) - hot(b))) {
    const h = hot(l),
      c = palette[h];
    const start =
      '<g opacity="' +
      (traced && !wave && !h ? 0.2 : 1) +
      '" class="edge" data-basis="' +
      [...l.basis].join(" ") +
      '" ' +
      (edge === l ? 'data-picked="1" ' : "") +
      'data-hot="' +
      h +
      '" data-edge="' +
      l.id +
      '"><title>' +
      esc(
        story.text(nodes.get(l.a)) +
          " → " +
          story.text(nodes.get(l.b)) +
          " · " +
          [...l.basis].map(evidencePanel.name).join(" / ") +
          " · " +
          l.keys.map((k) => nameKey(k) + " " + shape(k)).join(" / "),
      ) +
      "</title>";
    lines +=
      start +
      '<path d="' +
      l.path +
      '" stroke="transparent" stroke-width="15" fill="none"/><path class="line" d="' +
      l.path +
      (story.auxLink(l)
        ? '" stroke-dasharray="5 4'
        : D.hf
          ? '" stroke-dasharray="2 3'
          : "") +
      '" stroke="' +
      c +
      '" stroke-width="' +
      (h === 3 ? 1.9 : h ? 2.7 : 1.6) +
      '" marker-end="url(#arr' +
      h +
      ')" fill="none"/>' +
      (h &&
      !D.hf &&
      !coverage.emptyLink(l) &&
      (!wave || h === 2) &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches
        ? '<circle r="4" fill="' +
          c +
          '"><animateMotion dur="' +
          (wave ? "0.65s" : "1.7s") +
          '" path="' +
          l.path +
          '" repeatCount="' +
          (wave ? "1" : "indefinite") +
          '" fill="freeze"/></circle>'
        : "") +
      "</g>";
    const r = l.section,
      shared = r.edges.length > 1;
    let tagStart = start;
    if (shared) {
      // Hit-test the common segment separately, independent of paint order.
      if (r.edges[0] !== l) continue;
      const id = r.edges[0].id;
      tagStart =
        '<g class="edge" data-bundle="' +
        id +
        '" data-hot="' +
        Math.max(...r.edges.map(hot)) +
        '" ' +
        (bundleId === id ? 'data-picked="1"' : "") +
        "><title>" +
        esc(r.text) +
        "</title>";
      const common = pathLine([
        ...r.sharedOut.slice().reverse(),
        ...r.points,
        ...r.sharedIn,
      ]);
      trunks +=
        tagStart +
        '<path d="' +
        common +
        '" stroke="transparent" stroke-width="13" fill="none"/></g>';
    }
    tags +=
      tagStart +
      '<rect class="label" x="' +
      (l.x - l.w / 2) +
      '" y="' +
      (l.y - 11) +
      '" rx="6" width="' +
      l.w +
      '" height="22" fill="' +
      (!shared && edge === l ? c : "#fff") +
      '" stroke="' +
      (h ? c : "#cedde1") +
      '"/><text x="' +
      l.x +
      '" y="' +
      (l.y + 4) +
      '" text-anchor="middle" font-family="monospace" font-size="11.7" fill="' +
      (!shared && edge === l ? "white" : h ? c : "#4c626d") +
      '">' +
      esc(r.text) +
      "</text></g>";
  }
  $("mini").replaceChildren();
  $("graph").innerHTML =
    "<defs>" +
    defs +
    '</defs><g id="world">' +
    groups.map(box).join("") +
    coverage.render() +
    lines +
    trunks +
    tags +
    visible.map(box).join("") +
    "</g>";
  transform();
}
function dims() {
  return [$("view").clientWidth, $("view").clientHeight];
}
function transform() {
  $("world")?.setAttribute(
    "transform",
    "translate(" + x0 + " " + y0 + ") scale(" + z + ")",
  );
  canvas.sync();
  const [w, h] = dims();
  const mini = $("mini");
  mini.toggleAttribute("hidden", (W * z < w + 5 && H * z < h + 5) || w < 410);
  if (!mini.hasAttribute("hidden")) {
    mini.setAttribute("viewBox", "0 0 " + W + " " + H);
    const s = Math.max(H / 150, W / 140);
    if (!mini.firstChild)
      mini.innerHTML =
        [...links.values()]
          .map(
            (l) =>
              '<path d="' +
              l.path +
              '" stroke="#acc3c9" stroke-width="' +
              s +
              '" fill="none"/>',
          )
          .join("") +
        coverage.paths
          .map(
            (r) =>
              '<path d="' +
              pathLine(r.points) +
              '" stroke="#9979cc" stroke-dasharray="' +
              3 * s +
              " " +
              2 * s +
              '" stroke-width="' +
              s +
              '" fill="none"/>',
          )
          .join("") +
        visible
          .concat(coverage.boxes)
          .map(
            (n) =>
              '<rect x="' +
              (n.x - n.w / 2) +
              '" y="' +
              (n.y - n.h / 2) +
              '" width="' +
              n.w +
              '" height="' +
              n.h +
              '" fill="' +
              (wave?.has(n.id) || n === selected || n === coverage.highlighted
                ? "#244bb8"
                : n.ghost
                  ? "#9979cc"
                  : "#8ca4c0") +
              '"/>',
          )
          .join("") +
        '<rect fill="#375ed2" fill-opacity=".12" stroke="#3054bd" stroke-width="' +
        2 * s +
        '"/>';
    const viewport = mini.lastElementChild;
    viewport.setAttribute("x", -x0 / z);
    viewport.setAttribute("y", -y0 / z);
    viewport.setAttribute("width", w / z);
    viewport.setAttribute("height", h / z);
  }
}
function frame(n, readable = false) {
  canvas.auto();
  const [w, h] = dims();
  let width = n ? n.w : W,
    height = n ? n.h : H;
  let cx = n ? n.x : W / 2,
    cy = n ? n.y : H / 2;
  // Reserve enough context for adjacent boundary labels, including
  // the extra distance through any open ancestor frames.
  if (readable && n && frameById.has(n.id)) {
    const vertical = layoutDir === "TB";
    const belongs = (id) => {
      const v = nodes.get(id);
      return v.start >= n.start && v.end <= n.end;
    };
    const center = vertical ? cy : cx,
      size = vertical ? height : width;
    let before = 0,
      after = 0;
    for (const l of links.values()) {
      const from = belongs(l.a),
        to = belongs(l.b);
      if (from === to) continue;
      const delta = (vertical ? l.y : l.x) - center,
        pad = vertical ? 19 : l.w / 2 + 10;
      if (to) before = Math.max(before, -delta + pad - size / 2);
      else after = Math.max(after, delta + pad - size / 2);
    }
    const limit = vertical ? 110 : 185;
    before = Math.min(limit, before);
    after = Math.min(limit, after);
    if (vertical) {
      height += before + after;
      cy += (after - before) / 2;
    } else {
      width += before + after;
      cx += (after - before) / 2;
    }
  }
  const r = Math.min((w - 36) / width, (h - 54) / height, 1.12);
  z = Math.max(readable ? Math.min(0.67, (w - 36) / 310) : 0.001, r);
  x0 = width * z > w - 20 ? 18 - (cx - width / 2) * z : w / 2 - cx * z;
  y0 = height * z > h - 48 ? 24 - (cy - height / 2) * z : (h - 22) / 2 - cy * z;
  if (n?.ghost && readable && w >= 410) {
    // Keep the active card clear of the overview map in the lower right.
    const g = coverage.highlighted;
    if (g && (g.y + g.h / 2) * z + y0 > h - 165) {
      const left = (g.x - g.w / 2) * z + x0;
      const right = left + g.w * z;
      x0 -= Math.min(Math.max(0, left - 18), Math.max(0, right - w + 150));
    }
  }
  transform();
}
function center(n) {
  if (!n) return;
  const [w, h] = dims();
  z = Math.max(z, Math.min(0.97, (w - 20) / 305));
  x0 = w / 2 - n.x * z;
  y0 = Math.max(h / 2 - n.y * z, 30 - (n.y - n.h / 2) * z);
  transform();
}
function zoom(f, x, y) {
  const next = Math.abs(z * f - 1) < 1e-10 ? 1 : canvas.clampScale(z * f);
  const r = next / z;
  x0 = x - (x - x0) * r;
  y0 = y - (y - y0) * r;
  z = next;
  canvas.contain();
  canvas.paint();
}
function select(n, k, l = null, pan = false, bundle = null) {
  if (!n) return;
  coverage.clear();
  bundleId = bundle;
  selected = n;
  staticModule = null;
  edge = l;
  ports(n);
  tkey = k || story.dimsOf(n).outKey || n.ins[0];
  const pass = allPasses.find((c) => n.start >= c.start && n.end <= c.end);
  anchor = pass || (allPasses.length < 2 ? entry : null);
  passNode = callNodes.get(anchor?.id);
  $("pass").value = pass ? String(pass.id) : "";
  $("forward").hidden = !passNode || !!D.hf;
  const m =
    n === root
      ? architecture.roots[0]
      : path(n).reverse().map(moduleOf).find(Boolean);
  if (!$("search").value && architecture.roots.length)
    architecture.focusTree(m, !wave);
  draw();
  inspect();
  timeline();
  if (pan) center(n);
}
function update(n, pan = true) {
  project();
  layout();
  select(nodes.get(n?.id) || visible[0]);
  if (pan) center(selected);
}
function expose(n) {
  const p = path(n);
  for (let i = 1; i < p.length - 1; i++) {
    const a = p[i];
    openGroups.add(a.id);
    if (a.kind === "repeat" && a.children.length >= 5 && !p[i + 1].slice)
      chosenRepeats.set(a.id, a.children.indexOf(p[i + 1]));
  }
}
// Snapshot the coarse graph separately from the current zoom and expanded
// nodes. Membership uses the original inclusive event spans.
let entry, overviewNodes, locator;
const summaries = new Map();
function isDetailed() {
  return (
    coverage.detailed ||
    visible.length !== overviewNodes.length ||
    visible.some((n, i) => overviewNodes[i] !== n)
  );
}
function moduleRows(v) {
  return v.children
    .filter((x) => x.kind === "module" || x.kind === "repeat")
    .slice(0, 10);
}
function summarize(v) {
  if (D.hf) {
    const end = D.results.find((k) => first(k) >= v.start && first(k) <= v.end);
    const input = E[v.start].kind === "input";
    const key = end || E[v.end].keys[0];
    return {
      rows: [],
      passes: [],
      boundary: input ? "输入" : end ? "输出" : "",
      desc: briefShape(key),
      outputName: end && D.hf.languageOutput ? "Logits" : "",
    };
  }
  const passes = allPasses.filter((c) => c.start >= v.start && c.end <= v.end);
  const exemplar = callNodes.get(passes[0]?.id);
  const rows =
    exemplar && (passes.length > 1 || exemplar === v)
      ? moduleRows(exemplar)
      : allPasses.length === 1 &&
          v.parent?.call === entry?.id &&
          v.kind === "module" &&
          v.len > E.length * 0.24 &&
          v.children.length >= 3
        ? moduleRows(v)
        : [];
  const onnx = D.forward || D.engine?.startsWith("ONNX");
  const result = onnx
    ? D.results?.find((k) => first(k) >= v.start && first(k) <= v.end)
    : null;
  const isStart = onnx ? E[v.start].kind === "input" : !v.in.length,
    isEnd = onnx ? !!result : !v.out.length;
  const boundary =
    isStart && isEnd ? "起止" : isStart ? "输入" : isEnd ? "输出" : "";
  const key = result || (isStart ? E[v.start].keys[0] : story.dimsOf(v).outKey);
  const desc = key ? briefShape(key) : "";
  const outputName = isEnd && D.results?.includes(key) ? tname(key) : "";
  return { rows, passes, boundary, desc, outputName };
}
function buildLocator() {
  const g = new dagre.graphlib.Graph()
    .setGraph({
      rankdir: "TB",
      ranksep: 12,
      nodesep: 12,
      edgesep: 7,
      marginx: 1,
      marginy: 2,
    })
    .setDefaultEdgeLabel(() => ({}));
  for (const n of overviewNodes)
    g.setNode(String(n.id), {
      width: 112,
      height: 25 + summaries.get(n.id).rows.length * 19,
    });
  for (const l of links.values()) g.setEdge(String(l.a), String(l.b));
  dagre.layout(g);
  locator = g;
}
function showLocation() {
  const host = $("location"),
    g = locator;
  if (!isDetailed() || !g) {
    host.hidden = true;
    return;
  }
  host.hidden = false;
  const active = (n) => n.start <= selected.end && n.end >= selected.start;
  const { width, height } = g.graph();
  const title =
    '<div class="row"><b>全图位置</b><span class="flex"></span><button class="bare" id="backOverview">返回总览</button></div>';
  const item = (n) => {
    const v = g.node(String(n.id)),
      on = active(n);
    const c = summaries.get(n.id);
    const rows =
      c.rows.length && c.passes.includes(anchor)
        ? moduleRows(passNode).slice(0, c.rows.length)
        : c.rows;
    const items = rows
      .map((r, i) => {
        const hit = r.start <= selected.start && r.end >= selected.end;
        return (
          '<g class="minor" data-repeat="' +
          r.id +
          '" transform="translate(3 ' +
          (24 + i * 19) +
          ')"><title>' +
          esc(label(r) + " · " + subtitle(r)) +
          '</title><rect width="106" height="18" rx="3" fill="' +
          (hit ? "#10715d" : "#ffffff") +
          '"/><text x="53" y="13" text-anchor="middle" font-size="11" fill="' +
          (hit ? "white" : "#426078") +
          '">' +
          esc(fitText(story.text(r), 9)) +
          "</text></g>"
        );
      })
      .join("");
    return (
      '<g transform="translate(' +
      (v.x - 56) +
      " " +
      (v.y - v.height / 2) +
      ')"><g data-reveal="' +
      n.id +
      '"><title>' +
      esc(label(n)) +
      '</title><rect width="112" height="' +
      v.height +
      '" rx="5" fill="' +
      (on ? (items ? "#dbf3e9" : "#10715d") : "#f3f6f8") +
      '" stroke="' +
      (on ? "#09634f" : "#dce6e9") +
      '"/><text x="56" y="17" text-anchor="middle" font-weight="' +
      (on ? "650" : "500") +
      '" font-size="12" fill="' +
      (on ? (items ? "#0b5d4c" : "#fff") : "#344c60") +
      '">' +
      esc(
        fitText(
          story.text(n) +
            (story.info(n).stack
              ? " × " + story.info(n).stack.children.length
              : ""),
          8.6,
        ),
      ) +
      "</text></g>" +
      items +
      "</g>"
    );
  };
  const arrow = (e) => {
    const pts = g.edge(e).points,
      p = pts.at(-1);
    return (
      '<path d="' +
      pathLine(pts.map((v) => [v.x, v.y])) +
      '" fill="none" stroke="#84a1ac" stroke-width="1.4"/><path d="M' +
      p.x +
      " " +
      p.y +
      'l-3 -4h6Z" fill="#84a1ac"/>'
    );
  };
  host.innerHTML =
    title +
    (width <= 277 && height <= (runtime.live() ? 140 : 380)
      ? '<svg width="' +
        width +
        '" height="' +
        height +
        '" viewBox="0 0 ' +
        width +
        " " +
        height +
        '">' +
        g.edges().map(arrow).join("") +
        overviewNodes.map(item).join("") +
        "</svg>"
      : '<div class="stages">' +
        overviewNodes
          .map(
            (n, i) =>
              '<button class="' +
              (active(n) ? "here" : "") +
              '" data-reveal="' +
              n.id +
              '">' +
              (i + 1) +
              "　" +
              esc(label(n)) +
              "</button>",
          )
          .join("") +
        "</div>");
  $("backOverview").onclick = () => {
    home();
    if (innerWidth <= 760) document.body.classList.add("noRight");
  };
  host.querySelector(".here")?.scrollIntoView({ block: "nearest" });
}
const patternTitles = {
  residual: "残差候选",
  attention: "注意力",
  repeat: "重复块",
  split: "分支",
  merge: "汇合",
};
function patternNote(i) {
  return (
    '<div class="signals">' +
    patterns.tags
      .get(i)
      .map(
        (t) =>
          "<b>" +
          patternTitles[t] +
          "</b> " +
          esc(patterns.hits[t].find((h) => h.i === i)?.why),
      )
      .join("<br>") +
    "</div>"
  );
}
function patternPanel() {
  const sections = Object.entries(patternTitles)
    .map(([kind, title]) => {
      const list = patterns.hits[kind];
      if (!list.length) return "";
      return (
        '<details class="detected" data-pattern="' +
        kind +
        '"><summary>' +
        title +
        "<strong>" +
        list.length +
        '</strong></summary><div class="matches"></div></details>'
      );
    })
    .join("");
  return sections ? "<section><h3>自动识别</h3>" + sections + "</section>" : "";
}
$("inspect").addEventListener(
  "toggle",
  (e) => {
    const kind = e.target.dataset.pattern;
    if (!kind || !e.target.open) return;
    const el = e.target.querySelector(".matches");
    if (el.childElementCount) return;
    const list = patterns.hits[kind];
    let index = 0;
    function more() {
      const start = index;
      el.querySelector(".more")?.remove();
      for (; index < Math.min(list.length, start + 64); index++) {
        const h = list[index],
          n = h.node || leaves[h.i];
        const pathName = path(n)
          .reverse()
          .map(moduleOf)
          .find((m) => m?.path)?.path;
        const text = h.node
          ? label(n)
          : [pathName, n.name].filter(Boolean).join(" · ");
        const b = document.createElement("button");
        b.innerHTML =
          "<span>" +
          esc(text) +
          "</span><small>" +
          esc(h.why) +
          " · #" +
          h.i +
          "</small>";
        b.onclick = () => {
          reveal(n, !!h.node);
          if (innerWidth <= 760) document.body.classList.add("noRight");
        };
        el.append(b);
      }
      if (index < list.length) {
        const b = document.createElement("button");
        b.className = "more";
        b.textContent = "更多结果";
        b.onclick = more;
        el.append(b);
      }
    }
    more();
  },
  true,
);

function inspectOverview() {
  if (D.hf) {
    $("inspect").innerHTML =
      hubOverview(D.hf.structureOnly ? "" : story.overview()) + patternPanel();
    $("inspect").parentNode.scrollTop = 0;
    $("saveHF").onclick = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(
        new Blob([JSON.stringify(records[+$("file").value])], {
          type: "application/json",
        }),
      );
      a.download = D.name.replaceAll("/", "-") + ".json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };
    return;
  }
  const r = architecture.roots,
    info = $("inspect");
  const branches = overviewNodes.filter(
    (n) =>
      summaries.get(n.id).rows.length && summaries.get(n.id).passes.length > 1,
  );
  const name = !D.forward && r.length === 1 ? r[0].type : D.name;
  let html =
    '<section><div class="nodeheader"><span class="tag">模型总览</span><span class="flex"></span><span class="note">' +
    (overviewNodes.length + coverage.boxes.filter((g) => !g.open).length) +
    ' 个节点</span></div><h2 title="' +
    esc(name) +
    '">' +
    esc(cut(name, 34)) +
    "</h2>";
  if (r.length === 1)
    html +=
      '<div class="totals"><div><span>' +
      (r[0].inferred ? "初始化器元素" : "模型参数量") +
      "</span><b>" +
      compact(r[0].total) +
      "</b></div><div><span>" +
      (r[0].inferred ? "推断模块" : "注册模块") +
      "</span><b>" +
      compact(architecture.mods.length) +
      "</b></div></div>";
  if (annotations && typeof overlay.description === "string")
    html += '<p class="description">' + esc(overlay.description) + "</p>";
  if (r[0]?.inferred)
    html +=
      '<p class="note">按导出路径和算子结构推断层级。初始化器按名称去重，包含缓冲区。</p>';
  html += "</section>";
  if (D.failure)
    html +=
      '<section class="cutoff"><b>' +
      (D.registrationOnly
        ? locale.en()
          ? "Structure only"
          : "仅注册结构"
        : locale.en()
          ? "Forward interrupted"
          : "前向中断") +
      "</b><p>" +
      esc(D.failure) +
      "</p></section>";
  if (D.blocked && leaves[D.blocked.event]) {
    const k = D.blocked.event;
    html +=
      '<section class="cutoff"><b>' +
      (locale.en()
        ? "Partial trace · no model output"
        : "部分追踪 · 无模型输出") +
      "</b><p>" +
      coverage.reason() +
      (D.blocked.error
        ? "<details><summary>" +
          (locale.en() ? "Original error" : "原始错误") +
          "</summary><code>" +
          esc(D.blocked.error) +
          "</code></details>"
        : "") +
      '</p><button class="wide" data-reveal="' +
      leaves[k].id +
      '">' +
      (locale.en() ? "Go to stop" : "定位停止点") +
      " #" +
      k +
      " · " +
      esc(D.blocked.op) +
      "</button></section>";
  }
  html += coverage.summary();
  if (!D.blocked && !D.failure) html += story.overview();
  if (!D.hf && !D.blocked && !D.failure) {
    const hits = C.filter(
      (c) =>
        /(?:^|\.)experts\.(?:expert_?)?\d+$/.test(c.attr || "") &&
        c.method === "forward",
    );
    if (hits.length) {
      const first = E.findIndex((e) => e.op === "nonzero");
      const known = hits.filter((c) => Array.isArray(c.firstInputShape));
      const empty = known.filter((c) => c.firstInputShape.includes(0)).length;
      html +=
        "<section><h3>" +
        (IR.simulated
          ? locale.en()
            ? "Simulated expert calls"
            : "模拟专家调用"
          : locale.en()
            ? "Executed expert calls"
            : "实际专家调用") +
        " · " +
        hits.length +
        "</h3>" +
        (known.length
          ? '<p class="routeCount">' +
            (locale.en() ? "Nonempty first input" : "首输入非空") +
            " <b>" +
            (known.length - empty) +
            "</b> · " +
            (locale.en() ? "Empty" : "为空") +
            " <b>" +
            empty +
            "</b>" +
            (hits.length > known.length
              ? " · " +
                (locale.en() ? "Unknown " : "未知 ") +
                (hits.length - known.length)
              : "") +
            "</p>"
          : "") +
        '<p class="note">' +
        (locale.en()
          ? "Counts are specific to this input. Python control flow can interrupt tensor paths."
          : "次数仅对应本次输入。专家选择进入 Python 控制流时，张量路径可能中断。") +
        "</p>";
      if (first >= 0)
        html +=
          '<button class="wide" data-reveal="' +
          leaves[first].id +
          '">nonzero · #' +
          first +
          "</button>";
      html += "</section>";
    }
  }
  if (D.forward) html += forwardView.overview();
  html += runtime.panel(root, null);
  html += patternPanel();
  if (branches.length)
    html +=
      "<section><h3>分支内的模型调用</h3><p>图中的层名可直接点击，默认展开该分支的首次调用。也可以选择下方编号。</p>" +
      branches
        .map((n) => {
          const c = summaries.get(n.id);
          return (
            "<h4>" +
            esc(label(n)) +
            " · " +
            c.passes.length +
            ' 次</h4><div class="steps">' +
            c.passes
              .map(
                (v, i) =>
                  '<button data-repeat="' +
                  callNodes.get(v.id).id +
                  '" title="' +
                  esc(architecture.context(v)) +
                  '">' +
                  (i + 1) +
                  "</button>",
              )
              .join("") +
            "</div>"
          );
        })
        .join("") +
      "</section>";
  for (const [heading, filter] of [
    ["输入", (v) => ["输入", "起止"].includes(summaries.get(v.id).boundary)],
    ["输出", (v) => ["输出", "起止"].includes(summaries.get(v.id).boundary)],
  ]) {
    html +=
      "<section><h3>" +
      heading +
      "</h3>" +
      overviewNodes
        .filter(filter)
        .map(
          (v) =>
            '<button class="wide endpoint" data-reveal="' +
            v.id +
            '"><b>' +
            esc(label(v)) +
            "</b><code>" +
            esc(summaries.get(v.id).desc) +
            "</code></button>" +
            (noteOf(v)?.text ? "<p>" + esc(noteOf(v).text) + "</p>" : ""),
        )
        .join("") +
      "</section>";
  }
  info.innerHTML = html;
  if (D.forward) forwardView.connect();
  info.parentNode.scrollTop = 0;
}

function home() {
  stop();
  coverage.reset();
  $("search").value = "";
  architecture.collapse(true);
  openGroups.clear();
  chosenRepeats.clear();
  summaries.clear();
  // Open only wrappers around a single model. Keep independent passes and
  // parallel branches folded.
  let n = root;
  while (
    n.children.length === 1 &&
    n.children[0].children.length &&
    n.children[0].kind !== "repeat"
  ) {
    n = n.children[0];
    openGroups.add(n.id);
    if (n.kind === "module") break;
  }
  let main = callNodes.get(entry?.id);
  // A delegated method can own the entire forward pass. Expose its
  // branches while preserving the parent call as an expandable frame.
  if (IR.source === "runtime" && allPasses.length === 1 && main) {
    for (let depth = 0; depth < 4 && main.children.length === 1; depth++) {
      const next = main.children[0];
      if (
        next.kind !== "module" ||
        !next.children.length ||
        moduleOf(next) !== moduleOf(main)
      )
        break;
      openGroups.add(main.id);
      main = next;
    }
  }
  if (
    main &&
    allPasses.length === 1 &&
    main.len > E.length * 0.5 &&
    !path(main).some((x) => x.kind === "repeat")
  ) {
    expose(main);
    const standalone = root.children.every(
      (v) => v === callNodes.get(entry?.id) || v.kind === "input",
    );
    if (
      main.children.length > 1 &&
      (main.showStages || main.children.length <= (standalone ? 10 : 6))
    )
      openGroups.add(main.id);
  }
  if (
    main &&
    openGroups.has(main.id) &&
    !D.hf &&
    !callOf(main)?.inferred &&
    allPasses.length === 1
  ) {
    const paired =
      main.children.filter((v) => v.kind === "module" && v.len > 0.2 * E.length)
        .length >= 2;
    const body = main.children.find(
      (v) => v.kind === "module" && v.len > 0.65 * E.length,
    );
    if (
      !paired &&
      body &&
      body.children.length > 1 &&
      body.children.length + main.children.length <= 12 &&
      (D.forward || body.len > E.length * 0.85 || body.showStages)
    ) {
      openGroups.add(body.id);
      for (const join of body.children.filter(
        (v) => v.fusion && v.children.length <= 6,
      )) {
        openGroups.add(join.id);
        for (const branch of join.children)
          if (
            branch.len > join.len * 0.7 &&
            branch.children.length > 1 &&
            branch.children.length <= 4 &&
            branch.kind === "module"
          )
            openGroups.add(branch.id);
      }
    }
  }
  if (D.hf && main && openGroups.has(main.id)) {
    for (const n of main.children)
      if (
        n.kind === "module" &&
        n.len > E.length * 0.8 &&
        n.children.length > 1 &&
        n.children.length <= 6
      )
        openGroups.add(n.id);
  }
  if (main && callOf(main)?.inferred) {
    let cursor = main;
    for (let k = 0; k < 5 && cursor?.children.length; k++) {
      openGroups.add(cursor.id);
      cursor = cursor.children.find(
        (c) =>
          c.kind === "module" &&
          c.len > main.len * 0.65 &&
          cursor.children.length <= 4 &&
          c.children.length <= 6,
      );
    }
  }
  // A stop is a boundary of observation, never a return value. Reveal
  // the enclosing route without opening every operator of the prefix.
  if (D.blocked && leaves[D.blocked.event]) {
    let count = 0;
    for (const n of path(leaves[D.blocked.event])) {
      if (n === root || !n.children.length) continue;
      if (
        count + n.children.length > (coverage.active ? 3 : 9) ||
        n.kind === "range" ||
        n.kind === "repeat"
      )
        break;
      openGroups.add(n.id);
      count += n.children.length - 1;
    }
  }
  for (const n of allNodes) {
    if (!n.parent || !openGroups.has(n.parent.id) || n.kind !== "module")
      continue;
    if (
      n.showJoin ||
      (n.children.length === 2 &&
        /get_.*features/.test(n.name) &&
        n.children[1].semantic)
    )
      openGroups.add(n.id);
    if (
      n.len > E.length * 0.75 &&
      n.children.length >= 2 &&
      n.children.length <= 6 &&
      n.children.every((v) => /stage$/i.test(v.name) && v.kind === "module")
    ) {
      openGroups.add(n.id);
      n.children.forEach((child, i) => {
        child.stageIndex = i + 1;
      });
    }
  }
  // Expose a positional branch when a dominant encoder still encloses a
  // large stack. Keep the repeat itself folded until requested.
  for (const v of allNodes) {
    if (
      v.kind === "module" &&
      v.len > 0.85 * E.length &&
      v.parent &&
      openGroups.has(v.parent.id) &&
      v.children.length <= 5 &&
      v.children.some((k) => k.kind === "repeat" && k.len > 0.8 * v.len) &&
      v.children.some((k) => /positional|pos_conv/.test(k.name.toLowerCase()))
    )
      openGroups.add(v.id);
  }
  coverage.openBoundary();
  function compose() {
    project();
    overviewNodes = visible.slice();
    summaries.clear();
    for (const v of overviewNodes) summaries.set(v.id, summarize(v));
    if (overviewNodes.length) buildLocator();
    else locator = null;
    layout();
  }
  compose();
  if (
    D.hf?.analysis?.entry &&
    visible.filter((v) => v.kind !== "input").length === 1
  ) {
    const body = visible.find((v) => v.kind !== "input");
    if (body?.children.length) {
      openGroups.add(body.id);
      compose();
    }
  }
  if (
    (coverage.active || D.hf?.analysis?.entry) &&
    (D.hf?.analysis?.entry ||
      D.forward?.complete != null ||
      IR.partial ||
      IR.source === "runtime") &&
    E.length &&
    (!visible.some((n) => n.stageIndex || n.spatial) ||
      (IR.partial && !D.forward)) &&
    !groups.some((n) => n.fusion || n.showJoin)
  ) {
    const [w, h] = dims();
    const scale = () => Math.min((w - 36) / W, (h - 54) / H);
    // Reduce nesting before shrinking the text. Preserve the root, any
    // visible repeated suffix and its connection to the execution prefix.
    const minReadable = IR.source === "runtime" ? 0.59 : 0.69;
    for (let i = 0; i < 6 && scale() < minReadable; i++) {
      const group = groups
        .filter(
          (n) =>
            n.container &&
            n !== main &&
            !(
              D.hf?.analysis?.entry &&
              n.len >= E.length - E.filter((e) => e.kind === "input").length
            ) &&
            (n.children?.length > 1 ||
              (IR.source === "runtime" && n.parts?.length > 1)),
        )
        .sort((a, b) => b.w * b.h - a.w * a.h)[0];
      if (!group) break;
      const prev = scale(),
        count = coverage.boxes.length,
        linksBefore = coverage.paths.length;
      openGroups.delete(group.id);
      compose();
      if (
        scale() <= prev ||
        (count && !coverage.boxes.length) ||
        (linksBefore && !coverage.paths.length)
      ) {
        openGroups.add(group.id);
        compose();
        break;
      }
    }
  }
  select(root);
  frame(null);
}
function reveal(n, open = false) {
  if (!n) return;
  stop();
  expose(n);
  if (open && n.children.length) {
    openGroups.add(n.id);
    if (
      n.kind === "repeat" &&
      n.children.length > 8 &&
      !chosenRepeats.has(n.id)
    )
      chosenRepeats.set(n.id, 0);
  }
  update(n, false);
  if (open) frame(selected, true);
  else center(selected);
}
function toggleNode(n) {
  if (n === root || !n?.children.length) return;
  stop();
  const [w, h] = dims(),
    x = n.x * z + x0,
    y = (n.y - n.h / 2) * z + y0;
  if (openGroups.has(n.id)) {
    openGroups.delete(n.id);
  } else {
    openGroups.add(n.id);
    if (
      n.kind === "repeat" &&
      n.children.length >= 5 &&
      !chosenRepeats.has(n.id)
    )
      chosenRepeats.set(
        n.id,
        Math.max(
          0,
          n.children.findIndex(
            (x) => anchor && anchor.start >= x.start && anchor.end <= x.end,
          ),
        ),
      );
    if (n.kind === "repeat") {
      const unit = n.children[chosenRepeats.get(n.id) ?? 0];
      if (unit.children.length && unit.children.length <= 12)
        openGroups.add(unit.id);
    }
    if (
      n.children.length === 1 &&
      n.children[0].children.length &&
      n.children[0].kind !== "repeat" &&
      n.children[0].name !== n.name
    )
      openGroups.add(n.children[0].id);
  }
  update(n, false);
  if (!isDetailed() || (W * 0.78 < w - 36 && H * 0.78 < h - 54))
    return frame(null);
  if (openGroups.has(n.id)) {
    const unit = n.kind === "repeat" && n.children[chosenRepeats.get(n.id)];
    return frame(unit || n, true);
  }
  z = Math.max(z, Math.min(0.8, (w - 30) / 290));
  x0 =
    (n.w * z > w * 0.5 ? w * 0.5 : Math.max(w * 0.25, Math.min(w * 0.75, x))) -
    n.x * z;
  y0 =
    Math.max(24, Math.min(h * 0.5, h - n.h * z - 33, y)) - (n.y - n.h / 2) * z;
  transform();
}
function passAt(id) {
  const next = architecture.calls[id],
    n = callNodes.get(id);
  if (!n) return;
  const old = anchor,
    trail = selected ? path(selected) : [];
  const related = old && trail.find((x) => x.call === old.id);
  if (related && old !== next) openGroups.delete(related.id);
  anchor = next;
  passNode = n;
  let target = n;
  if (related) {
    for (const v of trail.slice(trail.indexOf(related) + 1)) {
      const child = target.children.find(
        (r) =>
          r.name === v.name &&
          r.kind === v.kind &&
          moduleOf(r) === moduleOf(v) &&
          r.ordinal === v.ordinal,
      );
      if (!child) break;
      target = child;
    }
  }
  reveal(target, target === n || openGroups.has(selected?.id));
}
function tensorLine(k, dir) {
  const index = first(k),
    others = edge
      ? [edge.b]
      : dir
        ? uniq(
            U.get(k)
              .filter((i) => i > selected.end)
              .map((i) => ownerAt[i]),
          )
        : [ownerAt[index]];
  return (
    '<div class="tensorline"><button data-key="' +
    k +
    '" class="' +
    (tkey === k ? "marked" : "") +
    '"><span>' +
    esc(cut(nameKey(k), 27)) +
    "</span><code>" +
    esc(shape(k)) +
    "</code></button>" +
    (tkey === k
      ? others
          .map(
            (id) =>
              '<button class="neighbor" data-select="' +
              id +
              '">' +
              (dir ? "→ " : "← ") +
              esc(label(nodes.get(id))) +
              "</button>",
          )
          .join("")
      : "") +
    "</div>"
  );
}
function inspectBundle(r) {
  const list = r.edges.map((l) => {
    const endpoints =
      story.text(nodes.get(l.a)) + " → " + story.text(nodes.get(l.b));
    const keys = l.keys
      .map(
        (k) =>
          "<code>" + esc(nameKey(k) + " · " + shape(k) + "  #" + k) + "</code>",
      )
      .join("");
    return (
      '<button class="wide branchLink" data-edge="' +
      l.id +
      '"><b>' +
      esc(endpoints) +
      "</b>" +
      keys +
      "</button>"
    );
  });
  $("inspect").innerHTML =
    '<section><span class="tag">' +
    (locale.en() ? "Shared segment" : "汇总连线") +
    "</span><h2>" +
    esc(r.text) +
    "</h2><p>" +
    (locale.en()
      ? "Select a branch to inspect its tensors."
      : "选择一条支路，查看它传递的张量。") +
    "</p>" +
    list.join("") +
    "</section>";
  $("inspect").parentNode.scrollTop = 0;
}
function inspect() {
  tensorDiff.render();
  debugPanel.render();
  explorer.update();
  evidencePanel.update();
  if (coverage.inspectStatic()) return;
  if (bundleId) return inspectBundle(links.get(bundleId).section);
  const n = selected,
    m = staticModule || moduleOf(n);
  if (n === root && !staticModule) return inspectOverview();
  const info = $("inspect"),
    t = T.get(tkey);
  let s =
    '<section><div class="nodeheader"><span class="tag">' +
    esc(staticModule ? "注册模块" : edge ? "张量连线" : kinds[n.kind]) +
    '</span><span class="flex"></span><span class="note">' +
    (!staticModule ? "#" + n.start + (n.len > 1 ? " – " + n.end : "") : "") +
    "</span></div>";
  if (staticModule) {
    info.innerHTML =
      s +
      "<h2>" +
      esc(m.type) +
      '</h2><div class="note">' +
      esc(m.path) +
      (D.hf
        ? "</div><p>此路径是目录容器。选择子模块查看推断的计算过程。</p>"
        : "</div><p>本次没有捕获独立调用。选择子模块查看它的计算。</p>") +
      architecture.details(m) +
      m.children
        .map(
          (c) =>
            '<button class="wide" data-mid="' +
            c.id +
            '">' +
            esc(c.name + " · " + c.type) +
            "</button>",
        )
        .join("") +
      "</section>";
    return;
  }
  s +=
    "<h2>" +
    esc(
      edge
        ? story.text(nodes.get(edge.a)) + " → " + story.text(nodes.get(edge.b))
        : story.text(n),
    ) +
    "</h2>";
  if (D.blocked && n.end === D.blocked.event)
    s +=
      '<div class="traceLimit">' +
      coverage.reason() +
      (D.blocked.error ? "<br><code>" + esc(D.blocked.error) + "</code>" : "") +
      "</div>";
  else if (coverage.empty(n) || (edge && coverage.emptyLink(edge)))
    s += '<div class="traceLimit">' + esc(coverage.emptyLabel()) + "</div>";
  else if (!D.hf?.inventory) s += story.inspector(n, edge);
  if (!D.hf && n.kind === "input") {
    const e = E[n.start],
      scalar = e.keys.some((k) =>
        U.get(k).some((j) =>
          E[j].keys.some((key) =>
            U.get(key).some((i) => E[i].op.includes("_local_scalar")),
          ),
        ),
      );
    if (
      e.controlRead ||
      scalar ||
      e.keys.every((k) => !U.get(k).length && !D.results?.includes(k))
    ) {
      const cause = e.controlRead
        ? "." + e.controlRead + "()"
        : scalar
          ? ".item()"
          : "";
      s +=
        '<div class="traceLimit">' +
        esc(cause) +
        " " +
        (locale.en()
          ? "No complete tensor path. Python control flow can affect downstream shapes."
          : "张量路径不完整。输入可能通过 Python 控制流影响后续形状。") +
        "</div>";
    }
  }
  if (D.hf && edge && D.hf.comparison) s += edgeComparison(edge);
  else if (D.hf && edge)
    s +=
      '<div class="traceLimit">' +
      (locale.en()
        ? "Inferred dependency. No forward execution."
        : "推断依赖，未经前向执行验证。") +
      "</div>";
  if (!edge) {
    s += '<div class="mpath">' + esc(m?.path || subtitle(n)) + "</div>";
    if (D.forward) s += forwardView.inspector(n);
    if (D.hf?.analysis?.entry) s += sourceInspection(n);
    if (D.hf && !D.hf.inventory && n.len === 1) s += hubEvidence(E[n.start]);
    else if (D.hf?.analysis?.entry && callOf(n)?.line) {
      const c = callOf(n);
      s += hubEvidence({ src: [c.file, c.line], guards: c.guards });
      if (c.definition)
        s += hubEvidence({
          src: c.definition,
          explain: locale.en() ? "Matched definition" : "匹配的函数定义",
        });
    }
    if (D.hf && callOf(n)?.algebra)
      s +=
        '<p class="note">以下为标准注意力的等价运算。实际内核可能融合步骤，未展开可选掩码及缓存。</p>';
    if (n.len === 1 && patterns.tags.has(n.start)) s += patternNote(n.start);
    if (m?.inferred)
      s +=
        '<p class="note">根据 ONNX 路径或拓扑推断。计数包含引用的初始化器。</p>';
    if (noteOf(n)?.text) s += "<p>" + esc(noteOf(n).text) + "</p>";
    if (n.children.length)
      s +=
        '<button class="wide dark" data-toggle="' +
        n.id +
        '">' +
        (openGroups.has(n.id) ? "−　收起这一层" : "＋　原位展开") +
        "</button>";
    const repeat =
      n.kind === "repeat"
        ? n
        : findStack(n) ||
          path(n)
            .reverse()
            .find((q) => q.kind === "repeat");
    if (repeat)
      s +=
        "<h4>" +
        esc(repeat.name) +
        '</h4><div class="steps">' +
        explorer
          .window(repeat, n)
          .map(([c, i]) =>
            !c
              ? "<span>…</span>"
              : '<button data-repeat="' +
                c.id +
                '" class="' +
                (n.start >= c.start && n.end <= c.end ? "current" : "") +
                '">' +
                (i + 1) +
                "</button>",
          )
          .join("") +
        "</div>";
    if (m && !runtime.live()) s += architecture.details(m);
    if (n.container)
      s +=
        '<button class="wide" data-toggle="' +
        n.container.id +
        '">收起 ' +
        esc(cut(label(n.container), 26)) +
        "</button>";
  }
  if (t && !D.hf?.structureOnly)
    s +=
      '<button class="wide traceButton ' +
      (traced?.k === tkey ? "dark" : "") +
      '" id="traceKey">' +
      (traced?.k === tkey ? "取消追踪" : D.hf ? "查看推断路径" : "追踪张量") +
      "　" +
      esc(cut(nameKey(tkey), 18)) +
      "</button>";
  s += "</section>";
  if (D.hf?.inventory) {
    info.innerHTML = s;
    info.parentNode.scrollTop = 0;
    return;
  }
  s += runtime.panel(n, edge);

  for (const [caption, ks, dir] of edge
    ? [["传递的张量", edge.keys, true]]
    : [
        [runtime.live() ? "上游" : "输入", n.ins, false],
        [
          n.last ? "末端张量" : runtime.live() ? "下游及模型输出" : "输出",
          n.outs,
          true,
        ],
      ]) {
    if (!ks.length) continue;
    const start = ks.slice(0, 3);
    if (ks.includes(tkey) && !start.includes(tkey)) start.push(tkey);
    const other = ks.filter((k) => !start.includes(k));
    s +=
      "<section><h3>" +
      caption +
      " · " +
      ks.length +
      "</h3>" +
      start.map((k) => tensorLine(k, dir)).join("") +
      (other.length
        ? "<details><summary>其余 " +
          other.length +
          " 份</summary>" +
          other.map((k) => tensorLine(k, dir)).join("") +
          "</details>"
        : "") +
      "</section>";
  }
  if (t) {
    const i = first(tkey),
      e = E[i],
      location = e.src.join(":");
    s +=
      "<section><h3>" +
      esc(nameKey(tkey)) +
      " · #" +
      tkey +
      "</h3>" +
      row(t.inferred ? "推断尺寸" : "尺寸", shape(tkey)) +
      row("类型", t.dtype + " · " + t.device);
    if (t.stat)
      s +=
        '<div class="stats">' +
        ["最小", "均值", "最大"]
          .map(
            (v, j) =>
              "<div><small>" +
              v +
              "</small>" +
              esc(fmt(t.stat[[0, 2, 1][j]])) +
              "</div>",
          )
          .join("") +
        "</div>" +
        (t.stat[3] ? row("非有限值", t.stat[3]) : "");
    s += D.hf
      ? edge || n.len !== 1
        ? hubEvidence(e)
        : ""
      : matrix(t) + row("产生于", e.op) + row("位置", location);
    if (!D.hf && D.lines?.[location])
      s += '<pre class="source">' + esc(D.lines[location]) + "</pre>";
    if (e.weights?.length)
      s +=
        "<details><summary>计算参数</summary>" +
        e.weights.map(([k, v]) => row(k, v.join("×"))).join("") +
        "</details>";
    if (n !== leaves[i])
      s +=
        '<button class="wide" data-producer="' +
        tkey +
        '">在图中定位产生它的运算</button>';
    s += "</section>";
  }
  if (m && !edge && runtime.live())
    s += "<section><h3>模块结构</h3>" + architecture.details(m) + "</section>";
  info.innerHTML = s;
  info.parentNode.scrollTop = 0;
  if ($("traceKey"))
    $("traceKey").onclick = () => {
      stop();
      if (traced?.k === tkey) traced = null;
      else traceKey(tkey);
      draw();
      inspect();
      if (innerWidth <= 760) document.body.classList.add("noRight");
    };
  if ($("spread"))
    $("spread").onclick = () => {
      const top = info.parentNode.scrollTop;
      spread = !spread;
      inspect();
      info.parentNode.scrollTop = top;
    };
}
function timeline() {
  showLocation();
  const i = visible.indexOf(selected);
  $("progress").textContent =
    i < 0 ? visible.length + " 步" : i + 1 + " / " + visible.length;
  $("timeline").innerHTML = visible
    .map(
      (n) =>
        '<button data-select="' +
        n.id +
        '" title="' +
        esc(story.text(n)) +
        '" class="' +
        (wave?.has(n.id) || n === selected ? "hit" : "") +
        '" style="--t:' +
        colors[n.kind] +
        '"></button>',
    )
    .join("");
  const crumbs = path(selected).slice(1);
  explorer.trail(crumbs);
  $("trail").hidden = !isDetailed();
  $("trail").scrollLeft = 1e5;
  coverage.stageBar();
  coverage.controls();
  $("event").textContent = !E.length
    ? "—"
    : coverage.highlighted
      ? locale.en()
        ? "No event"
        : "无执行事件"
      : "#" + selected.start + (selected.len > 1 ? "–" + selected.end : "");
  if (coverage.highlighted) coverage.trail();
}
function pause() {
  clearTimeout(timer);
  timer = null;
  $("play").innerHTML =
    icon("play", 14) +
    (D?.hf || D?.registrationOnly
      ? "静态推断"
      : wave
        ? beat === waves.length
          ? "重播"
          : "继续"
        : IR?.source === "onnx" && !runtime.live()
          ? locale.en()
            ? "Read graph"
            : "演示图结构"
          : "播放数据流");
}
function stop() {
  const active = !!wave;
  wave = null;
  canvas.endGroup();
  waves = [];
  beat = 0;
  pause();
  $("narration").hidden = true;
  if (active) {
    draw();
    timeline();
    if (!isDetailed() && !canvas.manual()) frame(null);
  }
}
function follow(n) {
  const [w, h] = dims();
  if (
    z < 0.52 ||
    n.x * z + x0 < 65 ||
    n.x * z + x0 > w - 65 ||
    n.y * z + y0 < 42 ||
    n.y * z + y0 > h - 65
  )
    center(n);
}
function step(d) {
  if (!IR.canStep) return;
  if (wave) {
    pause();
    tick(Math.max(0, Math.min(waves.length - 1, beat - 1 + d)), false);
    return;
  }
  if (selected === root && d > 0) {
    play(false);
    return;
  }
  const i = visible.indexOf(selected);
  const v =
    visible[
      i < 0 ? visible.findIndex((n) => n.start === selected.start) : i + d
    ];
  if (v) {
    select(v);
    follow(v);
  }
}
// Levels describe dependencies of visible tensor producers, not wall-clock time.
function tick(index, auto, choice = 0) {
  const level = waves[index];
  if (!level) return;
  beat = index + 1;
  wave = new Set(level.filter((n) => !coverage.empty(n)).map((n) => n.id));
  const lead = level[choice],
    panel = $("narration");
  panel.hidden = false;
  panel.innerHTML =
    '<div class="storyLine"><b>' +
    esc(story.evidence(lead)) +
    " · " +
    (level.length > 1 ? level.length + " 路同级" : "依赖讲解") +
    '</b><div class="branches">' +
    level
      .map(
        (n, i) =>
          '<button data-narrate="' +
          i +
          '" aria-pressed="' +
          (i === choice) +
          '" title="' +
          esc(story.original(n)) +
          '">' +
          esc(story.text(n)) +
          "</button>",
      )
      .join("") +
    '</div><button data-end title="结束讲解 (Esc)" aria-label="结束讲解">×</button></div><div class="caption">' +
    esc(
      coverage.empty(lead)
        ? coverage.emptyLabel()
        : D.blocked && lead.end === D.blocked.event
          ? locale.en()
            ? "Trace stops here. No further branch or model output was observed."
            : "追踪在这里停止，后续分支与模型输出尚未验证。"
          : story.explain(lead),
    ) +
    "</div>";
  const current = panel.querySelector('[aria-pressed="true"]');
  current.parentNode.scrollLeft = current.offsetLeft - 12;
  select(lead);
  if (!isDetailed() && beat === 1 && choice === 0 && !canvas.manual())
    frame(null);
  canvas.followGroup(level, lead, choice);
  $("progress").textContent = beat + " / " + waves.length + " 级";
  pause();
  if (auto && beat < waves.length) {
    $("play").innerHTML = icon("pause", 14) + "暂停";
    timer = setTimeout(
      () => tick(beat, true),
      Math.min(
        6000,
        2600 + panel.querySelector(".caption").textContent.length * 54,
      ),
    );
  }
}
$("narration").onclick = (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.hasAttribute("data-end")) stop();
  else tick(beat - 1, false, +b.dataset.narrate);
};
function play(auto = true) {
  if (!IR.canStep) return;
  if (timer) return pause();
  if (wave) return tick(beat % waves.length, true);
  const chosen = selected;
  const local = frameById.has(chosen.id);
  const rank = new Map();
  for (const n of visible) {
    const inside = n.start >= chosen.start && n.end <= chosen.end;
    if (coverage.empty(n)) continue;
    const prev = n.in
      .filter((l) => !coverage.emptyLink(l))
      .map((l) => rank.get(l.a))
      .filter((i) => i != null);
    if (!inside && (!prev.length || local)) continue;
    const r = prev.length ? 1 + Math.max(...prev) : 0;
    rank.set(n.id, r);
    (waves[r] ??= []).push(n);
  }
  tick(0, auto === true);
}
function showPanel() {
  if (innerWidth <= 760) {
    document.body.classList.add("noLeft");
    document.body.classList.remove("noRight");
  }
}
document.addEventListener("click", (e) => {
  if (coverage.click(e)) return;
  const el = e.target.closest(
    "[data-node],[data-toggle],[data-select],[data-reveal],[data-repeat],[data-mid],[data-edge],[data-bundle],[data-foldm],[data-producer],[data-key]",
  );
  if (!el || (moved && $("graph").contains(el))) return;
  stop();
  const a = el.dataset;
  if (a.toggle != null) {
    toggleNode(allNodes[+a.toggle]);
    if (innerWidth <= 760) document.body.classList.add("noRight");
    return;
  }
  if (a.foldm != null) {
    architecture.toggle(+a.foldm);
    return;
  }
  if (a.key) {
    tkey = a.key;
    traceKey(tkey);
    draw();
    const top = $("inspect").parentNode.scrollTop;
    inspect();
    $("inspect").parentNode.scrollTop = top;
    return;
  }
  if (a.node != null) {
    const n = allNodes[+a.node];
    if (last === n && performance.now() - when < 340) {
      last = null;
      toggleNode(n);
    } else {
      last = n;
      when = performance.now();
      select(n);
      showPanel();
    }
  } else if (a.bundle) {
    const r = links.get(a.bundle).section;
    select(r.from, null, null, false, a.bundle);
    showPanel();
  } else if (a.edge) {
    const l = links.get(a.edge);

    select(nodes.get(l.a), l.keys[0], l);
    showPanel();
  } else if (a.select != null) select(nodes.get(+a.select), null, null, true);
  else if (a.producer) {
    const n = leaves[first(a.producer)];
    reveal(n);
    select(n, a.producer);
  } else if (a.repeat != null) {
    const n = allNodes[+a.repeat];
    reveal(n, true);
    if (innerWidth <= 760) document.body.classList.add("noRight");
  } else if (a.reveal != null) {
    const n = allNodes[+a.reveal];
    if (nodes.has(n.id)) {
      select(n);
      frame(n, true);
    } else reveal(n);
  } else if (a.mid != null) {
    const m = architecture.mods[+a.mid],
      c = architecture.instance(m, anchor),
      n =
        callNodes.get(c?.id) ||
        m.ranges?.find(
          (v) => anchor && v.start >= anchor.start && v.end <= anchor.end,
        ) ||
        m.ranges?.[0];
    if (coverage.jump(m)) return;
    if (n) {
      reveal(n, n.children.length > 1);
      architecture.focusTree(m);
      if ($("search").value) architecture.tree();
    } else {
      coverage.clear();
      staticModule = m;
      architecture.focusTree(m);
      inspect();
      showPanel();
    }
  }
  if (innerWidth < 1070) document.body.classList.add("noLeft");
});
for (const [id, glyph] of Object.entries({
  left: "leftPanel",
  right: "rightPanel",
  export: "export",
  import: "open",
  searchIcon: "search",
  prev: "prev",
  next: "next",
  plus: "plus",
  minus: "minus",
  axis: "axis",
  locate: "locate",
  full: "full",
  reset: "project",
}))
  $(id).innerHTML = icon(glyph) + $(id).innerHTML;
$("search").oninput = () => architecture.tree();
$("fold").onclick = () => architecture.collapse();
$("file").onchange = (e) => selectFile(+e.target.value);
$("pass").onchange = (e) =>
  e.target.value === "" ? home() : passAt(+e.target.value);
$("import").onclick = $("choose").onclick = () => $("upload").click();
$("annotate").onclick = () => {
  annotations = !annotations;
  $("annotate").setAttribute("aria-pressed", String(annotations));
  layout();
  draw();
  inspect();
  timeline();
  architecture.tree();
  if (selected === root) frame(null);
  else frame(selected, true);
};
$("upload").onchange = (e) => {
  read(e.target.files[0]);
  e.target.value = "";
};
document.ondragover = (e) => e.preventDefault();
document.ondrop = (e) => {
  e.preventDefault();
  if (!document.querySelector("dialog[open]")) read(e.dataTransfer.files[0]);
};
$("guide").onclick = () => $("manual").showModal();
$("close").onclick = () => $("manual").close();
canvas.init();
$("locate").onclick = () =>
  coverage.highlighted
    ? frame(coverage.highlighted, true)
    : selected === root
      ? frame(null)
      : frame(selected, true);
$("axis").onclick = () => {
  layoutDir = layoutDir === "TB" ? "LR" : "TB";
  layout();
  draw();
  frame(null);
};
$("home").onclick = () => {
  stop();
  if (!coverage.fit()) frame(null);
};
$("forward").onclick = () => reveal(passNode, true);
$("reset").onclick = home;
$("names").onclick = story.switchNames;
$("left").onclick = () => {
  document.body.classList.toggle("noLeft");
  if (innerWidth < 761) document.body.classList.add("noRight");
};
$("right").onclick = () => {
  document.body.classList.toggle("noRight");
  if (innerWidth < 761) document.body.classList.add("noLeft");
};
$("full").onclick = () => {
  const s = !document.body.classList.contains("noRight");
  for (const cls of ["noLeft", "noRight"])
    document.body.classList.toggle(cls, s);
};
$("export").onclick = () => {
  const svg = $("graph").cloneNode(true);
  svg.querySelector("#world").removeAttribute("transform");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("width", W);
  svg.setAttribute("height", H);
  canvas.exportStyle(svg);
  const a = document.createElement("a");
  a.download = "flow-" + D.name.replaceAll("/", "-") + ".svg";
  a.href = URL.createObjectURL(
    new Blob([new XMLSerializer().serializeToString(svg)], {
      type: "image/svg+xml",
    }),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
};
$("prev").onclick = () => {
  step(-1);
};
$("next").onclick = () => {
  step(1);
};
$("play").onclick = () => play();
let moved = false,
  last,
  when = 0;
$("mini").onclick = (e) => {
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(
    $("mini").getScreenCTM().inverse(),
  );
  center({ x: p.x, y: p.y, w: 0, h: 0 });
};
$("inspect").onpointerover = (e) => {
  if (e.target.dataset.sample)
    $("sample").textContent = e.target.dataset.sample;
};
document.onkeydown = (e) => {
  if (!D || !$("landing").hidden) return;
  if (
    document.querySelector("dialog[open]") ||
    ($("themes").showPopover && $("themes").matches(":popover-open")) ||
    (["INPUT", "SELECT"].includes(e.target.tagName) &&
      !(e.target === $("scale") && ["0", "1"].includes(e.key))) ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey
  )
    return;
  if (debugPanel.key(e)) return;
  if (canvas.key(e)) return;
  if (e.key === "/") {
    e.preventDefault();
    document.body.classList.remove("noLeft");
    $("search").focus();
  }
  if (e.key === "Escape" && wave) return stop();
  if (e.key === "Escape" && traced) {
    traced = null;
    draw();
    inspect();
    return;
  }
  if (e.key === "Escape") {
    const n = frameById.has(selected.id) ? selected : selected.container;
    if (n) toggleNode(n);
    else home();
  }
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    e.preventDefault();
    step(e.key === "ArrowRight" ? 1 : -1);
  }
  if (e.key === " ") {
    e.preventDefault();
    play();
  }
  if (e.key === "Enter" && e.target.tagName !== "BUTTON") toggleNode(selected);
};
if (innerWidth < 1070) document.body.classList.add("noLeft");
if (innerWidth < 761) document.body.classList.add("noRight");
$("pin").onclick = () => {
  traced = null;
  draw();
  inspect();
};
$("startPage").onclick = () => {
  if (!D || !$("landing").hidden) return;
  stop();
  document.body.classList.add("emptyViewer");
  $("landing").hidden = false;
  $("resume").hidden = false;
  $("landing").scrollTop = 0;
};
$("resume").onclick = () => {
  $("landing").hidden = true;
  document.body.classList.remove("emptyViewer");
  transform();
};
locale.init();
options();
runtime.init();
hub.init();
if (records.length) selectFile(0);
else {
  document.body.classList.add("emptyViewer");
  $("landing").hidden = false;
}
let lastWidth = dims()[0];
new ResizeObserver(() => {
  if (!D || !$("landing").hidden) return;
  const width = dims()[0];
  x0 += (width - lastWidth) / 2;
  lastWidth = width;
  if (coverage.highlighted && !canvas.manual())
    frame(coverage.highlighted, true);
  else if (selected === root && !canvas.manual()) frame(null);
  else transform();
}).observe($("view"));
