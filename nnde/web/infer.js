// Structural inference only consumes recorded identities, paths and tensor
// edges. No UI annotations or knowledge of example networks is used here.
const inference = (() => {
  const op = (e) => e.op.split(".")[0].toLowerCase().replace(/^_|_$/g, "");
  const basic = (s) => s.replace(/[_:.-]?\d+$/, "").toLowerCase();
  const family = (s) => s.replace(/\d+/g, "#");
  const hidden = /^(constant|shape|size|constantofshape|numel|sym_size)$/;
  const isData = (e) => e.kind === "input" || !hidden.test(op(e));
  const product = /^(mm|bmm|matmul|einsum|gemm)$/;
  const attention = /attention|scaled_dot_product|flash_attn/;
  const priorities =
    /^(conv[123]?d?|convolution|gemm|linear|matmul|lstm|gru|softmax|attention|gather|concat|cat|add|mul|relu|sigmoid|layernormalization|batchnormalization|maxpool|averagepool|globalaveragepool|resize|flatten|embedding|transpose)$/;
  function dependencies(events) {
    const uses = new Map(),
      parents = events.map((e, i) => {
        if (!isData(e)) return [];
        const ids = new Set();
        for (const k of e.inputs) {
          const from = first(k);
          if (!isData(events[from])) continue;
          if (!uses.has(k)) uses.set(k, []);
          const list = uses.get(k);
          if (list.at(-1) !== i) list.push(i);
          ids.add(from);
        }
        return [...ids];
      });
    return { parents, uses };
  }
  function detect(events) {
    const { uses, parents } = dependencies(events);
    const hits = {
      residual: [],
      attention: [],
      repeat: [],
      split: [],
      merge: [],
    };
    const tags = new Map(),
      soft = new Map();
    function hit(type, i, why, start = i, projected = false) {
      hits[type].push({ i, start, why, projected });
      if (!tags.has(i)) tags.set(i, []);
      tags.get(i).push(type);
    }
    function trace(from, predicate, limit, allowed) {
      const queue = [from],
        seen = new Set(queue);
      for (let j = 0; j < Math.min(queue.length, limit); j++) {
        const v = queue[j];
        if (predicate(v)) return v;
        if (allowed && !allowed(v)) continue;
        for (const u of parents[v])
          if (!seen.has(u)) {
            seen.add(u);
            queue.push(u);
          }
      }
      return -1;
    }
    for (const [key, consumers] of uses)
      if (consumers.length > 1)
        hit(
          "split",
          first(key),
          key + " 分发给 " + consumers.length + " 个算子",
        );
    for (const [i, e] of events.entries()) {
      if (e.kind === "input") continue;
      const t = op(e),
        p = parents[i];
      if (p.length > 1) hit("merge", i, p.length + " 路数据进入 " + e.op);
      if ((t === "add" || t === "sum") && p.length === 2) {
        const [a, b] = p.slice().sort((x, y) => x - y);
        const key = e.inputs.find((k) => first(k) === a),
          next = e.inputs.find((k) => first(k) === b);
        const dims = (k) => events[first(k)].outputs[+k.split(":")[1]]?.shape;
        const x = dims(key),
          y = dims(next);
        const compatible =
          x &&
          y &&
          (x.includes("?") ||
            y.includes("?") ||
            (x.length === y.length &&
              x.every(
                (v, j) =>
                  typeof v !== "number" ||
                  typeof y[j] !== "number" ||
                  v === y[j],
              )));
        if (
          compatible &&
          uses.get(key)?.some((j) => j < i) &&
          trace(
            b,
            (j) => events[j].inputs.includes(key),
            192,
            (j) => j > a,
          ) >= 0
        )
          hit(
            "residual",
            i,
            "同一张量 " + key + " 经直连和变换两条路径进入 " + e.op,
            a,
          );
      }
      // A projected skip can change channel count. Require a fan-out,
      // a short projection and a strictly longer learned transform.
      if (t === "add" && p.length === 2 && !tags.get(i)?.includes("residual")) {
        const route = (from) => {
          const r = new Map();
          let u = from,
            depth = 0,
            learned = 0;
          while (depth < 16 && parents[u].length === 1) {
            if (
              /^(convolution|conv|conv[123]d|linear|mm|addmm|gemm|matmul)$/.test(
                op(events[u]),
              )
            )
              learned++;
            u = parents[u][0];
            depth++;
            r.set(u, { depth, learned });
          }
          return r;
        };
        const left = route(p[0]),
          right = route(p[1]);
        for (const [u, a] of left) {
          const b = right.get(u);
          if (!b) continue;
          if (
            Math.min(a.learned, b.learned) === 1 &&
            Math.max(a.learned, b.learned) > 1 &&
            Math.min(a.depth, b.depth) <= 4
          )
            hit(
              "residual",
              i,
              "两路从 #" + u + " 分出，短路含一次投影，在加法处汇合",
              u,
              true,
            );
          break;
        }
      }
      if (attention.test(t)) hit("attention", i, "融合算子 " + e.op);
      if (t === "softmax" || t === "safesoftmax" || t === "_safe_softmax") {
        const m = trace(
          i,
          (j) => product.test(op(events[j])),
          32,
          (j) =>
            /softmax|add|cast|mul|div|mask|where|view|reshape|transpose|scale|^to$|^to_copy$/.test(
              op(events[j]),
            ),
        );
        if (m >= 0) soft.set(i, m);
      }
      if (product.test(t)) {
        const s = trace(
          i,
          (j) => soft.has(j),
          24,
          (j) =>
            j === i ||
            /dropout|reshape|view|cast|transpose|expand|clone|^to$|^to_copy$/.test(
              op(events[j]),
            ),
        );
        if (s >= 0)
          hit("attention", i, "矩阵乘法 → Softmax → 矩阵乘法", soft.get(s));
      }
    }
    return { hits, tags };
  }
  function pathFor(e) {
    if (e.kind === "input") return [];
    let raw = e.scope || String(e.src[0] || "");
    // Recent exporters may include a namespace of the form Class/path: module.
    if (e.scope) raw = raw.split(": ")[0];
    let parts = raw.split("/").filter(Boolean);
    if (!e.scope && parts.length === 1)
      parts = parts[0].split(/[.::]+/).filter(Boolean);
    if (
      !e.scope &&
      parts.length &&
      (parts.length > 1 || basic(parts[0]) === op(e))
    )
      parts.pop();
    if (!e.scope && !/[/.]/.test(raw)) parts = [];
    if (
      !e.scope &&
      parts.length === 0 &&
      /^[a-z][\w-]*_\d+_[A-Za-z]/i.test(raw)
    ) {
      const chunks = raw.split("_");
      parts = [chunks[0], chunks[1]];
    }
    if (!parts.length) {
      const weight = e.weights?.find(([name]) =>
        /\.(weight|bias|running_mean|running_var)$/.test(name),
      );
      if (weight) parts = weight[0].split(".").slice(0, -1);
      if (parts.length > 1 && /^(model|module|net)$/.test(parts[0]))
        parts.shift();
    }
    if (!parts.length) {
      const alias = e.outputs[0]?.name || "";
      if (alias.includes("/"))
        parts = alias.split("/").filter(Boolean).slice(0, -1);
    }
    const out = [];
    for (let s of parts) {
      if (!s || s === "." || /^onnx::|^node_/.test(s)) continue;
      const tail = out.at(-1);
      if (tail && s.startsWith(tail + ".")) s = s.slice(tail.length + 1);
      if (s !== tail) out.push(s);
    }
    return out.slice(0, 36);
  }
  // Detect a run of repeated subgraphs in a nameless export. Require the
  // same operators and local input offsets in every copy, not just shapes.
  function flatRepeats(events, paths) {
    const tokens = events.map(
      (e, i) =>
        e.op + ":" + e.inputs.map((k) => Math.min(32, i - first(k))).join(","),
    );
    let group = 0;
    for (let i = 0; i < events.length; i++) {
      if (paths[i].length || events[i].kind === "input") continue;
      for (
        let stride = 2;
        stride <= Math.min(48, (events.length - i) / 3);
        stride++
      ) {
        if (tokens[i] !== tokens[i + stride]) continue;
        let end = i;
        while (
          end < events.length &&
          !paths[end].length &&
          tokens[end] === tokens[i + ((end - i) % stride)]
        )
          end++;
        const count = Math.floor((end - i) / stride);
        if (count < 3 || new Set(tokens.slice(i, i + stride)).size < 2)
          continue;
        group++;
        for (let k = 0; k < count * stride; k++)
          paths[i + k] = [
            "Sequence " + group,
            "Block" + (1 + Math.floor(k / stride)),
          ];
        i += count * stride - 1;
        break;
      }
    }
  }
  // When exporters strip names, a direct skip or short projection can
  // delimit a block. Only join adjacent closed intervals; don't absorb
  // unrelated nodes that happen to be between two endpoints.
  function residualStages(events, paths, hits) {
    let stage = 0,
      block = 0,
      end = -1,
      channels = null;
    for (const h of hits) {
      const a = h.start + 1,
        b = h.i;
      if (
        b - a < 1 ||
        b - a > 192 ||
        events.slice(a, b + 1).some((e, j) => paths[a + j].length)
      )
        continue;
      const component = new Set([b]);
      for (let j = b; j >= a; j--)
        if (component.has(j))
          for (const k of events[j].inputs) {
            const v = first(k);
            if (v >= a) component.add(v);
          }
      if (component.size !== b - a + 1) continue;
      const channelsOut = events
        .slice(a, b)
        .filter((e) => op(e) === "conv")
        .at(-1)?.weights?.[0]?.[1]?.[0];
      if (
        end !== a - 1 ||
        (channelsOut && channels && channelsOut !== channels) ||
        h.projected
      ) {
        stage++;
        block = 0;
      }
      channels = channelsOut;
      end = b;
      const plus = events[b + 1];
      if (
        plus &&
        !paths[b + 1].length &&
        /^(relu|gelu|silu|leakyrelu|clip)$/.test(op(plus)) &&
        first(plus.inputs[0] || "-1") === b
      )
        end++;
      const path = ["Stage " + stage, "Residual" + ++block];
      for (let k = a; k <= end; k++) paths[k] = path;
    }
  }

  function restore(d, hits) {
    if (d.calls.length || !/^ONNX/i.test(d.engine)) return;
    const E = d.events,
      paths = E.map(pathFor);
    // Attach anonymous helper constants to their consumers only when doing
    // so preserves contiguous invocation spans.
    for (let i = paths.length - 2; i >= 0; i--)
      if (!paths[i].length && op(E[i]) === "constant") paths[i] = paths[i + 1];
    residualStages(E, paths, hits.residual);
    flatRepeats(E, paths);
    const modules = (d.modules = []),
      calls = d.calls,
      seen = new Map(),
      stack = [],
      params = new Map(),
      assigned = new Set();
    const scoped = paths.some((p) => p.length);
    const rootName = d.name.replace(/\.onnx$/i, "") || "Model";
    const mod = (name, path, parent, type = name) => {
      const id = modules.length;
      modules.push({
        name,
        type,
        parent,
        path,
        tensors: [],
        config: {},
        inferred: true,
      });
      return id;
    };
    if (!scoped && E.length < 17) return;
    mod("", "", -1, rootName);
    const count = new Map();
    for (let i = 0; i < E.length; i++) {
      const e = E[i];
      if (e.kind === "input") continue;
      const parts = paths[i];
      let parent = 0,
        path = "";
      const mids = [0];
      for (const name of parts) {
        path = path ? path + "." + name : name;
        const key = parent + "|" + name;
        if (!seen.has(key)) seen.set(key, mod(name, path, parent));
        parent = seen.get(key);
        mids.push(parent);
      }
      let n = 0;
      while (
        n < stack.length &&
        n < mids.length &&
        calls[stack[n]].module === mids[n]
      )
        n++;
      stack.length = n;
      for (; n < mids.length; n++) {
        const id = mids[n],
          m = modules[id],
          parentId = stack.at(-1) ?? -1;
        count.set(id, (count.get(id) || 0) + 1);
        stack.push(calls.length);
        calls.push({
          name: m.type,
          kind: "module",
          method: "forward",
          module: id,
          attr: m.path,
          parent: parentId,
          file: "ONNX",
          line: 0,
          run: count.get(id),
          inferred: true,
        });
      }
      e.call = stack.at(-1);
      for (const [name, shape] of e.weights || []) {
        if (!params.has(name)) params.set(name, params.size);
        const m = modules[parent],
          id = params.get(name);
        if (!assigned.has(parent + ":" + id)) {
          assigned.add(parent + ":" + id);
          m.tensors.push({
            name,
            shape,
            id,
            dtype: "ONNX",
            device: "initializer",
            buffer: false,
          });
        }
      }
    }
  }
  function phrases(arr) {
    const ops = [];
    for (const v of arr) {
      if (v.call != null || v.kind === "repeat") ops.push(v.name);
      else
        for (let i = v.start; i <= v.end; i++)
          if (priorities.test(op(E[i]))) ops.push(E[i].op.split(".")[0]);
    }
    const unique = [...new Set(ops)];
    if (!unique.length) return spanName(arr);
    if (arr.length === 1) return arr[0].name;
    if (unique.length === 1)
      return unique[0] + (ops.length > 1 ? " × " + ops.length : " · 运算组");
    return [unique[0], unique.at(-1)].join(" → ");
  }
  return { detect, restore, phrases, family, op };
})();
