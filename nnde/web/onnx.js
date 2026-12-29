// Minimal read-only ONNX protobuf reader. The worker maps small windows of
// the file so even a large raw_data field is skipped without copying weights.
function decodeOnnx(file) {
  const decoder = new TextDecoder(),
    reader = new FileReaderSync();
  let start = 0,
    windowBytes = new Uint8Array(),
    pos = 0;
  const fail = () => {
    throw Error("文件损坏或不是受支持的 ONNX 模型");
  };
  function byte() {
    if (pos < start || pos >= start + windowBytes.length) {
      start = pos;
      windowBytes = new Uint8Array(
        reader.readAsArrayBuffer(file.slice(start, start + 1048576)),
      );
      if (!windowBytes.length) fail();
    }
    return windowBytes[pos++ - start];
  }
  function uint() {
    let n = 0,
      mul = 1;
    for (let i = 0; i < 10; i++) {
      const b = byte();
      n += (b & 127) * mul;
      if (b < 128) return n;
      mul *= 128;
    }
    fail();
  }
  function string(end) {
    if (end - pos > 1048576) fail();
    const data =
      pos >= start && end <= start + windowBytes.length
        ? windowBytes.subarray(pos - start, end - start)
        : new Uint8Array(reader.readAsArrayBuffer(file.slice(pos, end)));
    pos = end;
    return decoder.decode(data);
  }
  function fields(end, visit) {
    while (pos < end) {
      const tag = uint(),
        wire = tag & 7,
        k = tag >>> 3;
      if (!k) fail();
      if (wire === 0) visit(k, null, uint());
      else if (wire === 2) {
        const offset = pos,
          len = uint(),
          stop = pos + len;
        if (stop > end) fail();
        visit(k, stop, null, offset);
        pos = stop;
      } else if (wire === 1) pos += 8;
      else if (wire === 5) pos += 4;
      else fail();
    }
    if (pos !== end) fail();
  }
  const dtypes =
    "UNDEFINED FLOAT UINT8 INT8 UINT16 INT16 INT32 INT64 STRING BOOL FLOAT16 DOUBLE UINT32 UINT64 COMPLEX64 COMPLEX128 BFLOAT16 FLOAT8E4M3FN FLOAT8E4M3FNUZ FLOAT8E5M2 FLOAT8E5M2FNUZ UINT4 INT4 FLOAT4E2M1 FLOAT8E8M0 UINT2 INT2".split(
      " ",
    );
  const meta = () => ({ shape: ["?"], dtype: "?", device: "ONNX" });
  function value(end) {
    const t = meta();
    fields(end, (k, e) => {
      if (k === 1 && e != null) t.name = string(e);
      if (k === 2 && e != null)
        fields(e, (a, b) => {
          if (a === 1 && b != null)
            fields(b, (i, j, v) => {
              if (i === 1) t.dtype = dtypes[v] || "?";
              if (i === 2 && j != null) {
                t.shape = [];
                fields(j, (x, y) => {
                  if (x !== 1 || y == null) return;
                  let dim = "?";
                  fields(y, (r, s, num) => {
                    if (r === 1 && num != null) dim = num;
                    if (r === 2 && s != null) dim = string(s) || "?";
                  });
                  t.shape.push(dim);
                });
              }
            });
        });
    });
    return t;
  }
  const nodes = [],
    inputs = [],
    outputs = [],
    info = new Map(),
    weights = new Map(),
    warnings = new Set();
  let graph = false,
    externalWeights = false;
  function tensor(end) {
    const dims = [];
    let name = "";
    fields(end, (k, e, v) => {
      if (k === 1) {
        if (v != null) dims.push(v);
        else while (pos < e) dims.push(uint());
      }
      if (k === 8 && e != null) name = string(e);
      if (k === 14 && v === 1) {
        externalWeights = true;
        warnings.add("模型引用外部权重，浏览器推理需要内嵌权重");
      }
    });
    if (name) weights.set(name, dims);
  }
  // Read only small shape-related attributes. Never allocate tensors from
  // declared dimensions or execute operators from the imported model.
  const integer = (v) => (Number.isSafeInteger(v) ? v : null);
  function attribute(end, n) {
    let name = "",
      one = null,
      arr = [],
      axes = null,
      mode = "";
    fields(end, (k, e, v) => {
      if (k === 1 && e != null) name = string(e);
      else if (k === 3) one = integer(v);
      else if (k === 4 && e != null && e - pos < 32) mode = string(e);
      else if (k === 8 && arr.length <= 32) {
        if (v != null) arr.push(integer(v));
        else while (pos < e && arr.length <= 32) arr.push(integer(uint()));
      } else if (
        k === 5 &&
        e != null &&
        n.op === "Constant" &&
        e - pos <= 128
      ) {
        let type = 0,
          raw = null;
        fields(e, (tag, stop, num) => {
          if (tag === 2) type = num;
          if (tag === 9 && stop - pos === 8) {
            let a = [];
            while (pos < stop) a.push(byte());
            raw = new DataView(new Uint8Array(a).buffer).getBigInt64(0, true);
          }
        });
        if (type === 7 && raw != null && raw >= 0n && raw <= 32n)
          axes = [Number(raw)];
      }
    });
    if (axes) n.axes = axes;
    if (
      [
        "perm",
        "strides",
        "pads",
        "dilations",
        "axis",
        "axes",
        "transA",
        "transB",
        "kernel_shape",
        "auto_pad",
        "ceil_mode",
      ].includes(name)
    )
      n.attrs[name] = arr.length ? arr : (one ?? mode);
  }
  const axesTable = new Map();
  function propagate(n) {
    const x = info.get(n.inputs[0]),
      w = weights.get(n.inputs[1]),
      a = n.attrs;
    if (n.axes) axesTable.set(n.outputs[0], n.axes);
    if (!x || !x.shape.length || x.shape.join("") === "?") return;
    const s = x.shape;
    let shape = null;
    if (
      /^(Relu|Gelu|LeakyRelu|Clip|Softmax|Sigmoid|Tanh|BatchNormalization|LayerNormalization|Identity|Dropout|Sqrt|Abs|Log|Exp|Erf)$/.test(
        n.op,
      )
    )
      shape = s;
    if (n.op === "Transpose") {
      const perm = a.perm || s.map((_, i) => s.length - i - 1);
      if (
        perm.length === s.length &&
        perm.every((i) => Number.isInteger(i) && s[i] != null)
      )
        shape = perm.map((i) => s[i]);
    }
    if (n.op === "Unsqueeze") {
      const axes = a.axes || axesTable.get(n.inputs[1]);
      if (
        axes?.length === 1 &&
        Number.isInteger(axes[0]) &&
        axes[0] <= s.length &&
        s.length < 32
      ) {
        shape = s.slice();
        shape.splice(axes[0], 0, 1);
      }
    }
    if (n.op === "GlobalAveragePool" && s.length >= 3)
      shape = s.map((v, i) => (i > 1 ? 1 : v));
    if (n.op === "Gemm" && s.length === 2 && w?.length === 2 && !a.transA)
      shape = [s[0], w[a.transB ? 0 : 1]];
    if (n.op === "MatMul" && s.length >= 2 && w?.length === 2)
      shape = s.slice(0, -1).concat(w[1]);
    if (["Add", "Mul", "Div", "Sub"].includes(n.op)) {
      const y = info.get(n.inputs[1])?.shape || w;
      if (
        y &&
        (y.length === 0 ||
          (y.every((d) => d === 1) && y.length <= s.length) ||
          s.join(",") === y.join(","))
      )
        shape = s;
    }
    if (
      ["Conv", "AveragePool", "MaxPool"].includes(n.op) &&
      s.length >= 3 &&
      !a.ceil_mode
    ) {
      const conv = n.op === "Conv",
        kernel = conv ? w?.slice(2) : a.kernel_shape;
      if (
        kernel?.length === s.length - 2 &&
        (!a.auto_pad || a.auto_pad === "NOTSET")
      ) {
        const spatial = s.slice(2).map((d, i) => {
          if (typeof d !== "number") return "?";
          const pad = (a.pads?.[i] || 0) + (a.pads?.[i + kernel.length] || 0);
          const k = (kernel[i] - 1) * (a.dilations?.[i] || 1) + 1;
          const out = Math.floor((d + pad - k) / (a.strides?.[i] || 1)) + 1;
          return Number.isSafeInteger(out) && out > 0 ? out : "?";
        });
        shape = [s[0], conv ? w[0] : s[1], ...spatial];
      }
    }
    const name = n.outputs[0];
    if (shape && name && !info.has(name))
      info.set(name, {
        ...meta(),
        shape,
        dtype: x.dtype,
        name,
        inferred: true,
      });
  }

  function node(end) {
    const n = { inputs: [], outputs: [], op: "", name: "", attrs: {} };
    fields(end, (k, e) => {
      if (e == null) return;
      if (k === 1) n.inputs.push(string(e));
      if (k === 2) n.outputs.push(string(e));
      if (k === 3) n.name = string(e);
      if (k === 4) n.op = string(e);
      if (k === 5) attribute(e, n);
      if (k === 9) {
        let key = "",
          v = "";
        fields(e, (a, b) => {
          if (b == null) return;
          if (a === 1) key = string(b);
          if (a === 2 && b - pos <= 4096) v = string(b);
        });
        if (key === "namespace") n.scope = v;
      }
    });
    if (!n.op) fail();
    if (["If", "Loop", "Scan"].includes(n.op))
      warnings.add("控制流只显示主图，未展开内部子图");
    nodes.push(n);
  }
  fields(file.size, (k, e, _, offset) => {
    if (k !== 7 || e == null) return;
    if (graph) fail();
    graph = { offset, start: pos, end: e };
    fields(e, (a, b) => {
      if (b == null) return;
      if (a === 1) node(b);
      if (a === 5) tensor(b);
      if (a === 15) warnings.add("未展开稀疏初始化器");
      if ([11, 12, 13].includes(a)) {
        const t = value(b);
        info.set(t.name, t);
        if (a === 11) inputs.push(t.name);
        if (a === 12) outputs.push(t.name);
      }
    });
  });
  if (!graph || !outputs.length) fail();
  const events = [],
    refs = new Map();
  function emit(n, kind) {
    const i = events.length,
      params = [],
      args = [],
      outs = [];
    for (const s of n.inputs) {
      if (!s) continue;
      if (weights.has(s)) params.push([s, weights.get(s)]);
      else if (refs.has(s)) args.push(refs.get(s));
      else warnings.add("部分输入未解析，可能包含外部依赖或未排序节点");
    }
    for (const s of n.outputs) {
      if (!s) continue;
      if (refs.has(s)) fail();
      refs.set(s, i + ":" + outs.length);
      outs.push({ ...(info.get(s) || meta()), name: s });
    }
    const event = {
      op: n.op,
      call: -1,
      kind,
      src: [n.name || n.op, 0],
      inputs: args,
      outputs: outs,
    };
    if (kind === "op") {
      event.inputNames = n.inputs;
      event.outputNames = n.outputs;
    }
    if (n.scope) event.scope = n.scope;
    if (params.length) event.weights = params;
    events.push(event);
  }
  for (const s of inputs)
    if (!weights.has(s))
      emit({ op: s, name: s, inputs: [], outputs: [s] }, "input");
  for (const n of nodes) {
    propagate(n);
    emit(n, "op");
  }
  if (!events.length) fail();
  return {
    graph,
    externalWeights,
    outputNames: outputs,
    name: file.name,
    version: 2,
    sourceKind: "onnx",
    engine: "ONNX · Static",
    sample: 0,
    calls: [],
    events,
    results: outputs.map((s) => refs.get(s)).filter(Boolean),
    warnings: [...warnings],
  };
}

async function openOnnx(file) {
  const script =
    "onmessage=e=>{try{postMessage({data:(" +
    decodeOnnx.toString() +
    ")(e.data)})}catch(err){postMessage({error:String(err.message)})}}";
  const url = URL.createObjectURL(
    new Blob([script], { type: "text/javascript" }),
  );
  let worker;
  try {
    worker = new Worker(url);
    return await new Promise((resolve, reject) => {
      worker.onmessage = (e) =>
        e.data.error ? reject(Error(e.data.error)) : resolve(e.data.data);
      worker.onerror = () => reject(Error("浏览器无法启动离线 ONNX 解析器"));
      worker.postMessage(file);
    });
  } finally {
    worker?.terminate();
    URL.revokeObjectURL(url);
  }
}
