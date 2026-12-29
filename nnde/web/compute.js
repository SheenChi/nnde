// Runs in a disposable dedicated worker. No model code or remote URLs are loaded.
const decode = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const encode = (s) => new TextEncoder().encode(s);
function varint(n) {
  const a = [];
  while (n >= 128) {
    a.push((n % 128) | 128);
    n = Math.floor(n / 128);
  }
  return new Uint8Array([...a, n]);
}
// Append ValueInfoProto names to GraphProto.output (field 12). ORT resolves
// types from the graph. Only the length prefix changes outside GraphProto.
async function instrument({ file, graph, names, outputs }) {
  const original = new Set(outputs),
    extra = [];
  for (const name of names) {
    if (!name || original.has(name)) continue;
    const bytes = encode(name),
      len = varint(bytes.length);
    extra.push(
      new Uint8Array([98]),
      varint(1 + len.length + bytes.length),
      new Uint8Array([10]),
      len,
      bytes,
    );
  }
  const { offset, start, end } = graph;
  const body = new Blob([file.slice(start, end), ...extra]);
  return new Uint8Array(
    await new Blob([
      file.slice(0, offset),
      varint(body.size),
      body,
      file.slice(end),
    ]).arrayBuffer(),
  );
}
const types = {
  FLOAT: ["float32", Float32Array, "f4"],
  DOUBLE: ["float64", Float64Array, "f8"],
  FLOAT16: ["float16", Uint16Array, "f2"],
  BOOL: ["bool", Uint8Array, "b1"],
  INT8: ["int8", Int8Array, "i1"],
  UINT8: ["uint8", Uint8Array, "u1"],
  INT16: ["int16", Int16Array, "i2"],
  UINT16: ["uint16", Uint16Array, "u2"],
  INT32: ["int32", Int32Array, "i4"],
  UINT32: ["uint32", Uint32Array, "u4"],
  INT64: ["int64", BigInt64Array, "i8"],
  UINT64: ["uint64", BigUint64Array, "u8"],
  STRING: ["string", Array, null],
};
const count = (d) => d.reduce((a, b) => a * b, 1);
const maxBytes = 256 * 1024 ** 2;
function npy(bytes, format, ArrayType) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  if (
    bytes[0] !== 147 ||
    String.fromCharCode(...bytes.slice(1, 6)) !== "NUMPY" ||
    ![1, 2, 3].includes(bytes[6])
  )
    throw Error("无效的 NPY 文件");
  const from = bytes[6] === 1 ? 10 : 12,
    end =
      from + (from === 10 ? view.getUint16(8, true) : view.getUint32(8, true));
  if (end > bytes.length || end > 65536) throw Error("NPY 头部无效");
  const h = new TextDecoder().decode(bytes.subarray(from, end));
  const dtype = h.match(/['"]descr['"]\s*:\s*['"]([^'"]+)['"]/)?.[1];
  const shape = h.match(/['"]shape['"]\s*:\s*\(([\d,\s]*)\)/)?.[1];
  if (shape === undefined || !/['"]fortran_order['"]\s*:\s*False/.test(h))
    throw Error("需要 C 顺序的 NPY");
  if (
    !format ||
    ![format, "<" + format, "|" + format, "=" + format].includes(dtype)
  )
    throw Error(
      "NPY 类型 " +
        dtype +
        " 与所需类型 " +
        (format || "STRING") +
        " 不一致，请使用小端数组",
    );
  const dims = shape
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map(Number);
  if (count(dims) * ArrayType.BYTES_PER_ELEMENT !== bytes.length - end)
    throw Error("NPY 数据长度与形状不符");
  return { dims, data: new ArrayType(bytes.slice(end).buffer) };
}
function flatten(x, flat, depth = 0) {
  if (depth > 32) throw Error("数组维度过多");
  if (!Array.isArray(x)) {
    flat.push(x);
    return [];
  }
  let shape;
  for (const child of x) {
    const current = flatten(child, flat, depth + 1);
    if (shape && String(shape) !== String(current))
      throw Error("嵌套数组各行长度必须一致");
    shape = current;
  }
  return [x.length, ...(shape || [])];
}
// Reuse one two-byte view for manual and generated half-precision inputs.
const halfBits = new Uint16Array(1);
const half = self.Float16Array && new Float16Array(halfBits.buffer);
function value(v, type, ArrayType) {
  if (type === "string" && typeof v === "string") return v;
  if (type === "bool" && [true, false, 1, 0].includes(v)) return +v;
  if (
    type.endsWith("int64") &&
    (Number.isSafeInteger(v) || (typeof v === "string" && /^-?\d+$/.test(v)))
  ) {
    const n = BigInt(v);
    if (new ArrayType([n])[0] === n) return n;
  }
  if (Number.isFinite(v)) {
    if (type === "float16") {
      if (!half) throw Error("此浏览器不支持 float16，请使用新版 Chrome");
      half[0] = v;
      return halfBits[0];
    }
    if (
      type === "float32" ||
      type === "float64" ||
      (type.includes("int") &&
        !type.endsWith("64") &&
        new ArrayType([v])[0] === v)
    )
      return v;
  }
  throw Error("数值不符合 " + type + "，大整数请用引号包裹");
}
async function input(spec, archive, symbols) {
  const { name, dtype, shape, mode, file, text } = spec;
  if (!types[dtype]) throw Error("暂不支持此输入类型 " + dtype);
  const [type, ArrayType, format] = types[dtype];
  let dims = spec.dims,
    data;
  if (file?.size > maxBytes) throw Error("输入文件超过 256 MiB");
  if (mode === "npz" || (mode === "file" && /\.npy$/i.test(file.name))) {
    const bytes =
      mode === "npz"
        ? archive[name + ".npy"]
        : new Uint8Array(await file.arrayBuffer());
    if (!bytes) throw Error("NPZ 缺少 " + name + ".npy");
    ({ dims, data } = npy(bytes, format, ArrayType));
  } else if (mode === "manual" || mode === "file") {
    const flat = [],
      raw = mode === "file" ? await file.text() : text;
    if (!raw.trim()) throw Error("请填入数组、导入文件或选择示例值");
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw Error("请使用有效的 JSON 数组或标量");
    }
    const inferred = flatten(parsed, flat);
    if (inferred.length !== 1 || shape.length === 1) dims = inferred;
    if (!shape.length && flat.length === 1) dims = [];
    data = ArrayType.from(flat, (v) => value(v, type, ArrayType));
  }
  if (
    shape.length !== dims.length ||
    dims.some(
      (d, i) =>
        !Number.isSafeInteger(d) ||
        d < 0 ||
        (typeof shape[i] === "number" && shape[i] !== d),
    )
  )
    throw Error("需要形状 [" + shape + "]，收到 [" + dims + "]");
  dims.forEach((d, i) => {
    const key = shape[i];
    if (typeof key !== "string" || key === "?") return;
    if (symbols.has(key) && symbols.get(key) !== d)
      throw Error("动态维 " + key + " 与其他输入不一致");
    symbols.set(key, d);
  });
  const size = count(dims);
  if (
    !Number.isSafeInteger(size) ||
    size * (ArrayType.BYTES_PER_ELEMENT || 8) > maxBytes
  )
    throw Error("单个输入最大 256 MiB");
  if (!data) {
    data = new ArrayType(size);
    if (type === "string") data.fill("");
    if (mode === "random" && type.startsWith("float")) {
      let seed = 42;
      for (let i = 0; i < size; i++) {
        seed = (1664525 * seed + 1013904223) >>> 0;
        data[i] = value(seed / 2147483648 - 1, type, ArrayType);
      }
    }
  }
  if (size !== data.length)
    throw Error(
      "形状 [" + dims + "] 需要 " + size + " 个值，收到 " + data.length + " 个",
    );
  return { type, dims, data };
}
function describe(name, { type, dims, data }) {
  if (type === "float16") {
    if (!self.Float16Array)
      throw Error("此浏览器不支持查看 float16，请使用新版 Chrome");
    data = new Float16Array(data.buffer, data.byteOffset, data.length);
  }
  const format = Object.values(types).find((x) => x[0] === type)?.[2];
  if (!format && type !== "string")
    throw Error("暂不支持读取 " + type + " 张量 " + name);
  const item = { name, type, dims, data, format };
  if (type === "string" || !data.length) return item;
  let min = Infinity,
    max = -Infinity,
    sum = 0,
    bad = 0,
    zeros = 0,
    nan = 0;
  for (let i = 0; i < data.length; i++) {
    const v = Number(data[i]);
    if (!Number.isFinite(v)) {
      bad++;
      if (Number.isNaN(v)) nan++;
      continue;
    }
    if (v === 0) zeros++;
    min = Math.min(min, v);
    max = Math.max(max, v);
    sum += v;
  }
  item.zeros = zeros;
  if (!Number.isFinite(sum) && bad < data.length) {
    let mean = 0;
    for (const x of data)
      if (Number.isFinite(Number(x))) mean += Number(x) / (data.length - bad);
    item.stat = [min, max, mean, bad, nan];
  } else
    item.stat =
      bad === data.length
        ? [null, null, null, bad, nan]
        : [min, max, sum / (data.length - bad), bad, nan];
  const cols = dims.at(-1) || 1,
    rows = data.length / cols;
  const pick = (n, wide) =>
    Array.from({ length: Math.min(n, 8) }, (_, i) =>
      wide && n > 8 ? Math.floor((i * (n - 1)) / 7) : i,
    );
  const matrix = (wide) =>
    pick(rows, wide).map((i) =>
      pick(cols, wide).map((j) => Number(data[i * cols + j])),
    );
  item.values = matrix(false);
  if (rows > 8 || cols > 8) item.sample = matrix(true);
  return item;
}
self.onmessage = async ({ data: job }) => {
  try {
    const feeds = Object.create(null),
      symbols = new Map();
    let total = 0;
    if (job.npz?.size > maxBytes) throw Error("NPZ 超过 256 MiB");
    const archive = job.npz
      ? fflate.unzipSync(new Uint8Array(await job.npz.arrayBuffer()), {
          filter: (f) => {
            if (
              !job.inputs.some(
                (i) => i.mode === "npz" && i.name + ".npy" === f.name,
              )
            )
              return false;
            total += f.originalSize;
            if (total > maxBytes) throw Error("NPZ 解压后超过 256 MiB");
            return true;
          },
        })
      : null;
    for (const spec of job.inputs) {
      try {
        feeds[spec.name] = await input(spec, archive, symbols);
      } catch (e) {
        throw Error(spec.name + " · " + e.message);
      }
    }
    postMessage({ status: "正在准备模型与离线推理引擎…" });
    const url = (bytes, type) =>
      URL.createObjectURL(new Blob([bytes], { type }));
    const moduleURL = url(decode(job.code), "text/javascript");
    const ort = await import(moduleURL);
    URL.revokeObjectURL(moduleURL);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = {
      wasm: url(fflate.gunzipSync(decode(job.binary)), "application/wasm"),
    };
    const model = await instrument(job);
    const session = await ort.InferenceSession.create(model, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "disabled",
      enableMemPattern: false,
    });
    URL.revokeObjectURL(ort.env.wasm.wasmPaths.wasm);
    for (const [name, { type, data, dims }] of Object.entries(feeds))
      feeds[name] = new ort.Tensor(type, data, dims);
    postMessage({
      status: "正在执行主图 · " + job.names.length + " 份计算结果与参数…",
    });
    const result = await session.run(feeds);
    postMessage({ status: "正在计算统计量并关联算子端口…" });
    const items = Object.entries(feeds)
      .concat(Object.entries(result))
      .map(([key, t]) => describe(key, t));
    const seen = new Set(items.map((i) => i.name));
    for (const n of job.names) if (!seen.has(n)) throw Error("缺少结果 " + n);
    const buffers = new Set(
      items.map((i) => i.data.buffer).filter((b) => b instanceof ArrayBuffer),
    );
    postMessage({ items }, [...buffers]);
  } catch (e) {
    postMessage({ error: e.message || String(e) });
  }
};
