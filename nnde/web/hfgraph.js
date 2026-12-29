// Static model reconstruction. Weight paths define a tree, never an execution
// order. Local source evidence and recognizable motifs supply separate hints.
function hfGraph({
  id,
  revision,
  config,
  file,
  weights,
  src,
  audit,
  inventory = false,
  format,
}) {
  const modules = [],
    calls = [],
    events = [],
    lines = {},
    tree = [],
    configs = [],
    sections = [];
  const names = Object.keys(weights);
  if (!names.length || names.length > 60000)
    throw Error("权重目录为空或超过 60,000 个条目");
  const number = (s) => /^\d+$/.test(s);
  const children = (m) => [...m.kids.values()];
  const tok =
    /^(?:word_embeddings|embed_tokens|token_embedding|wte|tok_embeddings|token_embeddings)$/i;
  const out =
    /^(?:lm_head|output_projection|classifier|output_layer|prediction_head|score|head)$/i;
  const att = /^(?:self_attn|self_attention|attention|attn|self|cross_attn)$/i;
  const norm = /norm|^ln(?:_|$)|^ln\d/i;
  const audio = /audio|speech|acoustic/i,
    vision = /vision|visual|image/i;
  const dim = (c) => c.hidden_size || c.d_model || c.n_embd || c.dim || "?";
  const depth = (c) =>
    c.num_hidden_layers || c.encoder_layers || c.n_layer || c.num_layers;
  const modality = (m) =>
    m.role || (audio.test(m.path) ? "音频" : vision.test(m.path) ? "视觉" : "");
  function add(parent, name) {
    const m = {
      id: tree.length,
      name,
      path: parent ? [parent.path, name].filter(Boolean).join(".") : "",
      parent: parent?.id ?? -1,
      kids: new Map(),
      tensors: [],
      config: {},
      type: name,
    };
    tree.push(m);
    if (parent) parent.kids.set(name, m);
    return m;
  }
  const root = add(null, "");
  root.type = id.split("/").at(-1);
  for (const [i, key] of names.entries()) {
    const bits = key.split(".");
    if (bits.length > 60 || bits.some((s) => !s || s.length > 200))
      throw Error("权重目录层级或路径异常");
    const leaf = bits.pop();
    let m = root;
    for (const name of bits) m = m.kids.get(name) || add(m, name);
    if (tree.length > 40000)
      throw Error("模型目录超过 40,000 个模块，请缩小到单个子模型");
    const data = weights[key];
    m.tensors.push({
      name: leaf,
      id: i,
      shape: Array.isArray(data?.shape) ? data.shape : undefined,
      dtype: data?.dtype || "?",
      device: typeof data === "string" ? data : format || "Safetensors",
      key,
    });
  }
  function walkConfig(value, path, level = 0) {
    if (
      !value ||
      typeof value !== "object" ||
      level > 8 ||
      Array.isArray(value)
    )
      return;
    if (dim(value) !== "?" || depth(value) || value.model_type)
      configs.push({ value, path });
    for (const [k, v] of Object.entries(value))
      if (
        k.endsWith("_config") ||
        /^(encoder|decoder|text|vision|audio)$/.test(k)
      )
        walkConfig(v, path + "." + k, level + 1);
  }
  walkConfig(config, "config");
  function bestConfig(m, count) {
    const scored = configs.map(({ value: c, path }) => {
      let score =
        (count && depth(c) === count ? 12 : 0) + (dim(c) !== "?" ? 2 : 0);
      for (const role of [
        audio,
        vision,
        /text|language/i,
        /encoder/i,
        /decoder/i,
      ]) {
        if (role.test(path) && role.test(m.path)) score += 8;
      }
      if (!modality(m) && /text|language/.test(path)) score += 3;
      return { c, path, score };
    });
    return (
      scored.sort((a, b) => b.score - a.score)[0] || {
        c: config,
        path: "config",
      }
    );
  }
  // Bind a nested configuration once at a branch boundary. Names are
  // optional: a unique stack depth and an input frontend are also evidence.
  const isAdapter = (m) => /project|adapt[eo]r|connector/i.test(m.name);
  const imageModel =
    !!config.num_channels &&
    !!config.image_size &&
    !config.text_config &&
    !config.num_attention_heads &&
    tree.filter((m) => m.tensors.some((t) => t.shape?.length === 4)).length > 3;
  const waveform =
    Array.isArray(config.conv_stride) && Array.isArray(config.conv_kernel);
  const hasConv = (m) => children(m).some((k) => /^conv/i.test(k.name));
  const stackDepth = (m) =>
    children(m).find(
      (k) => k.kids.size > 1 && children(k).every((c) => number(c.name)),
    )?.kids.size;
  const unverified = new Set();
  const sourceLines = (src?.body || "").split(/\r?\n/);
  let cls, method;
  const classes = [];
  for (const [i, raw] of sourceLines.entries()) {
    const text = raw.split("#")[0].trim();
    if (!text) continue;
    const name = raw.match(/^class\s+(\w+)/)?.[1];
    if (name) {
      cls = { name, refs: new Map(), types: new Map(), ops: [] };
      classes.push(cls);
      method = null;
      continue;
    }
    if (!/^\s/.test(raw)) cls = null;
    if (!cls) continue;
    if (/^    def /.test(raw)) method = text.match(/^def\s+(\w+)/)?.[1];
    const decl = text.match(/^self\.(\w+)\s*(?::[^=]*)?=\s*([\w.]+)/);
    if (decl) cls.types.set(decl[1], decl[2].split(".").at(-1));
    if (method !== "forward") continue;
    cls.ops.push(i + 1);
    for (const hit of text.matchAll(/\bself\.(\w+)/g))
      if (!cls.refs.has(hit[1])) cls.refs.set(hit[1], i + 1);
  }
  function sourceClass(m) {
    const kids = children(m);
    if (kids.length < 2 || kids.length > 150 || m.stack) return;
    let best,
      top = 0;
    for (const c of classes) {
      const matched = kids.filter((k) => c.refs.has(k.name)).length;
      const score =
        (/^(encoder|decoder)$/i.test(m.name) &&
        c.name.toLowerCase().endsWith(m.name.toLowerCase())
          ? 0.5
          : 0) +
        matched * 3 +
        kids.filter((k) => c.types.has(k.name)).length;
      if (matched >= Math.min(2, kids.length) && score > top) {
        top = score;
        best = c;
      }
    }
    return best;
  }
  const cfgKeys = [
    "num_hidden_layers",
    "encoder_layers",
    "hidden_size",
    "d_model",
    "intermediate_size",
    "encoder_ffn_dim",
    "num_attention_heads",
    "encoder_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "num_mel_bins",
    "downsample_hidden_size",
    "output_dim",
    "hidden_act",
    "activation_function",
  ];
  for (const m of tree) {
    const kids = children(m);
    const parent = tree[m.parent];
    m.role = parent?.role;
    m.bound = parent?.bound;
    const depthHint = stackDepth(m);
    if (!m.bound && parent && !isAdapter(m)) {
      const candidates = configs.filter(
        (o) => o.value !== config && depthHint && depth(o.value) === depthHint,
      );
      const unique = candidates.length === 1 ? candidates[0] : null;
      if (
        (audio.test(m.name) || (hasConv(m) && unique?.value.num_mel_bins)) &&
        config.audio_config
      ) {
        m.role = "音频";
        m.bound = configs.find((o) => o.value === config.audio_config);
      } else if (vision.test(m.name) && config.vision_config) {
        m.role = "视觉";
        m.bound = configs.find((o) => o.value === config.vision_config);
      } else if (config.text_config && kids.some((k) => tok.test(k.name))) {
        m.bound = configs.find((o) => o.value === config.text_config);
      }
    }
    m.stack =
      kids.length > 1 &&
      kids.every((k) => number(k.name) && k.kids.size) &&
      kids
        .map((k) => +k.name)
        .sort((a, b) => a - b)
        .every((x, i, a) => x === a[0] + i) &&
      !/expert|branch|heads/i.test(m.name);
    m.cls = sourceClass(m);
    const count = m.stack
      ? kids.length
      : kids.find(
          (k) => k.kids.size && children(k).every((x) => number(x.name)),
        )?.kids.size;
    const sel = m.bound || bestConfig(m, count);
    m.cfg = sel.c || sel.value;
    if (m.stack || count || m === root) {
      m.config = Object.fromEntries(
        cfgKeys
          .filter((k) => ["number", "string"].includes(typeof m.cfg[k]))
          .map((k) => [k, m.cfg[k]]),
      );
      m.config["配置路径"] = sel.path;
    }
    m.line = parent?.cls?.refs.get(m.name);
    const typ = parent?.cls?.types.get(m.name);
    if (m !== root)
      m.type =
        m.cls?.name ||
        (/^[A-Z]/.test(typ || "") && typ) ||
        (m.stack
          ? "ModuleList"
          : tok.test(m.name) ||
              m.name === "shared" ||
              m.name === "embed_positions"
            ? "Embedding"
            : norm.test(m.name)
              ? "Norm"
              : /conv/i.test(m.name)
                ? "Conv"
                : att.test(m.name)
                  ? "Attention"
                  : m.kids.size
                    ? "Module"
                    : "Projection");
    modules.push({
      parent: m.parent,
      name: m.name,
      path: m.path,
      type: m.type,
      tensors: m.tensors,
      config: m.config,
      hf: true,
    });
  }
  const stackName = (m) =>
    modality(m)
      ? modality(m) + "编码层"
      : m.decoder ||
          /decoder/i.test(m.path) ||
          m.cfg.rope_theta ||
          m.cfg.is_decoder
        ? "解码层"
        : /encoder/i.test(m.path)
          ? "编码层"
          : "重复层";
  const ref = (line) => line && sourceLines[line - 1]?.trim();
  const findLine = (m, regex) => m.cls?.ops.find((i) => regex.test(ref(i)));
  let memory = null;
  const lengthOf = (m) =>
    modality(m) || waveform
      ? "T′"
      : memory && /decoder/i.test(m.path)
        ? "D"
        : "S";
  const shape = (m, width = dim(m.cfg)) => ["B", lengthOf(m), width];
  const weightShape = (m) => m.tensors.find((t) => t.name === "weight")?.shape;
  const channels = (m) => weightShape(m)?.[0];
  const lineFor = (re) =>
    sourceLines.findIndex((s) => !s.trim().startsWith("#") && re.test(s)) + 1;
  function conditionalSkip(m) {
    // Only close a conditional shortcut when both channel and stride
    // evidence are available. Never execute a source expression.
    const conv = [];
    const visit = (k) => {
      if (weightShape(k)?.length === 4) conv.push(weightShape(k));
      else ordered(k).forEach(visit);
    };
    visit(m);
    if (conv.length && conv[0][1] !== conv.at(-1)[0]) return false;
    const declaration = sourceLines.find((s) =>
      /^\s*strides\s*=\s*\[\s*[\d, ]+\]/.test(s),
    );
    const strides = declaration?.match(/\d+/g)?.map(Number);
    if (
      !conv.length ||
      !strides ||
      !number(m.name) ||
      strides.length !== tree[m.parent].kids.size ||
      !lineFor(/stride\s*==\s*1.*in_channels\s*==\s*out_channels/) ||
      !lineFor(/strides\[i\]/)
    ) {
      unverified.add("条件残差");
      return false;
    }
    if (strides[+m.name] !== 1) {
      unverified.add("条件残差");
      return false;
    }
    return true;
  }
  function emit(call, op, ins, dims, line = 0, kind = "op", explain = "") {
    if (events.length > 45000)
      throw Error("静态图过大，暂不支持超过 45,000 个图节点");
    const key = events.length + ":0";
    const location = line ? src.url.split("/").at(-1) : file;
    if (line) lines[location + ":" + line] = ref(line).slice(0, 280);
    events.push({
      op,
      kind,
      call,
      inputs: ins,
      evidence:
        kind === "input"
          ? "port"
          : /^(Expert Merge|Expert|TopK|Dispatch|Unresolved Routing)$/.test(op)
            ? "conditional"
            : line
              ? "source-hint"
              : "inferred",
      outputs: [
        {
          name: op,
          shape: dims,
          dtype: "符号维度",
          device: "静态分析",
          inferred: true,
        },
      ],
      src: [location, line],
      explain,
    });
    return key;
  }
  function group(m, parent, name, fn, extra = {}) {
    const index = calls.length;
    calls.push({
      parent,
      name,
      attr: m.path,
      module: m.id,
      kind: "module",
      file: src?.url.split("/").at(-1) || file,
      method: "forward",
      line: m.line || 0,
      run: 1,
      ...extra,
    });
    return fn(index);
  }
  const pick = (m, re) => children(m).find((x) => re.test(x.name));
  const numeric = (a, b) =>
    a.name.localeCompare(b.name, "en", { numeric: true });
  function rank(m) {
    if (bank(m)) return 5;
    if (/^layer_norm1$/.test(m.name)) return 1;
    if (/^layer_norm2$/.test(m.name)) return 4;
    if (/^expand/.test(m.name)) return -1;
    if (/^reduce/.test(m.name)) return 6;
    if (tok.test(m.name) || /embedding|^wpe$/.test(m.name)) return 0;
    if (/^(?:input|pre|self_attn_layer|ln_1)/.test(m.name)) return 1;
    if (/^conv/.test(m.name)) return /out/.test(m.name) ? 2.5 : 2;
    if (/^embed_positions$/.test(m.name)) return 2.8;
    if (att.test(m.name) || m.stack) return 3;
    if (/post_attention|ln_2|final_layer_norm/.test(m.name)) return 4;
    if (/mlp|ffn|fc\d/.test(m.name)) return 5;
    if (/^(ln_post|post_norm)$/.test(m.name)) return 5.5;
    if (norm.test(m.name)) return 7;
    if (out.test(m.name)) return 9;
    return 6;
  }
  function ordered(m) {
    const nodes = children(m);
    // Sort only if every sibling has a matching forward reference. Never
    // mix source positions and heuristic ranks in the same comparator.
    const mapped = nodes.every((k) => k.line);
    return nodes.sort(
      (a, b) => (mapped ? a.line - b.line : rank(a) - rank(b)) || numeric(a, b),
    );
  }
  function leaf(m, parent, x, dims = shape(m), name = m.name) {
    return group(m, parent, name, (c) => emit(c, name, [x], dims, m.line));
  }
  // If an eager attention implementation is present, show its algebra as
  // one expandable alternative. Fused backend kernels need not materialize it.
  const eagerStart = sourceLines.findIndex((s) =>
    /^def eager_attention_forward\b/.test(s),
  );
  const eager = [];
  if (eagerStart >= 0) {
    for (let i = eagerStart + 1; i < sourceLines.length; i++) {
      if (/^(?:class |def |@)/.test(sourceLines[i])) break;
      eager.push(i + 1);
    }
  }
  const eagerLine = (re) => eager.find((i) => re.test(ref(i)));
  function attention(m, c, x) {
    const q = pick(m, /^(q_proj|query|wq|q)$/i),
      k = pick(m, /^(k_proj|key|wk|k)$/i),
      v = pick(m, /^(v_proj|value|wv|v)$/i);
    if (!q || !k || !v) return;
    const o = pick(m, /^(out_proj|o_proj|dense|wo|o|proj)$/i);
    const qn = pick(m, /^(q_norm|query_norm)$/),
      kn = pick(m, /^(k_norm|key_norm)$/);
    if (children(m).some((a) => ![q, k, v, o, qn, kn].includes(a))) return;
    const cross =
      /^(?:encoder_attn|cross_attn|cross_attention|crossattention)$/i.test(
        m.name,
      );
    if (cross && !memory) unverified.add("交叉注意力来源");
    const cfg = m.cfg,
      h =
        (/decoder/i.test(m.path) && cfg.decoder_attention_heads) ||
        cfg.num_attention_heads ||
        cfg.encoder_attention_heads ||
        cfg.n_head ||
        "H",
      kv = cfg.num_key_value_heads || h;
    const headWidth = dim(cfg) / h;
    const d =
      cfg.head_dim ||
      (Number.isInteger(headWidth) && headWidth > 0 ? headWidth : "D");
    const rotary = findLine(m, /apply_rotary|rotary_emb\(/);
    function branch(p, n, heads, rotate) {
      const external = cross && p !== q;
      const dims = ["B", external ? "S" : lengthOf(m), heads, d];
      let z =
        external && !memory
          ? group(p, c, p.name, (cc) =>
              emit(cc, p.name, [], dims, 0, "op", "未确认上下文来源"),
            )
          : leaf(p, c, external ? memory : x, dims);
      if (n) z = leaf(n, c, z, dims);
      if (rotate && rotary) z = emit(c, "RoPE · " + p.name, [z], dims, rotary);
      return z;
    }
    const a = branch(q, qn, h, true),
      b = branch(k, kn, kv, true),
      v0 = branch(v, null, kv, false);

    const formula =
      "标准注意力的等价计算示意。实际内核可能融合步骤，未包含可选掩码与缓存分支。";
    const z = group(
      m,
      c,
      "Attention 计算",
      (p) => {
        const time = lengthOf(m);
        const dims = ["B", h, time, cross ? "S" : time];
        const scores = emit(
          p,
          "Q × Kᵀ · 缩放",
          [a, b],
          dims,
          eagerLine(/matmul.*transpose/),
          "op",
          formula,
        );
        const probs = emit(
          p,
          "Softmax",
          [scores],
          dims,
          eagerLine(/\.softmax\(/),
          "op",
          formula,
        );
        return emit(
          p,
          "加权求和 × V",
          [probs, v0],
          shape(m),
          eagerLine(/matmul.*value/),
          "op",
          formula,
        );
      },
      { caption: h + " 个查询头 · " + kv + " 个 KV 头", algebra: true },
    );
    return o ? leaf(o, c, z) : z;
  }
  function gated(m, c, x) {
    const u = pick(m, /^(up_proj|w3)$/),
      g = pick(m, /^(gate_proj|w1)$/),
      d = pick(m, /^(down_proj|w2)$/);
    if (!u || !g || !d || m.kids.size !== 3) return;
    const dims = shape(m, m.cfg.intermediate_size || "?");
    const a = leaf(g, c, x, dims);
    const act = emit(
      c,
      m.cfg.hidden_act || "Activation",
      [a],
      dims,
      findLine(m, /act_fn\(/),
    );
    const b = leaf(u, c, x, dims);
    return leaf(d, c, emit(c, "Mul", [act, b], dims, findLine(m, /\*/)));
  }
  // A routed set is a family of alternatives, never a sequential stack.
  function bank(m) {
    return pick(m, /^(?:local_)?experts?$/i);
  }
  function routed(m, c, x) {
    const set = bank(m);
    if (!set) return;
    const gate = pick(m, /^(?:gate|router|routing_gate)$/i);
    const members = children(set).sort(numeric);
    const total = m.cfg.num_local_experts ?? m.cfg.num_experts;
    const k =
      m.cfg.num_experts_per_tok ?? m.cfg.num_selected_experts ?? m.cfg.top_k;
    unverified.add("专家命中与权重");
    if (
      !gate ||
      members.length < 2 ||
      (total != null && total !== members.length) ||
      !members.every((e) => /^(?:expert_?)?\d+$/.test(e.name)) ||
      m.kids.size !== 2 ||
      !Number.isInteger(k) ||
      k < 1 ||
      k > members.length
    ) {
      return emit(
        c,
        "Unresolved Routing",
        [x],
        shape(m),
        0,
        "op",
        "无法确认专家分发规则，保留模块树。",
      );
    }
    const scores = group(gate, c, "Router", (cc) =>
      emit(cc, "Router", [x], shape(m, members.length), gate.line),
    );
    const route = emit(
      c,
      "TopK",
      [scores],
      shape(m, k),
      0,
      "op",
      "每个位置选择 " + k + " 个专家。具体索引取决于输入和参数。",
    );
    const paths = group(
      set,
      c,
      "候选专家",
      (parent) =>
        members.map((e) =>
          group(
            e,
            parent,
            "Expert " + e.name,
            (cc) => {
              const id = "N" + e.name;
              const a = emit(
                cc,
                "Dispatch",
                [x, route],
                [id, dim(m.cfg)],
                0,
                "op",
                "候选分支，分配数量可能为零。",
              );
              const start = events.length;
              const result =
                gated(e, cc, a) || emit(cc, "Expert", [a], [id, dim(m.cfg)]);
              for (const ev of events.slice(start))
                for (const t of ev.outputs) t.shape = [id, t.shape.at(-1)];
              return result;
            },
            { candidate: true },
          ),
        ),
      { bank: true },
    );
    return emit(
      c,
      "Expert Merge",
      [route, ...paths],
      shape(m),
      0,
      "op",
      "按路由权重汇合候选输出，并还原位置顺序。",
    );
  }
  const taps = new Map();
  function run(m, parent, x) {
    if (!m.kids.size) {
      const width = m.cfg;
      if (imageModel) {
        if (out.test(m.name)) {
          const sz = weightShape(m);
          const pool = lineFor(/flatten\(self\.pooler/);
          if (pool && sz?.length === 2)
            x = emit(parent, "Pool → Flatten", [x], ["B", sz[1]], pool);
          if (!pool) unverified.add("池化方式");
          return leaf(m, parent, x, ["B", sz?.[0] || config.num_labels || "?"]);
        }
        const prev = events[parseInt(x)].outputs[0].shape;
        return leaf(
          m,
          parent,
          x,
          weightShape(m)?.length === 4 ? ["B", channels(m), "H′", "W′"] : prev,
        );
      }
      if (waveform && weightShape(m)?.length === 3)
        return leaf(m, parent, x, ["B", channels(m), "T′"]);
      if (
        modality(m) === "音频" &&
        /^conv\d$/i.test(m.name) &&
        !width.downsample_hidden_size &&
        width.d_model &&
        width.num_mel_bins
      )
        return leaf(m, parent, x, ["B", width.d_model, "T′"]);
      if (/intermediate_dense/.test(m.name))
        return leaf(m, parent, x, shape(m, width.intermediate_size));
      if (out.test(m.name) && weightShape(m)?.length === 2)
        return leaf(m, parent, x, shape(m, channels(m)));
      if (out.test(m.name))
        return leaf(
          m,
          parent,
          x,
          shape(m, width.vocab_size || width.num_labels || "?"),
        );
      if (/^fc1$|^up_proj$/.test(m.name))
        return leaf(
          m,
          parent,
          x,
          shape(
            m,
            channels(m) ||
              width.encoder_ffn_dim ||
              width.intermediate_size ||
              "?",
          ),
        );
      if (/^conv\d/i.test(m.name))
        return leaf(m, parent, x, [
          "B",
          width.downsample_hidden_size || "C",
          "F′",
          "T′",
        ]);
      if (/^(proj|linear)_?2$/i.test(m.name) && width.output_dim)
        return leaf(m, parent, x, shape(m, width.output_dim));
      return leaf(m, parent, x);
    }
    if (m.stack) {
      const kids = children(m).sort(numeric);
      const title = stackName(m) + " × " + kids.length;
      sections.push({ path: m.path, count: kids.length, title, module: m.id });
      return group(
        m,
        parent,
        title,
        (c) => {
          const states = [x];
          for (const k of kids) states.push(run(k, c, states.at(-1)));
          taps.set(m, states);
          return states.at(-1);
        },
        { stack: true, caption: m.path },
      );
    }
    const title = number(m.name)
      ? stackName(tree[m.parent]) + " " + (Number(m.name) + 1)
      : /self_attn|self_attention/.test(m.name)
        ? "Self Attention"
        : m.name;
    return group(
      m,
      parent,
      title,
      (c) => {
        const special = routed(m, c, x) || attention(m, c, x) || gated(m, c, x);
        if (special) return special;
        const kids = ordered(m);
        const attn = kids.find((k) => att.test(k.name)),
          ff = pick(m, /^feed_forward$/);
        const n1 = pick(m, /^layer_norm$/),
          n2 = pick(m, /^final_layer_norm$/);
        if (
          kids.length === 4 &&
          attn &&
          ff &&
          n1 &&
          n2 &&
          !m.cfg.do_stable_layer_norm
        ) {
          let u = run(attn, c, x);
          u = emit(
            c,
            "Add",
            [x, u],
            shape(m),
            findLine(m, /attn_residual\s*\+/),
          );
          u = run(n1, c, u);
          const v = run(ff, c, u);
          return run(
            n2,
            c,
            emit(
              c,
              "Add",
              [u, v],
              shape(m),
              findLine(m, /\+\s*self\.feed_forward/),
            ),
          );
        }
        if (
          kids.length === 5 &&
          attn &&
          pick(m, /^self_attn_layer_norm$/) &&
          pick(m, /^final_layer_norm$/) &&
          pick(m, /^fc1$/) &&
          pick(m, /^fc2$/) &&
          !m.cls
        ) {
          unverified.add("归一化顺序");
          const a = run(attn, c, run(pick(m, /^self_attn_layer_norm$/), c, x));
          let y = emit(c, "Add", [x, a], shape(m), 0, "op", "结构推断");
          let v = run(pick(m, /^final_layer_norm$/), c, y);
          v = run(pick(m, /^fc1$/), c, v);
          if (m.cfg.activation_function)
            v = emit(
              c,
              m.cfg.activation_function,
              [v],
              events[parseInt(v)].outputs[0].shape,
            );
          v = run(pick(m, /^fc2$/), c, v);
          return emit(c, "Add", [y, v], shape(m), 0, "op", "结构推断");
        }
        const sourceBlock =
          m.cls &&
          kids.every((k) => k.line) &&
          m.cls.ops.some((i) => /\bresidual\s*=/.test(ref(i)));
        if (sourceBlock) {
          let z = x,
            skip = null;
          for (const i of m.cls.ops) {
            const text = ref(i);
            if (/^residual\s*=/.test(text)) skip = z;
            for (const k of kids) if (k.line === i) z = run(k, c, z);
            if (/self\.act(?:ivation)?(?:_fn)?\(/.test(text))
              z = emit(
                c,
                m.cfg.activation_function || m.cfg.hidden_act || "Activation",
                [z],
                events[parseInt(z)].outputs[0].shape,
                i,
              );
            if (skip && /\bresidual\s*\+|\+\s*residual\b/.test(text)) {
              if (!/\bif\b/.test(text) || conditionalSkip(m))
                z = emit(
                  c,
                  "Add",
                  [skip, z],
                  events[parseInt(z)].outputs[0].shape,
                  i,
                );
              skip = null;
            }
          }
          return z;
        }
        let z = x;
        // Without the implementation, only recognize a pre-norm residual
        // pattern when the two branch / normalization pairs are present.
        const preNorm =
          !sourceBlock &&
          kids.length === 4 &&
          norm.test(kids[0].name) &&
          att.test(kids[1].name) &&
          norm.test(kids[2].name) &&
          (/mlp|ffn/i.test(kids[3].name) || bank(kids[3]));
        let skip = z;
        for (const child of kids) {
          const prior = z;
          z = run(child, c, z);
          if (
            /^pos_conv_embed/.test(child.name) &&
            findLine(m, /\+ position_embeddings/)
          )
            z = emit(
              c,
              "Add",
              [prior, z],
              shape(m),
              findLine(m, /\+ position_embeddings/),
            );
          if (preNorm && (child === kids[1] || child === kids[3])) {
            z = emit(
              c,
              "Add",
              [skip, z],
              shape(m),
              0,
              "op",
              "依照双归一化 Transformer 结构推断的残差。",
            );
            skip = z;
          }
          if (child.line && /\bgelu\(/i.test(ref(child.line)))
            z = emit(
              c,
              "GELU",
              [z],
              events[parseInt(z)].outputs[0].shape,
              child.line,
            );
        }
        return z;
      },
      { caption: m.cls?.name || m.path },
    );
  }
  // Partition at repeated stacks. Retain the original module IDs and paths in
  // the tree even when the overview groups consecutive projections together.
  function stages(m, parent, x, omit = new Set()) {
    const kids = ordered(m).filter((k) => !omit.has(k));
    if (!kids.length) return x;
    if (!kids.some((k) => k.stack)) {
      return kids.reduce((z, k) => run(k, parent, z), x);
    }
    const at = kids.findIndex((k) => k.stack);
    let z = x;
    function sequence(part, before) {
      if (!part.length) return;
      const first = part[0],
        last = part.at(-1);
      const title =
        part.length === 1
          ? first.name
          : before
            ? modality(m) + "特征提取"
            : modality(m) + "输出投影";
      const build = (c) => {
        for (let i = 0; i < part.length; i++) {
          const k = part[i],
            next = part[i + 1];
          const prior = z;
          if (before && k.name === "embed_positions" && hasConv(m)) {
            const transpose = emit(c, "Transpose", [z], shape(m));
            const pos = group(k, c, k.name, (cc) =>
              emit(cc, k.name, [], ["T′", dim(m.cfg)], k.line),
            );
            z = emit(c, "位置编码相加", [transpose, pos], shape(m));
            continue;
          }
          z = run(k, c, z);
          if (
            /^pos_conv_embed/.test(k.name) &&
            findLine(m, /\+ position_embeddings/)
          )
            z = emit(
              c,
              "Add",
              [prior, z],
              shape(m),
              findLine(m, /\+ position_embeddings/),
            );
          if (k.line && /\bgelu\(/i.test(ref(k.line)))
            z = emit(
              c,
              "GELU",
              [z],
              events[parseInt(z)].outputs[0].shape,
              k.line,
            );
          if (next?.line > k.line) {
            const line = m.cls?.ops.find(
              (j) =>
                j > k.line &&
                j < next.line &&
                /self\.act(?:ivation)?(?:_fn)?\(/.test(ref(j)),
            );
            if (line)
              z = emit(
                c,
                m.cfg.activation_function || m.cfg.hidden_act || "Activation",
                [z],
                shape(m),
                line,
              );
          }
        }
        if (before) {
          const pos = findLine(
            m,
            /\+\s*positional_embedding|\+\s*position_embeddings/,
          );
          if (
            pos &&
            !part.some((v) => /^pos_conv_embed|^embed_positions$/.test(v.name))
          )
            z = emit(c, "位置编码相加", [z], shape(m), pos);
        }
      };
      if (part.length > 1)
        group(m, parent, title, build, {
          caption: first.name + " → " + last.name,
        });
      else build(parent);
    }
    sequence(kids.slice(0, at), true);
    let start = at;
    for (let i = at; i < kids.length; i++)
      if (kids[i].stack) {
        sequence(kids.slice(start, i), false);
        z = run(kids[i], parent, z);
        start = i + 1;
      }
    sequence(kids.slice(start), false);
    return z;
  }
  let trunk = root;
  while (
    trunk.kids.size === 1 &&
    !children(trunk)[0].stack &&
    children(trunk)[0].kids.size
  )
    trunk = children(trunk)[0];
  const direct = children(trunk);
  const branch = direct.filter(
    (k) => modality(k) && k.kids.size && !isAdapter(k),
  );
  const text =
    direct.find((k) => pick(k, tok)) || (pick(trunk, tok) ? trunk : null);
  const embedding = text && pick(text, tok);
  const heads = direct.filter((k) => out.test(k.name));
  const encoder = pick(trunk, /^encoder$/),
    decoder = pick(trunk, /^decoder$/);
  const paired = config.is_encoder_decoder && encoder && decoder;
  // Resolve separate input ports before using any fallback order. A
  // parameter directory may nest embeddings below several wrappers.
  const within = (m, re) =>
    tree.filter((k) => k.path.startsWith(m.path + ".") && re.test(k.name));
  const unique = (items) => (items.length === 1 ? items[0] : null);
  const patches = tree.filter((k) =>
    /^patch_embed(?:ding|dings)?$/.test(k.name),
  );
  const words = tree.filter((k) => tok.test(k.name));
  const owner = (k) =>
    k && direct.find((v) => k === v || k.path.startsWith(v.path + "."));
  const patch = unique(patches),
    word = unique(words);
  const image = owner(patch),
    language = owner(word);
  const multi = patches.length > 0 && words.length > 0;
  const projection = unique(direct.filter(isAdapter));
  const marker = config.image_token_index ?? config.image_token_id;
  const logitScale = trunk.tensors.some((t) => t.name === "logit_scale");
  const dual =
    multi &&
    image &&
    language &&
    image !== language &&
    logitScale &&
    marker == null;
  const visualStack =
    image && unique(within(image, /./).filter((m) => m.stack));
  const languageStack =
    language && unique(within(language, /./).filter((m) => m.stack));
  const languageHead = language && unique([...within(language, out), ...heads]);
  const fused =
    multi &&
    image &&
    language &&
    image !== language &&
    projection &&
    Number.isInteger(marker) &&
    languageHead;
  const projectionSteps = projection ? ordered(projection) : [];
  const inWidth = weightShape(projectionSteps[0] || projection || root)?.[1];
  const outWidth = channels(projectionSteps.at(-1) || projection || root);
  const compatible = (a, b) =>
    !Number.isInteger(a) || !Number.isInteger(b) || a === b;
  const imageWidth =
    dim(config.vision_config || {}) === "?"
      ? channels(patch || root)
      : dim(config.vision_config);
  const textWidth =
    dim(config.text_config || {}) === "?"
      ? weightShape(word || root)?.[1]
      : dim(config.text_config);
  const layer = config.vision_feature_layer ?? -1;
  const useTowers =
    !!(
      config.vision_config &&
      config.text_config &&
      (dual || fused) &&
      visualStack &&
      languageStack
    ) &&
    (dual
      ? direct.every(
          (k) => [image, language].includes(k) || /projection/.test(k.name),
        )
      : Number.isInteger(layer) &&
        layer >= -visualStack.kids.size - 1 &&
        layer <= visualStack.kids.size &&
        compatible(imageWidth, inWidth) &&
        compatible(textWidth, outWidth) &&
        direct.every((k) =>
          [image, language, projection, languageHead].includes(k),
        ));
  let secondary;
  function towers(c) {
    const vcfg = config.vision_config,
      tcfg = config.text_config;
    const pixels = emit(
      c,
      "pixel_values",
      [],
      ["B", vcfg.num_channels || weightShape(patch)?.[1] || "C", "H", "W"],
      0,
      "input",
    );
    const ids = emit(c, "Token IDs", [], ["B", "S"], 0, "input");
    if (fused) languageStack.decoder = true;
    if (!imageWidth || !textWidth) unverified.add("隐藏维度");
    function stem(tower, emb, input, stack, width) {
      const dims = shape(stack, width || "?");
      return group(
        tower,
        c,
        tower === language ? "词元嵌入" : "图像分块嵌入",
        (cc) => {
          let z = leaf(emb, cc, input, dims);
          const pos = unique(
            within(
              tower,
              /^(?:embed_positions|position_embedding|position_embeddings)$/,
            ),
          );
          if (pos) {
            const pk = group(pos, cc, pos.name, (p) =>
              emit(p, pos.name, [], dims.slice(1), pos.line),
            );
            z = emit(cc, "Add", [z, pk], dims);
          }
          const pre = pick(
            tree[emb.parent].parent >= 0
              ? tree[tree[emb.parent].parent]
              : tower,
            /^pre_laye?rnorm$/,
          );
          if (pre) z = leaf(pre, cc, z, dims);
          return z;
        },
      );
    }
    function encode(tower, emb, input, stack, width) {
      const z = stem(tower, emb, input, stack, width);
      if (Number.isInteger(width) && dim(stack.cfg) === "?") {
        const bound = { ...stack.cfg, hidden_size: width };
        for (const m of [stack, ...within(stack, /./)]) m.cfg = bound;
      }
      return run(stack, c, z);
    }
    function pool(tower, z, width) {
      const tail = pick(tower, /^(?:post_layernorm|final_layer_norm)$/);
      if (tail) z = leaf(tail, c, z, shape(tower, width || "?"));
      const head = pick(tower, /^(?:pooler|head)$/);
      const dims = ["B", width || "?"];
      const pooled = head
        ? leaf(head, c, z, dims, "Pooling")
        : emit(c, "Pooling", [z], dims);
      const proj = unique(
        direct.filter(
          (m) =>
            /projection/.test(m.name) &&
            (tower === image) === vision.test(m.name),
        ),
      );
      return proj
        ? leaf(proj, c, pooled, [
            "B",
            channels(proj) || config.projection_dim || "?",
          ])
        : pooled;
    }
    let v = encode(image, patch, pixels, visualStack, imageWidth);
    if (dual) {
      v = pool(image, v, imageWidth);
      const t = pool(
        language,
        encode(language, word, ids, languageStack, textWidth),
        textWidth,
      );
      unverified.add("池化与相似度细节");
      const score = emit(
        c,
        "Similarity",
        [t, v],
        ["B_text", "B_image"],
        0,
        "op",
        "独立编码两路输入，再计算配对分数。",
      );
      secondary = emit(c, "Transpose", [score], ["B_image", "B_text"]);
      return score;
    }
    v = taps.get(visualStack).at(layer);
    const tw = textWidth || outWidth || "?";
    const features = group(projection, c, "特征投影", (cc) => {
      let z = emit(
        cc,
        "Select Features",
        [v],
        ["B", "P", imageWidth || "?"],
        0,
        "op",
        "按配置取隐藏状态 " + layer + "，选取视觉位置。",
      );
      if (!projectionSteps.length)
        return emit(cc, "Projection", [z], ["B", "P", tw]);
      for (const [i, m] of projectionSteps.entries()) {
        const dims = ["B", "P", channels(m) || tw];
        z = leaf(m, cc, z, dims);
        if (i < projectionSteps.length - 1 && config.projector_hidden_act)
          z = emit(cc, config.projector_hidden_act, [z], dims);
      }
      return z;
    });
    const z = stem(language, word, ids, languageStack, textWidth);
    const mask = emit(c, "构造掩码", [ids], ["B", "S", tw]);
    const evidence = lineFor(/\.masked_scatter\s*\(/);
    if (!evidence) unverified.add("模态汇合方式");
    const fusedKey = emit(
      c,
      evidence ? "Masked Scatter" : "Feature Injection",
      [z, mask, features],
      ["B", "S", tw],
      evidence,
      "op",
      "按图像占位标记推断特征注入，具体布局待验证。",
    );
    let y = run(languageStack, c, fusedKey);
    const tail = pick(tree[languageStack.parent], /^(norm|final_layer_norm)$/);
    if (tail) y = leaf(tail, c, y, ["B", "S", tw]);
    return leaf(languageHead, c, y, [
      "B",
      "S",
      channels(languageHead) || tcfg.vocab_size || config.vocab_size || "?",
    ]);
  }
  const structureOnly =
    inventory ||
    (multi
      ? !useTowers
      : !paired &&
        !embedding &&
        !branch.length &&
        !imageModel &&
        !waveform &&
        !stackDepth(trunk) &&
        !trunk.stack &&
        direct.length > 1 &&
        // A reference in forward is not proof that sibling calls form a chain.
        !direct.every(
          (k) =>
            k.line && /^([a-z_]\w*)\s*=\s*self\.\w+\(\1[,)]/i.test(ref(k.line)),
        ));
  const primary = group(
    root,
    -1,
    root.type,
    (c) => {
      if (!inventory && useTowers) return towers(c);
      if (structureOnly) {
        unverified.add("跨模块顺序");
        function structure(k, parent) {
          return group(k, parent, k.name, (cc) =>
            k.kids.size
              ? children(k)
                  .sort(numeric)
                  .map((v) => structure(v, cc))
                  .at(-1)
              : emit(cc, k.name, [], ["?"], k.line),
          );
        }
        return direct
          .sort(numeric)
          .map((k) => structure(k, c))
          .at(-1);
      }
      if (paired) {
        const shared = pick(trunk, /^shared$/);
        const ids = emit(c, "Token IDs", [], ["B", "S"], 0, "input");
        const target = emit(c, "Decoder IDs", [], ["B", "D"], 0, "input");
        function stream(m, input) {
          const emb = pick(m, tok) || shared,
            pos = pick(m, /^embed_positions$/);
          let y = emb ? leaf(emb, c, input, shape(m), "embed_tokens") : input;
          if (pos)
            y = emit(c, "Add", [y, leaf(pos, c, input, shape(m))], shape(m));
          return stages(m, c, y, new Set([emb, pos]));
        }
        memory = stream(encoder, ids);
        let y = stream(decoder, target);
        for (const h of heads) y = run(h, c, y);
        return y;
      }
      const inputs = [];
      for (const m of branch) {
        const dims = m.cfg.num_mel_bins
          ? ["B", m.cfg.num_mel_bins, "T"]
          : ["B", "…"];
        inputs.push([m, emit(c, modality(m) + "特征", [], dims, 0, "input")]);
      }
      let token;
      if (embedding) token = emit(c, "Token IDs", [], ["B", "S"], 0, "input");
      if (!embedding && !branch.length) {
        const start = emit(
          c,
          imageModel ? "pixel_values" : waveform ? "input_values" : "模型输入",
          [],
          imageModel
            ? ["B", config.num_channels, "H", "W"]
            : waveform
              ? ["B", "T"]
              : ["B", "…"],
          0,
          "input",
        );

        return stages(trunk, c, start);
      }
      const streams = inputs.map(([m, key]) => stages(m, c, key));
      const consumed = new Set([...branch, ...heads, text, embedding]);
      let z = embedding ? run(embedding, c, token) : streams.shift();
      const pos =
        text && pick(text, /^(?:embed_positions|position_embeddings|wpe)$/);
      if (pos && token) {
        const positions = run(pos, c, token);
        consumed.add(pos);
        z = emit(
          c,
          "Add",
          [z, positions],
          shape(text),
          0,
          "op",
          "词元向量与位置向量相加，按嵌入路径推断。",
        );
      }
      if (streams.length) {
        for (const m of direct.filter(
          (m) => isAdapter(m) && !consumed.has(m),
        )) {
          if (streams.length !== 1) {
            unverified.add("多路投影来源");
            continue;
          }
          const size = config.audio_merge_size;
          if (
            Number.isInteger(size) &&
            size > 1 &&
            branch[0]?.cfg?.d_model &&
            modality(branch[0]) === "音频"
          ) {
            const merged = branch[0].cfg.d_model * size;
            streams[0] = emit(
              c,
              "时间合并 × " + size,
              [streams[0]],
              ["B", "A", merged],
              lineFor(/return .*reshape.*merge_size/),
            );
            const seq = pick(m, /^layers$/);
            const parts = seq ? ordered(seq) : [];
            // Recognize only an unambiguous flat, literal Sequential.
            // A gap in parameter indices alone cannot identify an activation.
            const candidates = [];
            if (seq && parts.length && parts.every((p) => number(p.name))) {
              for (let i = 0; i < sourceLines.length; i++) {
                const match = sourceLines[i].match(
                  /^\s*self\.(\w+)\s*=\s*nn\.Sequential\(\s*$/,
                );
                if (match?.[1] !== seq.name) continue;
                const entries = [];
                let j = i + 1;
                for (; j < sourceLines.length; j++) {
                  const part = sourceLines[j].match(
                    /^\s*nn\.(\w+)\([^()]*\),?\s*$/,
                  );
                  if (!part) break;
                  entries.push({ name: part[1], line: j + 1 });
                }
                if (
                  sourceLines[j]?.trim() === ")" &&
                  parts.every((p) => entries[+p.name]) &&
                  entries.every(
                    (e, k) =>
                      parts.some((p) => +p.name === k) ||
                      /^(SiLU|ReLU|GELU|Dropout|Identity)$/.test(e.name),
                  )
                )
                  candidates.push(entries);
              }
            }
            streams[0] = group(m, c, "特征投影", (cc) => {
              let a = streams[0];
              if (candidates.length === 1) {
                for (const [i, e] of candidates[0].entries()) {
                  const part = parts.find((p) => +p.name === i);
                  const apply = (owner) =>
                    emit(
                      owner,
                      e.name,
                      [a],
                      [
                        "B",
                        "A",
                        part
                          ? channels(part) || dim(text.cfg)
                          : events[parseInt(a)].outputs[0].shape.at(-1),
                      ],
                      e.line,
                    );
                  if (part) modules[part.id].type = e.name;
                  a = part ? group(part, cc, e.name, apply) : apply(cc);
                }
                return a;
              }
              unverified.add("投影内部结构");
              return emit(cc, "Projection", [a], ["B", "A", dim(text.cfg)]);
            });
          } else streams[0] = run(m, c, streams[0]);
          consumed.add(m);
        }
        const fusion =
          sourceLines.findIndex(
            (s) => /\.masked_scatter\s*\(/.test(s) && !s.trim().startsWith("#"),
          ) + 1;
        if (!fusion) unverified.add("模态汇合方式");
        const mask =
          fusion &&
          token &&
          lineFor(/mask.*\.expand_as\(/) &&
          lineFor(/input_ids.*==\s*self\.config\.\w+_token_id/);
        if (fusion && !mask) unverified.add("掩码来源");
        const maskKey = mask
          ? emit(c, "构造掩码", [token], shape(text), mask)
          : null;
        z = emit(
          c,
          fusion ? "Masked Scatter" : "特征汇合",
          [z, ...(maskKey ? [maskKey] : []), ...streams],
          shape(text || trunk),
          fusion,
          "op",
          fusion
            ? "根据掩码将编码特征写入嵌入序列的对应位置。"
            : "检测到多路输入，具体合并方式未知。",
        );
      }
      if (text) z = stages(text, c, z, consumed);
      if (text !== trunk)
        for (const m of ordered(trunk)) if (!consumed.has(m)) z = run(m, c, z);
      for (const m of heads) z = run(m, c, z);
      if (
        !heads.length &&
        embedding &&
        (/ForCausalLM|LMHeadModel/.test(config.architectures?.[0] || "") ||
          (config.tie_word_embeddings === true &&
            (lineFor(/self\.lm_head\(/) ||
              /ForConditionalGeneration/.test(
                config.architectures?.[0] || "",
              )))) &&
        config.tie_word_embeddings !== false &&
        text.cfg.vocab_size
      ) {
        z = emit(
          c,
          "共享嵌入输出投影",
          [z],
          shape(text, text.cfg.vocab_size),
          0,
          "op",
          "由因果语言模型结构推断，可能与输入词嵌入共享权重。",
        );
      }
      return z;
    },
    { overview: true },
  );
  if (!events.length || !primary || events.length === 1)
    throw Error("没有可展开的模块路径");
  const linked = events.filter((e) => e.src[1]).length;
  const evidence = src?.url || null;
  return {
    version: 2,
    name: id,
    sourceKind: "hypothesis",
    engine: inventory ? "HF · 仅参数结构" : "HF · 静态推断",
    hf: {
      id,
      revision,
      file,
      languageOutput: /lm_head|共享嵌入输出投影/.test(
        events[parseInt(primary)].op,
      ),
      weights: names.length,
      structureOnly,
      inventory,
      uncertain: [...unverified],
      source: evidence,
      audit,
      sections,
      linked,
      arch: config.architectures?.[0] || config.model_type,
    },
    events,
    calls,
    modules,
    lines,
    results: structureOnly
      ? []
      : secondary
        ? [primary, secondary]
        : memory &&
            !heads.length &&
            !/ForConditionalGeneration/.test(config.architectures?.[0] || "")
          ? [primary, memory]
          : [primary],
    warnings: [],
    sample: 0,
  };
}
