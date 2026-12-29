// Presentation only. Everything here is derived from the current recording.
// Graph nodes retain their original intervals, tensor keys and call identities.
const story = (() => {
  let technical = false;
  let signatures = [],
    results = new Set(),
    descriptions = new WeakMap();
  const tones = {
    input: ["#3758b2", "#ecf2ff", "M4 12h12m-5-5 5 5-5 5M15 4h5v16h-5"],
    output: ["#08715a", "#e2f6ed", "M9 4H4v16h5m-1-8h12m-5-5 5 5-5 5"],
    stack: [
      "#7049af",
      "#f1edff",
      "M3 7l9-4 9 4-9 4-9-4m0 5 9 4 9-4M3 17l9 4 9-4",
    ],
    attention: [
      "#9b4285",
      "#fbeaf7",
      "M4 5h4v4H4zM16 5h4v4h-4zM10 16h4v4h-4zM6 9l6 7 6-7M8 7h8",
    ],
    join: [
      "#ad5616",
      "#fff1db",
      "M5 4v3q0 4 7 6v7m7-16v3q0 4-7 6m-4 3 4 4 4-4",
    ],
    aux: ["#536b83", "#eff3f7", "M4 6h16M4 12h16M4 18h16M8 4v4m8 2v4M9 16v4"],
    op: ["#146e7c", "#e6f7f8", "M4 7l8-4 8 4v10l-8 4-8-4zM4 7l8 4 8-4m-8 4v10"],
  };
  function init() {
    descriptions = new WeakMap();
    results = new Set(D.results || []);
    // Intern bottom-up structural tuples. Numbered siblings may differ in
    // their submodules or projection widths even when their class is shared.
    const mods = IR.modules,
      children = IR.children,
      intern = new Map();
    signatures = [];
    const order = [...IR.roots];
    for (let i = 0; i < order.length; i++) order.push(...children[order[i]]);
    for (let j = order.length - 1; j >= 0; j--) {
      const i = order[j],
        m = mods[i];
      const key = JSON.stringify([
        m.type,
        (m.tensors || []).map((t) => [t.shape, !!t.buffer]),
        children[i].map((id) => signatures[id]),
      ]);
      if (!intern.has(key)) intern.set(key, intern.size);
      signatures[i] = intern.get(key);
    }
  }
  function signature(n, concatLoop = false) {
    const c = C[n.call];
    if (!c?.inferred && !concatLoop) return signatures[c?.module];
    // Exporters often use globally numbered parameter and scope names.
    // Repeated blocks may grow channels. Compare local operator topology,
    // not exported identifiers or a fixed channel width.
    if (n.scopeSignature == null)
      n.scopeSignature = JSON.stringify(
        E.slice(n.start, n.end + 1).map((e) => [
          e.op,
          e.keys.length,
          e.inputs.map((k) =>
            first(k) < n.start ? "in" : [first(k) - n.start, k.split(":")[1]],
          ),
        ]),
      );
    return n.scopeSignature;
  }
  // Only merge a single-use formatting chain into its *actual* consumer.
  // No calls are removed. Expanding the new range exposes both originals.
  function fold(arr) {
    const out = [];
    for (const n of arr) {
      const v = out.at(-1);
      if (
        v &&
        ["op", "range"].includes(v.kind) &&
        v.len <= 12 &&
        n.kind === "module" &&
        !C[n.call]?.inferred &&
        n.len <= 32
      ) {
        const events = E.slice(v.start, v.end + 1);
        const ext = events
          .flatMap((e) => e.keys)
          .flatMap((k) => U.get(k).filter((j) => j > v.end));
        // Collapse a concatenation followed solely by view operations
        // when its only external consumer is this exact call.
        if (
          /^(cat|concat)$/.test(events.at(-1)?.op) &&
          ext.length &&
          ext.every((j) => j >= n.start && j <= n.end) &&
          !events.some((e) => e.keys.some((k) => results.has(k))) &&
          E.slice(n.start, n.end + 1).every((e) =>
            /^(alias|view|reshape|flatten|_unsafe_view)(\.|$)/.test(e.op),
          )
        ) {
          const chain = pack([v, n], "拼接与重排");
          chain.semantic = true;
          chain.flowRole = "join";
          out[out.length - 1] = chain;
          continue;
        }
        if (
          events.every(
            (e) =>
              e.kind === "op" &&
              /^(alias|slice|select|view|reshape|contiguous|flatten|squeeze|unsqueeze|transpose|permute|_unsafe_view)(\.|$)/i.test(
                e.op,
              ) &&
              e.keys.every((k) => !results.has(k) && U.get(k).length),
          ) &&
          ext.length &&
          ext.every((j) => j >= n.start && j <= n.end)
        ) {
          const block = pack([v, n], n.name);
          block.consumer = n;
          out[out.length - 1] = block;
          continue;
        }
      }
      out.push(n);
    }
    return out;
  }
  const resultKeys = (n) =>
    [...results].filter((k) => first(k) >= n.start && first(k) <= n.end);
  function dimsOf(n) {
    const p = ports(n);
    const inKey = p.ins[0],
      outKey =
        p.outs.find((k) => U.get(k)?.some((i) => i > n.end)) ||
        resultKeys(n)[0] ||
        p.outs[0];
    return {
      a: T.get(inKey)?.shape || [],
      b: T.get(outKey)?.shape || [],
      inKey,
      outKey,
    };
  }
  const dims = (a) => (a.length ? a.join("×") : "标量");
  const opName = (n) =>
    E[n.start].op.split(".")[0].toLowerCase().replace(/^_/, "");
  function auxiliary(k) {
    // Only a tensor's own name or a known predicate port is evidence.
    // "masked_scatter" and "position_embeddings" can produce primary features.
    const name = tname(k)
      .split(/[./]/)
      .at(-1)
      .replace(/(?:_output_|[_:])\d+$/, "")
      .toLowerCase();
    if (/(^|_)(mask|masks|position_ids|cache_position)$/.test(name))
      return true;
    const consumers = U.get(k);
    return (
      T.get(k)?.dtype === "bool" &&
      !!consumers?.length &&
      consumers.every((i) => {
        const e = E[i],
          op = e.op.split(".")[0].toLowerCase();
        const slot =
          op === "where"
            ? 0
            : /^masked_(fill|scatter|select)_?$/.test(op)
              ? 1
              : -1;
        if (slot < 0) return false;
        const args = e.inputNames || e.inputs,
          key = e.inputNames ? tname(k) : k;
        return (
          args[slot] === key && args.indexOf(key) === args.lastIndexOf(key)
        );
      })
    );
  }
  const inputRoles = {
    input_ids: "输入词元",
    decoder_input_ids: "解码器词元",
    pixel_values: "图像像素",
    input_values: "输入采样值",

    pixel_mask: "图像掩码",
    input_features: "输入特征",
    feature_attention_mask: "特征掩码",
    attention_mask: "注意力掩码",
    position_ids: "位置编号",
    token_type_ids: "分段编号",
    inputs_embeds: "输入嵌入",
    input: "模型输入",
  };
  function classify(n) {
    const actual = n.consumer || n;
    const c = C[actual.call],
      name = actual.name;
    const leaf = c?.attr?.split(".").at(-1) || "";
    const s = (name + " " + leaf).toLowerCase();
    const op = opName(n);
    const tags = patterns.tags.get(n.start) || [];
    const stacks =
      n.kind === "module"
        ? n.children
            .map((c) =>
              c.kind === "repeat"
                ? c
                : c.children.find(
                    (q) => q.kind === "repeat" && q.len > c.len * 0.5,
                  ),
            )
            .filter(Boolean)
        : [];
    const stack =
      n.kind === "repeat" ? n : stacks.length > 1 ? null : findStack(n);
    const data = (title, role = "op", hint = "") => ({
      title,
      role,
      hint,
      stack,
      stacks,
    });
    if (D.hf?.structureOnly) return data(name);
    const plain = (title, role) => ({
      ...data(title, role),
      stack: null,
      stacks: [],
    });
    if (n.through)
      return plain(
        (locale.en() ? "At layer " : "追踪至层 ") + n.through,
        "stack",
      );
    if (D.blocked && n.end === D.blocked.event && n.kind === "range")
      return plain(
        D.blocked.reason === "operator"
          ? locale.en()
            ? "Failed operation"
            : "算子异常"
          : "等待实际值",
        "aux",
      );
    if (D.blocked && n.len === 1 && n.start === D.blocked.event)
      return plain(
        D.blocked.reason === "operator"
          ? locale.en()
            ? "Failed operation"
            : "算子异常"
          : "等待实际值",
        "aux",
      );
    if (n.stageIndex)
      return plain(
        "阶段 " + n.stageIndex + " · " + dimsOf(n).b.join("×"),
        "stack",
      );
    if (D.hf) {
      if (name === "Feature Injection") return plain("特征注入", "join");
      if (c?.candidate) return plain("候选专家 " + leaf, "stack");
      if (c?.bank) return plain("候选专家 × " + n.children.length, "stack");
      if (name === "TopK")
        return plain(
          "路由选择 Top " + E[n.start].outputs[0].shape.at(-1),
          "aux",
        );
      if (name === "Expert Merge") return plain("加权汇合", "join");
      if (name === "Router") return plain("路由打分");
      if (name === "Dispatch") return plain("按索引分发");
      if (name === "Similarity") return plain("配对相似度", "join");
      if (name === "Select Features") return plain("选取视觉特征");
      if (name === "Unresolved Routing") return plain("路由未确认", "aux");
      if (["图像分块嵌入", "词元嵌入", "特征投影"].includes(name))
        return plain(name);
    }
    if (n.kind === "range" && n.len < 25 && /norm/.test(s)) {
      const ops = E.slice(n.start, n.end + 1).map((e) => e.op.split(".")[0]);
      if (
        ops.filter((x) => x === "linalg_vector_norm").length === 2 &&
        ops.includes("mm")
      )
        return plain("配对相似度", "join");
    }
    if (n.kind === "module") {
      if (/router$/i.test(name)) return plain("路由打分");
      if (
        /sparse.*moe|moe.*block|mixtureofexperts/.test(s) ||
        n.children.some((x) => C[x.call]?.bank)
      )
        return plain("专家路由");
      if (/^expert_?\d+$/.test(leaf))
        return plain("专家 " + leaf.match(/\d+$/)[0]);
      if (leaf === "backbone") return data("骨干网络", "stack");
      if (leaf === "neck") return plain("多尺度特征融合", "join");
      if (leaf === "encoder" && n.parent?.showStages) return plain("特征编码");
      if (/visual_embed/.test(s)) return plain("图像分块嵌入");
      if (/textembeddings|text_embeddings/.test(s)) return plain("文本嵌入");
    }
    if (/nolayernormconv|groupnormconv/.test(s)) return data("卷积提取");
    if (/embed_positions|pos_conv_embed/.test(s))
      return data("位置嵌入", "aux");
    if (/layernorm_embedding/.test(s)) return data("层归一化");
    if (/featureprojection|feature_projection/.test(s)) return data("特征投影");
    if (n.spatial || n.semantic) return plain(n.name, n.flowRole);
    if (n.fusion)
      return { ...data("特征注入", "join"), stack: null, stacks: [] };
    if (n.kind === "module" && !n.ordinal) {
      if (/adapt[eo]r|featureprojection|feature_projection/.test(s))
        return data("特征投影");
      if (/featureextractor|feature_extractor|featureencoder/.test(s))
        return { ...data("卷积前端"), stack: null, stacks: [] };

      if (/language_model/.test(s) && stack) return data("文本解码", "stack");
      if (/encoder_attn|cross_attn/.test(leaf) && !/norm/.test(leaf))
        return data("交叉注意力", "attention");
      if (/audio_mask/.test(s)) return data("构造掩码", "aux");
      if (
        (/^(audio|speech)|音频/.test(s) ||
          (stack &&
            E.slice(n.start, n.start + 12).some(
              (e) => /conv/i.test(e.op) && e.outputs[0]?.shape.length === 3,
            ))) &&
        stack
      )
        return data("音频编码", "stack");
      if (/pool/.test(s) && !/classifi/.test(s)) return data("池化");
    }
    if (n.slice) return data(n.name, "stack");
    if (n.kind === "input") {
      const key = E[n.start].keys[0],
        id = tname(key) || name;
      if (/(?:^|_)feature_lengths$/.test(id))
        return data("有效长度", "aux", "输入");
      if (/(?:^|_)chunk_mapping$/.test(id))
        return data("分块归属", "aux", "输入");
      return data(
        Object.hasOwn(inputRoles, id) ? inputRoles[id] : label(n),
        auxiliary(key) ? "aux" : "input",
        "输入",
      );
    }
    if (n.kind === "repeat" || n.ordinal) {
      const r = n.ordinal ? n.parent : n;
      const series = (r.name + " " + r.children[0].name).toLowerCase();
      const part = /decoder|解码/.test(series)
        ? "解码"
        : /encoder|编码/.test(series)
          ? "编码"
          : "";
      const same = r.children.every(
        (q) =>
          C[q.call]?.module != null &&
          C[q.call]?.module === C[r.children[0].call]?.module,
      );
      const what = same ? "共享模块" : part ? part + "层" : "重复块";
      return data(
        n.ordinal
          ? same
            ? "第 " + n.ordinal + " 次调用"
            : "第 " + n.ordinal + " 层 · " + (part || "重复块")
          : what,
        "stack",
        same ? "次调用" : "层",
      );
    }
    if (n.kind === "op" || (!c && n.len === 1)) {
      if (/masked[ _]?scatter/.test(op)) return data("按掩码融合", "join");
      if (/^(add|addv2)$/.test(op) && tags.includes("residual"))
        return data("残差相加", "join", "拓扑候选");
      if (/^(cat|concat|stack)$/.test(op))
        return data(op === "stack" ? "堆叠张量" : "拼接张量", "join");
      if (/^(softmax|safe_softmax)$/.test(op))
        return data("Softmax", "attention");
      if (/^(mm|bmm|matmul|addmm)$/.test(op))
        return data(op === "addmm" ? "矩阵乘加" : "矩阵乘法");
      if (/^(view|reshape|unsafe_view)$/.test(op)) return data("重排形状");
      if (/^(permute|transpose)$/.test(op)) return data("调整轴顺序");
      if (/^(add|mul|sub|div)$/.test(op))
        return data(label(n), E[n.start].inputs.length > 1 ? "join" : "op");
      return data(label(n));
    }
    if (n.kind === "range" && !n.consumer) {
      if (
        E[n.start].kind === "input" &&
        E.slice(n.start, n.end + 1).every(
          (e) =>
            e.kind === "input" ||
            e.kind === "bridge" ||
            /^(unsqueeze|to|lift_fresh|detach_|view|reshape)(\.|$)/.test(e.op),
        )
      )
        return data("准备输入张量", "input");
      if (/掩码/.test(name)) return data(name, "aux");
      if (n.len < 60) {
        const ops = E.slice(n.start, n.end + 1).map((e) => e.op.split(".")[0]);
        if (
          ops.some((op) => /^conv/i.test(op)) &&
          ops.some((op) => /pool/i.test(op))
        )
          return data("卷积与池化");
        if (
          ops.some((op) => /pool/i.test(op)) &&
          ops.some((op) => /^(addmm|mm|linear|matmul)$/i.test(op))
        )
          return data("池化与投影");
        if (ops.includes("mm") && ops.includes("div") && ops.includes("pow"))
          return data("归一化与点积", "join");
        if (
          ops.some((t) => /softmax/.test(t)) &&
          ops.some((t) => /^(bmm|matmul)$/.test(t))
        )
          return data("注意力加权", "attention");
        if (ops.some((t) => /softmax/.test(t))) return data("Softmax 归一化");
        if (
          ops.every((t) =>
            /^(view|slice|expand|select|transpose|unsqueeze|reshape|permute|_unsafe_view)$/.test(
              t,
            ),
          )
        )
          return data("调整张量布局", "aux");
      }
      return data(label(n));
    }
    if (n.kind === "module" && n.len > 1 && !D.hf) {
      const scope = leaf || name;
      const stage = scope.match(/^(stage|layer|level)[ _-]?(\d+)$/i);
      const conv = () =>
        E.slice(n.start, n.end + 1).some((e) =>
          /^_?conv(olution|[123]d)?(\.|$)/i.test(e.op),
        );
      if ((stage || n.parent?.showStages) && conv()) {
        const i =
          stage?.[2] ??
          n.parent.children
            .filter((v) => v.kind === "module" && v.len > 1)
            .indexOf(n) + 1;
        return data("阶段 " + i + " · 卷积", stack ? "stack" : "op");
      }
    }
    if (D.hf && /特征提取|输出投影/.test(name)) return data(name);
    if (
      n.kind === "module" &&
      n.len > 1 &&
      (c?.inferred ||
        stacks.length > 1 ||
        (!stack &&
          n.len < 100 &&
          !/attention|encoder|decoder|embed|preprocess|projection/.test(s)))
    ) {
      const ops = E.slice(n.start, n.end + 1).map((e) => e.op.toLowerCase());
      const convs = ops.filter((op) =>
        /^conv([123]d|olution)?$/.test(op),
      ).length;
      if (convs >= 2) {
        const repeated = stacks.length > 1;
        const what = repeated
          ? "多组卷积"
          : ops.some((op) => /pool/.test(op))
            ? "卷积与池化"
            : "卷积特征提取";
        return data(what, stack || repeated ? "stack" : "op");
      }
    }
    if (/sequential/.test(s)) return data("顺序模块");
    if (/(?:^|[. _])(?:mask|masks|masked_fill|masking)(?:$|[. _])|掩码/.test(s))
      return data(/placeholder/.test(s) ? "标记替换位置" : "构造掩码", "aux");
    if (/rotary|rope\b/.test(s)) return data("旋转位置编码", "aux");
    if (/positional|position_embed/.test(s)) return data("位置嵌入", "aux");
    if (/lm_head|language(model|_model)head|mlmhead/.test(s))
      return data("词表投影", "output");
    if (/classifier|classification_head/.test(leaf))
      return data("分类投影", "output");
    if (/(audio|speech).*?(encoder|features|tower)|音频特征提取/.test(s))
      return data("音频编码", stack ? "stack" : "op");
    if (/(vision|image|visual).*?(transformer|encoder|tower|model)/.test(s))
      return data("视觉编码", stack ? "stack" : "op");
    if (/text.*?(transformer|encoder|model)/.test(s) && stack)
      return data(
        /decoder/i.test(stack.name) ? "文本解码" : "文本编码",
        "stack",
      );
    if (/visual_projection|vision_proj/.test(s)) return data("视觉特征投影");
    if (/text_projection|text_proj/.test(s)) return data("文本特征投影");
    if (/patch.*embed/.test(s)) return data("图像分块嵌入");
    if (/embed_tokens|word_embeddings|token_embed/.test(s))
      return data("词元嵌入");
    if (/embed/.test(s)) return data("特征嵌入");
    if (/norm|归一化/.test(s))
      return data(
        /rms/.test(s) ? "RMS 归一化" : /layer/.test(s) ? "层归一化" : "归一化",
      );
    // A bare "value" or "key" is ambiguous outside attention.
    const attentionScope =
      /attention|attn/i.test(c?.attr || "") ||
      /attention|attn/i.test(n.parent?.name || "") ||
      (n.parent &&
        ["query", "key", "value"].every((part) =>
          n.parent.children.some(
            (v) => C[v.call]?.attr?.split(".").at(-1) === part,
          ),
        ));
    if (/^(q_proj|to_q|wq)$/.test(leaf) || (attentionScope && leaf === "query"))
      return data("查询投影 Q", "attention");
    if (/^(k_proj|to_k|wk)$/.test(leaf) || (attentionScope && leaf === "key"))
      return data("键投影 K", "attention");
    if (/^(v_proj|to_v|wv)$/.test(leaf) || (attentionScope && leaf === "value"))
      return data("值投影 V", "attention");
    if (
      c?.inferred &&
      /^(matmul|gemm)$/.test(op) &&
      E[n.start].weights?.length
    ) {
      if (n.len === 1) return data("线性投影");
      if (n.len === 2 && E[n.end].inputs.includes(E[n.start].keys[0])) {
        const activation = E[n.end].op.toLowerCase();
        if (activation === "relu") return data("投影与 ReLU");
        if (activation === "sigmoid") return data("投影与 Sigmoid");
        if (activation === "softmax") return data("投影与 Softmax", "output");
      }
    }
    if (/^(o_proj|out_proj|wo|proj_out)$/.test(leaf)) return data("输出投影");
    if (/^(gate_proj|up_proj|down_proj)$/.test(leaf))
      return data(
        { gate_proj: "门控投影", up_proj: "上行投影", down_proj: "下行投影" }[
          leaf
        ],
      );
    if (/attention|attn|注意力/.test(s))
      return data(
        /cross|encoder_attn/.test(s)
          ? "交叉注意力"
          : /self/.test(s)
            ? "自注意力"
            : "注意力",
        "attention",
      );
    if (/mlp|feed.?forward|ffn|前馈/.test(s)) return data("前馈网络");
    if (/encoder|编码器/.test(s))
      return data("特征编码", stack ? "stack" : "op");
    if (/decoder|解码器/.test(s))
      return data("序列解码", stack ? "stack" : "op");
    if (/conv[123]?d|convolution/.test(s)) return data("卷积提取");
    if (/preprocess/.test(s)) return data("输入预处理");
    if (/merge|fusion/.test(s)) return data("合并分支", "join");
    if (/linear/.test(s)) return data("线性投影");
    return data(label(actual), stack || stacks.length > 1 ? "stack" : "op");
  }
  function info(n) {
    if (!descriptions.has(n)) descriptions.set(n, classify(n));
    return descriptions.get(n);
  }
  // Keep scalar reads and mask filtering legible even when their tensor
  // result is consumed by Python and has no outbound tensor port.
  function controlLabel(n) {
    if (n.kind !== "op" || n.len !== 1) return;
    const e = E[n.start],
      c = e?.control,
      a = IR.assumptions?.[e?.assumption];
    const en = locale.en();
    if (c?.kind === "capacity")
      return [
        en ? "Capacity filter" : "容量过滤",
        (en ? "Kept " : "保留 ") +
          c.selected +
          " / " +
          c.total +
          " · " +
          (en ? "limit " : "上限 ") +
          c.limit,
      ];
    if (c?.kind === "mask")
      return [en ? "Dynamic mask" : "动态掩码", c.selected + " / " + c.total];
    if (c?.kind === "scalar")
      return [en ? "Scalar read" : "标量求值", String(c.value) + " · " + e.op];
    if (a?.kind === "predicate")
      return [en ? "Predicate" : "布尔分支", String(a.value)];
    if (a)
      return [
        a.kind === "argmax"
          ? "Argmax"
          : a.kind === "topk"
            ? "Top-K"
            : "Max · index",
        (en ? "Used " : "命中 ") +
          a.counts.filter((v) => v > 0).length +
          " / " +
          a.width,
      ];
  }
  function text(n) {
    if (technical) return original(n);
    const control = controlLabel(n);
    if (control) return control[0];
    if (noteOf(n)?.label) return label(n);
    const name = locale.t(info(n).title);
    if (
      n.kind !== "module" ||
      n.len <= 1 ||
      n.ordinal ||
      !n.parent ||
      n.parent.children.length > 32
    )
      return name;
    const peers = n.parent.children.filter(
      (c) =>
        c.kind === "module" && c.len > 1 && info(c).title === info(n).title,
    );
    if (peers.length < 2) return name;
    const scope = original(n);
    const unique =
      scope && peers.every((c) => c === n || original(c) !== scope);
    return (
      (unique && units(scope) <= 7 ? scope : String(peers.indexOf(n) + 1)) +
      " · " +
      name
    );
  }
  function original(n) {
    const v = n.consumer || n,
      c = C[v.call];
    if (n.kind === "input") return tname(E[n.start].keys[0]) || n.name;
    if (n.kind === "repeat") return n.children[0].name;
    if (n.kind === "range" && !n.consumer) return n.name;
    return c?.attr?.split(".").slice(-2).join(".") || v.name;
  }
  function evidence(n) {
    if (D.hf) return C[n?.call]?.algebra ? "等价计算示意" : "静态推断";
    if (D.blocked) return "部分追踪";
    if (D.forward) return "Meta 前向";
    if (D.engine?.startsWith("ONNX"))
      return runtime.live() ? "ONNX 推理" : "ONNX 图定义";
    return "运行记录";
  }
  function stackSketch(n) {
    const { stack: r, stacks } = info(n);
    if (stacks.length > 1 && !n.ordinal)
      return stacks
        .slice(0, 5)
        .map((v, i) => ({ v, s: "组 " + (i + 1) + " × " + v.children.length }));
    if (
      !r ||
      n.ordinal ||
      n.slice ||
      n.kind === "project" ||
      !r.children.length
    )
      return [];
    const firstBlock = r.children[0];
    const steps = firstBlock.children
      .filter((v) => v.kind !== "input")
      .map((v) => {
        let s = info(v).title;
        if (s.includes("归一化")) s = "归一化";
        if (s === "残差相加") s = "⊕";
        if (s === "线性投影") s = "线性";
        if (s === "前馈网络") s = "前馈";
        if (/activation/i.test(s)) s = s.replace(/activation/i, "");
        return { v, s };
      });
    if (steps.length < 2) return [];
    // A preview of direct child order, not an invented chain of edges.
    if (steps.length > 6) {
      const key = steps.filter((x) =>
        /注意力|前馈|专家路由|⊕|卷积|GELU|ReLU|SiLU/.test(x.s),
      );
      return key.length >= 2 ? key.slice(0, 5) : steps.slice(0, 3);
    }
    return steps;
  }
  function auxLink(l) {
    return l.keys.length && l.keys.every(auxiliary);
  }
  function terminal(n) {
    return (
      !frameById.has(n.id) &&
      !!D.results?.length &&
      !n.out?.length &&
      !resultKeys(n).length &&
      n.kind !== "input"
    );
  }
  function summaryShape(n) {
    const { a, b, outKey } = dimsOf(n);
    if (!outKey) return "";
    const count = info(n).stack?.children.length;
    const detail = briefShape(outKey);
    if (terminal(n)) return "无后续引用";
    if (n.kind === "input") return detail;
    if (n.kind === "repeat" || count) return detail;
    if (n.in?.length > 1 && (info(n).role === "join" || n.len === 1))
      return n.in.length + " 路汇合";
    if (n.out?.length > 1) return n.out.length + " 路分支";
    if (
      n.len === 1 &&
      E[n.start].inputs.length === 1 &&
      dims(a) !== dims(b) &&
      a.length &&
      b.length
    )
      return dims(a) + " → " + dims(b);
    return resultKeys(n).length ? detail : "";
  }
  function measure(n) {
    const m = info(n),
      r = m.stack;
    const card = summaries.get(n.id);
    const boundary = card?.boundary;
    const count =
      !n.ordinal && !n.slice && r && r.len >= n.len * 0.55 && r.children.length;
    const note = locale.t(
      technical ? m.title : n.spatial ? dimsOf(n).b.join("×") : original(n),
    );
    const repeatLabel =
      r === n
        ? "× " + count
        : locale.en()
          ? count + " blocks"
          : "内含 " + count + " 层";
    let badge =
      boundary === "输入"
        ? "输入"
        : boundary === "输出"
          ? "输出"
          : terminal(n)
            ? "支路"
            : count
              ? repeatLabel
              : "";
    if (n.kind === "input" && E[n.start].controlRead)
      badge = locale.en() ? "Control" : "控制";
    const sketch = !count && r ? [] : stackSketch(n);
    const compact = terminal(n) || n.kind === "input";
    const shapeText = summaryShape(n);
    const firstLine = text(n);
    const extra = shapeText && (badge || units(shapeText) > 9);
    const secondary = terminal(n)
      ? "无后续引用"
      : note !== firstLine
        ? note
        : extra
          ? shapeText
          : "";
    const returning = resultKeys(n);
    const detail =
      card?.passes?.length > 1
        ? card.passes.length + " 次调用 · " + briefShape(dimsOf(n).outKey)
        : boundary === "输出" && n.out.length
          ? "传出 " +
            briefShape(dimsOf(n).outKey) +
            " · 返回 " +
            returning.length +
            " 项"
          : boundary === "输出"
            ? briefShape(dimsOf(n).outKey) +
              (returning.length > 1 ? " 等 " + returning.length + " 项" : "")
            : extra && !badge
              ? shapeText
              : secondary;
    if (count && boundary === "输出") badge = repeatLabel;
    if (coverage.empty(n)) badge = locale.en() ? "Empty" : "空输入";
    if (D.blocked && n.end === D.blocked.event)
      badge = locale.en() ? "Stopped" : "停止点";
    const foot = sketch.length >= 2 ? sketch : [];
    let span = 0;
    for (const chip of foot) {
      const short = locale.en()
        ? { 自注意力: "Self-attn", 交叉注意力: "Cross-attn", 注意力: "Attn" }[
            chip.s
          ] || locale.t(chip.s)
        : chip.s;
      chip.s = fitText(short, chip.v.kind === "repeat" ? 11 : 6);
      chip.w = Math.max(25, Math.ceil(units(chip.s) * 12.5 + 14));
      span += chip.w + 6;
    }
    const multi = card?.passes?.length > 1 ? card.rows : [];
    const ctl = !technical && controlLabel(n);
    if (ctl)
      badge =
        E[n.start].assumption != null
          ? locale.en()
            ? "Assumed"
            : "假设"
          : locale.en()
            ? "Control"
            : "控制";
    n.design = {
      title: firstLine,
      detail: ctl ? ctl[1] : locale.t(detail || subtitle(n)),
      badge: locale.t(badge || (!extra ? shapeText : "")),
      foot,
      span: span - 6,
      role: terminal(n)
        ? "aux"
        : boundary === "输出" && !n.out.length
          ? "output"
          : m.role,
      multi,
    };
    if (D.hf?.analysis?.entry) {
      n.design.detail = subtitle(n);
      const ev = E[n.start],
        c = C[n.call];
      if (n.iteration)
        n.design.title =
          (locale.en() ? "Step " : "第 ") +
          n.iteration +
          (locale.en() ? "" : " 轮");
      if (c?.containers?.length > 1) n.design.title = c.name;
      if (n.len === 1 && ev.moduleType && /^\d+$/.test(ev.op))
        n.design.title = ev.moduleType + " · " + ev.op;
      if (n.len === 1 && ev.verification?.shapes?.length)
        n.design.detail = ev.verification.shapes
          .map((s) => s.join(" × "))
          .join(" / ");
      if (n.len === 1 && ev.verification && !ev.verification.shapes)
        n.design.badge = locale.en() ? "Static" : "仅静态";
      if (n.design.badge === "?") n.design.badge = "";
      if (n.len === 1 && E[n.start].alternatives) n.design.role = "join";
    }
    if (debugPanel.alert(n)) {
      n.design.badge = locale.en() ? "Check" : "异常";
      n.design.role = "aux";
    }
    if (D.hf?.inventory) {
      const m = moduleOf(n);
      if (m) {
        const t = m.tensors[0],
          s = t?.shape?.join("×") || "";
        n.design.detail = m.children.length
          ? m.children.length + (locale.en() ? " submodules" : " 个子模块")
          : s
            ? s + " · " + t.dtype
            : m.tensors.length + (locale.en() ? " tensors" : " 个张量");
        n.design.badge = "";
      }
    }
    const difference = tensorDiff.badge(n);
    if (difference) n.design.badge = difference;
    const cap = technical
      ? 332
      : compact
        ? locale.en()
          ? 242
          : 216
        : locale.en()
          ? 336
          : 292;
    n.w = Math.max(
      foot.length ? span + 25 : 0,
      multi.length ? 322 : 0,
      Math.min(
        cap,
        Math.max(
          compact ? 166 : 192,
          Math.ceil(
            units(firstLine) * 16 +
              (n.children.length ? 104 : 77) +
              (n.design.badge ? units(n.design.badge) * 12 + 19 : 0),
          ),
          Math.ceil(
            units(n.design.detail) * 12 + (n.children.length ? 102 : 72),
          ),
        ),
      ),
    );
    n.design.slim =
      (D.hf?.analysis?.entry ||
        IR.source === "runtime" ||
        (IR.source === "meta" && visible.length >= 7)) &&
      !isDetailed() &&
      (visible.length >= 7 || (IR.partial && visible.length >= 4)) &&
      !multi.length &&
      !technical &&
      layoutDir === "TB" &&
      $("view").clientHeight < 680;
    if (n.design.slim) n.design.foot = [];
    if (D.hf?.analysis?.entry && n.design.slim) {
      const c = callOf(n);
      if (c?.method === "if")
        n.design.title = c.name
          .replace(/^if (not )?/, "")
          .replace(/^self\./, "");
      if (c?.method?.startsWith("forward_")) n.design.title = c.method.slice(8);
      if (n.kind === "range" && n.design.title.includes("→"))
        n.design.badge = "";
      if (c?.guards?.length || (E[n.start].guards?.length && n.len === 1))
        n.design.badge = locale.en() ? "If" : "条件";
      n.w = Math.min(
        c?.containers?.length > 1 ? 290 : 230,
        Math.max(
          132,
          Math.ceil(
            units(n.design.title) * 15 +
              (n.children.length ? 103 : 73) +
              (n.design.badge ? 43 : 0),
          ),
        ),
      );
    }
    if (D.hf?.analysis?.entry) {
      const gap = D.hf.analysis.gaps?.find(
        (g) => g.event >= n.start && g.event <= n.end,
      );
      if (gap) {
        n.design.badge = locale.en() ? "Gap" : "缺口";
        n.design.role = "aux";
        if (n.len === 1)
          n.design.title =
            (locale.en() ? "Unknown · " : "未知值 · ") + gap.name;
        n.w = Math.max(n.w, 204);
      } else if (n.len === 1 && E[n.start].parameterKey) {
        n.design.badge = locale.en() ? "Param" : "参数";
        n.w = Math.max(n.w, 222);
      }
    }
    n.h = n.design.slim
      ? 38
      : (compact ? 54 : 60) + (foot.length ? 37 : 0) + multi.length * 26;
  }
  function box(n, start, active, open) {
    if (open) {
      const accent = active ? "#168269" : "#a8bbc8";
      // Keep the frame title in the widest gap between incoming wires.
      const gaps = [32, ...n.entries.sort((a, b) => a - b), n.w - 4];
      let x = 40,
        space = 0;
      for (let i = 1; i < gaps.length; i++) {
        const w = gaps[i] - gaps[i - 1] - 16;
        if (w > space) {
          space = w;
          x = gaps[i - 1] + 8;
        }
      }
      const heading =
        n.kind === "repeat"
          ? text(n) + " × " + n.children.length
          : n.ordinal || /^阶段 /.test(info(n).title)
            ? text(n)
            : label(n);
      return (
        start +
        '<rect width="' +
        n.w +
        '" height="' +
        n.h +
        '" rx="14" fill="' +
        (active ? "#e5f6f1" : "#ebf1f6") +
        '" fill-opacity=".52" stroke="' +
        accent +
        '" pointer-events="stroke"/><text x="' +
        x +
        '" y="20" font-size="13" font-weight="650" fill="#40566b">' +
        esc(fitText(locale.t(heading), Math.max(1, space / 13))) +
        "</text>" +
        toggler(n, 18, 15, true) +
        "</g>"
      );
    }
    const d = n.design,
      [baseInk, basePale, glyph] = tones[d.role],
      ink = tensorDiff.badge(n) ? "#af2840" : baseInk,
      pale = tensorDiff.badge(n) ? "#ffe2e7" : basePale,
      w = n.w;
    const y = d.slim ? 19 : n.h === 54 ? 27 : 30;
    const state = tensorDiff.state(n);
    let b =
      start +
      '<rect class="body" data-diff="' +
      state +
      '" rx="12" width="' +
      w +
      '" height="' +
      n.h +
      '" fill="' +
      (active ? "#edfaf6" : "#fff") +
      '" stroke="' +
      (active ? "#047a62" : d.foot.length ? "#b4a6da" : "#bdcfd9") +
      '" stroke-width="' +
      (active ? 2.5 : 1.2) +
      '"/>';
    b +=
      '<g transform="translate(12 ' +
      (y - 16) +
      ')"><rect width="32" height="32" rx="9" fill="' +
      pale +
      '"/><path transform="translate(5 5) scale(.91)" d="' +
      glyph +
      '" fill="none" stroke="' +
      ink +
      '" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/></g>';
    const right = w - (n.children.length ? 42 : 12);
    const bw = d.badge ? Math.ceil(units(d.badge) * 12 + 16) : 0;
    if (d.badge)
      b +=
        '<rect x="' +
        (right - bw) +
        '" y="' +
        (d.slim ? y - 10 : y - 18) +
        '" rx="6" width="' +
        bw +
        '" height="21" fill="' +
        pale +
        '"/><text x="' +
        (right - bw / 2) +
        '" y="' +
        (d.slim ? y + 5 : y - 3) +
        '" font-size="12" font-weight="650" fill="' +
        ink +
        '" text-anchor="middle">' +
        esc(d.badge) +
        "</text>";
    b +=
      '<text x="54" y="' +
      (d.slim ? y + 5 : y - 2) +
      '" font-size="15" font-weight="660" fill="#172f42">' +
      esc(fitText(d.title, (right - 56 - bw) / 15)) +
      '</text><text x="54" y="' +
      (y + 16) +
      '" fill="#556c7c" font-size="12" font-family="ui-monospace,monospace">' +
      (d.slim ? "" : esc(fitText(d.detail, (right - 53) / 12))) +
      "</text>";
    if (d.foot.length) {
      let x = (w - d.span) / 2;
      for (const { v, s, w: cw } of d.foot) {
        const [fg, bg] = tones[info(v).role];
        b +=
          '<g class="stageChip" data-reveal="' +
          v.id +
          '" transform="translate(' +
          x +
          ' 61)"><title>' +
          esc(
            (v.kind === "repeat" ? "定位重复组 · " : "定位首层 · ") +
              original(v),
          ) +
          '</title><rect rx="6" width="' +
          cw +
          '" height="25" fill="' +
          bg +
          '"/><text x="' +
          cw / 2 +
          '" y="17" text-anchor="middle" font-size="12.5" font-weight="600" fill="' +
          fg +
          '">' +
          esc(s) +
          "</text></g>";
        x += cw + 6;
      }
    }
    d.multi.forEach((v, i) => {
      const y = 60 + i * 26 + (d.foot.length ? 37 : 0);
      b +=
        '<g class="stageChip" data-repeat="' +
        v.id +
        '" transform="translate(12 ' +
        y +
        ')"><rect width="' +
        (w - 24) +
        '" height="23" fill="#edf4f7" rx="5"/><text x="10" y="16" font-size="12" fill="#23445a">' +
        esc(fitText(locale.t(label(v)), 19)) +
        "</text></g>";
    });
    if (state) b += tensorDiff.mark(n, state, y);
    if (n.children.length) b += toggler(n, w - 21, y, false);
    return b + "</g>";
  }
  function axis(n, a, b) {
    if (n.len !== 1) return "";
    const op = opName(n);
    if (
      /^(view|reshape|unsafe_view)$/.test(op) &&
      a.length === 3 &&
      b.length === 4 &&
      a[0] === b[0] &&
      a[1] === b[1] &&
      a[2] === b[2] * b[3]
    ) {
      const att = path(n).some((v) =>
        /attn|attention/i.test(v.name + " " + (C[v.call]?.attr || "")),
      );
      const prev = C[E[first(E[n.start].inputs[0])]?.call]?.attr || "";
      return (
        "把末轴的 " +
        a[2] +
        " 维拆为 " +
        (att && /q_proj|k_proj|v_proj|query|key|value/.test(prev)
          ? b[2] + " 个注意力头，每头 " + b[3] + " 维。"
          : b[2] + " × " + b[3] + " 两个维度。")
      );
    }
    if (op === "transpose" && a.length === b.length) {
      const diff = a.map((x, i) => (x === b[i] ? -1 : i)).filter((i) => i >= 0);
      if (
        diff.length === 2 &&
        a[diff[0]] === b[diff[1]] &&
        a[diff[1]] === b[diff[0]]
      )
        return (
          "交换第 " +
          (diff[0] + 1) +
          " 轴和第 " +
          (diff[1] + 1) +
          " 轴，张量元素数量不变。"
        );
    }
    return "";
  }
  function describeEnglish(n) {
    const { a, b, inKey, outKey } = dimsOf(n),
      m = info(n),
      label = locale.t(m.title);
    const src = n.in?.length || 0,
      dst = n.out?.length || 0,
      op = opName(n);
    const output = outKey ? " Output shape: " + dims(b) + "." : "";
    if (n.kind === "input") {
      const recipient =
        dst > 1
          ? dst + " visible nodes"
          : dst
            ? text(nodes.get(n.out[0].b))
            : "the model";
      return label + " (" + dims(b) + ") feeds " + recipient + ".";
    }
    if (n.slice) return "Expand this group to inspect individual calls.";
    const calls = summaries.get(n.id)?.passes?.length;
    if (calls > 1)
      return (
        "This branch contains " +
        calls +
        " calls. Select a call number to inspect it."
      );
    if (n.kind === "repeat") {
      const steps = uniq(
        stackSketch(n).map((c) =>
          c.s === "⊕" ? "residual add" : locale.t(c.s),
        ),
      );
      return (
        (m.hint === "次调用"
          ? "The same module runs " + n.children.length + " times."
          : n.children.length + " similar layers are grouped here.") +
        (steps.length
          ? " The first includes " + steps.join(", ") + "."
          : " Expand to inspect each one.")
      );
    }
    if (m.stacks.length > 1)
      return (
        "The repeated groups contain " +
        m.stacks.map((x) => x.children.length).join(", ") +
        " units respectively. Click a group to inspect it."
      );
    if (m.stack && !n.ordinal)
      return (
        label +
        " contains " +
        m.stack.children.length +
        " repeated units." +
        (outKey && dst && resultKeys(n).length
          ? " It passes " +
            dims(b) +
            " downstream and returns " +
            resultKeys(n).length +
            " tensor(s)."
          : output)
      );
    if (terminal(n))
      return "This result has no downstream tensor reference and is absent from the model outputs.";
    if (
      n.len === 1 &&
      /^(view|reshape|unsafe_view)$/.test(op) &&
      axis(n, a, b)
    ) {
      return (
        "Split the last dimension of " +
        a[2] +
        " into " +
        (axis(n, a, b).includes("注意力头")
          ? b[2] + " attention heads of width " + b[3]
          : b[2] + " × " + b[3]) +
        "."
      );
    }
    if (n.len === 1 && op === "transpose" && axis(n, a, b))
      return (
        "Transpose " +
        dims(a) +
        " to " +
        dims(b) +
        " without changing the element count."
      );
    if (n.consumer)
      return (
        "Reformat the tensor before " +
        label +
        ". Expand to inspect the preparation steps." +
        output
      );
    if (m.title === "按掩码融合") {
      const e = E[n.start],
        t = T.get(e.inputs.at(-1));
      if (e.inputs.length === 3 && T.get(e.inputs[1])?.dtype === "bool")
        return (
          "Write " +
          dims(t.shape) +
          " features at masked positions, preserving the " +
          dims(b) +
          " shape."
        );
      return (
        "Merge features into a sequence at the selected positions." + output
      );
    }
    if (m.title === "残差相加")
      return "Add both paths element by element. A bypass suggests a residual connection.";
    if (/嵌入/.test(m.title) && a.length === 2 && b.length === 3)
      return "Map each ID to a vector of width " + b[2] + "." + output;
    if (m.title === "词表投影" && b.length)
      return (
        "Project the last axis to " +
        b.at(-1) +
        " vocabulary scores per position." +
        output
      );
    if (m.title === "旋转位置编码")
      return "Compute position-dependent rotation coefficients for attention.";
    if (m.title === "标记替换位置")
      return "Mark positions to replace in the sequence." + output;
    if (m.title.includes("掩码"))
      return (
        "Build a mask to control which positions the next operations can use." +
        output
      );
    if (m.title === "归一化与点积")
      return (
        "Normalize the feature vectors, then compare them with a matrix product." +
        output
      );
    if (m.title.includes("归一化"))
      return "Rescale features along the specified dimensions." + output;
    if (/注意力$/.test(m.title))
      return (
        "Use query–key scores to weight and combine the value vectors." + output
      );
    if (/投影 [QKV]$/.test(m.title))
      return (
        {
          Q: "Queries are matched against keys.",
          K: "Keys are matched against queries.",
          V: "Values are combined using attention weights.",
        }[m.title.at(-1)] + output
      );
    if (m.title === "前馈网络")
      return "Apply a nonlinear transformation to the features." + output;
    if (m.title === "Softmax")
      return "Normalize scores along one axis to weights that sum to one.";
    if (m.title === "拼接张量")
      return (
        "Concatenate inputs along one axis" +
        (joinShape(n) ? " (" + joinShape(n) + ")" : "") +
        "." +
        output
      );
    if (src > 1)
      return src + " visible nodes provide tensors to " + label + "." + output;
    if (dst > 1)
      return (
        label +
        " sends tensors to " +
        dst +
        " visible nodes. Select an edge to follow a tensor."
      );
    if (inKey && outKey && dims(a) !== dims(b))
      return (
        label +
        " changes the main shape from " +
        dims(a) +
        " to " +
        dims(b) +
        "."
      );
    return (
      (n.children.length
        ? "Expand to inspect " + n.children.length + " steps."
        : "Run " + label + ".") + output
    );
  }
  function explain(n) {
    if (locale.en()) return describeEnglish(n);
    const m = info(n),
      { a, b, inKey, outKey } = dimsOf(n);
    const src = n.in?.length || 0,
      dst = n.out?.length || 0;
    const r = m.stack;
    const count = r?.children.length;
    const op = opName(n),
      name = m.title;
    if (n.kind === "input") {
      const next = n.out?.map((l) => text(nodes.get(l.b))) || [];
      const use =
        dst > 1
          ? "分给 " + dst + " 个可见节点"
          : next.length
            ? "传入" + next[0]
            : "进入模型";
      return (
        (name === "输入词元" && b.length === 2
          ? b[0] + " 组序列，每组 " + b[1] + " 个词元"
          : name + "的形状为 " + dims(b)) +
        "，" +
        use +
        "。"
      );
    }
    if (n.kind === "repeat" || n.slice) {
      const steps = stackSketch(n).map((x) => (x.s === "⊕" ? "残差相加" : x.s));
      return (
        (n.slice
          ? "此处折叠了一组连续调用。"
          : m.hint === "次调用"
            ? "同一模块共调用 " + count + " 次。"
            : "折叠了 " + count + " 层结构相似的计算。") +
        (steps.length
          ? "首层包含" + uniq(steps).join("、") + "。"
          : "展开后可按编号定位内部计算。")
      );
    }
    const calls = summaries.get(n.id)?.passes?.length;
    if (calls > 1)
      return (
        "此分支包含 " +
        calls +
        " 次模型调用。卡片列出首次调用的主要模块，选择调用编号可检查其他记录。"
      );
    if (m.stacks.length > 1)
      return (
        "包含 " +
        m.stacks.length +
        " 组重复结构，分别有 " +
        m.stacks.map((q) => q.children.length).join("、") +
        " 个单元。点组名可定位到相应结构。"
      );
    if (r && !n.ordinal)
      return (
        name +
        "包含 " +
        count +
        " 个重复单元。" +
        (outKey && dst && resultKeys(n).length
          ? "向下游传递 " +
            dims(b) +
            "，同时向模型返回 " +
            resultKeys(n).length +
            " 个张量。"
          : outKey
            ? "主要输出形状为 " + dims(b) + "。"
            : "")
      );
    const change = axis(n, a, b);
    if (change) return change;
    if (n.consumer)
      return (
        "先调整张量布局，再执行" +
        name +
        "。展开可检查前面的 " +
        (n.consumer.start - n.start) +
        " 个算子。" +
        (outKey ? "输出 " + dims(b) + "。" : "")
      );
    if (name === "按掩码融合") {
      const e = E[n.start],
        t = T.get(e.inputs.at(-1));
      if (e.inputs.length === 3 && T.get(e.inputs[1])?.dtype === "bool")
        return (
          "在布尔掩码选中的位置写入 " +
          dims(t.shape) +
          " 的特征，保留原张量形状 " +
          dims(b) +
          "。"
        );
      return "按指定位置将两路特征合并到同一序列。";
    }
    if (terminal(n))
      return "这条支路的结果没有后续张量引用，也不在模型返回值中。";
    if (name === "标记替换位置")
      return "标记序列中将被替换的位置，输出 " + dims(b) + " 的掩码。";
    if (name === "残差相加")
      return "两条路径在此逐元素相加。根据旁路连接识别为残差候选。";
    if (/嵌入/.test(name) && a.length === 2 && b.length === 3)
      return "把每个编号映射成 " + b[2] + " 维向量，得到 " + dims(b) + "。";
    if (name === "词表投影" && b.length)
      return "把末轴映射到 " + b.at(-1) + " 个词表分数，输出 " + dims(b) + "。";
    if (name === "旋转位置编码")
      return "生成与序列位置相关的旋转系数，供注意力计算使用。";
    if (name.includes("掩码"))
      return "生成或整理掩码，用于控制后续计算中哪些位置可见。";
    if (name.includes("归一化与点积"))
      return "先按向量长度归一化，再通过矩阵乘法比较两路特征。";
    if (name.includes("归一化") && !name.includes("权重"))
      return "按相应维度调整特征尺度，输出形状为 " + dims(b) + "。";
    if (/注意力$/.test(name))
      return "根据查询与键的相关性分配权重，用这些权重汇总值向量。";
    if (/投影 [QKV]$/.test(name))
      return (
        {
          Q: "产生查询向量，用于和键计算相关性。",
          K: "产生键向量，供查询匹配。",
          V: "产生值向量，供注意力加权汇总。",
        }[name.at(-1)] +
        "输出 " +
        dims(b) +
        "。"
      );
    if (name === "前馈网络")
      return "对特征进行非线性变换，主要输出为 " + dims(b) + "。";
    if (name === "Softmax") return "沿指定轴将分数转为总和为 1 的权重。";
    if (name === "拼接张量")
      return (
        "沿同一维度拼接输入" +
        (joinShape(n) ? "（" + joinShape(n) + "）" : "") +
        "，得到 " +
        dims(b) +
        "。"
      );
    if (n.len === 1 && /^(bmm|matmul|mm|addmm)$/.test(op))
      return "执行" + name + "，得到 " + dims(b) + "。";
    if (src > 1)
      return (
        src +
        " 个可见上游节点向" +
        name +
        "提供张量，主要输出为 " +
        dims(b) +
        "。"
      );
    if (dst > 1)
      return "结果分给 " + dst + " 个可见节点。点连线可追踪每个张量的去向。";
    if (inKey && outKey && dims(a) !== dims(b))
      return name + "的主要输入为 " + dims(a) + "，输出为 " + dims(b) + "。";
    return (
      (n.children.length
        ? "展开可查看 " + n.children.length + " 个直接步骤。"
        : "执行 " + original(n) + "。") +
      (outKey ? "主要输出为 " + dims(b) + "。" : "")
    );
  }
  function overview() {
    const ins = overviewNodes.filter((n) =>
      summaries.get(n.id)?.boundary.includes("入"),
    );
    const outs = overviewNodes.filter((n) =>
      summaries.get(n.id)?.boundary.includes("出"),
    );
    const route = overviewNodes.filter(
      (n) =>
        !ins.includes(n) &&
        !terminal(n) &&
        (info(n).role !== "aux" ||
          (n.out.length > 1 && !n.out.every(auxLink))) &&
        (info(n).stack ||
          summaries.get(n.id)?.passes.length > 1 ||
          info(n).role === "join" ||
          outs.includes(n) ||
          n.out.length > 1 ||
          n.in.length > 1 ||
          /嵌入|预处理/.test(info(n).title)),
    );
    const list =
      route.length >= 2 ? route : overviewNodes.filter((n) => !terminal(n));
    const focus =
      list.length <= 6 ? list : [...list.slice(0, 4), ...list.slice(-2)];
    const brief = (items) =>
      items.slice(0, 4).join("、") +
      (items.length > 4 ? "等 " + items.length + " 项" : "");
    // A short account of a witnessed join or shape change. Only
    // describe a transfer if the visible nodes share a real tensor.
    const primary = overviewNodes.filter(
      (n) => info(n).role !== "aux" && !terminal(n),
    );
    const join =
      primary.find(
        (n) => info(n).role === "join" && n.in.length >= 2 && n.in.length <= 4,
      ) ||
      primary.find(
        (n) =>
          n.in.length >= 2 &&
          n.in.length <= 4 &&
          n.in.filter((l) => !auxLink(l)).length >= 2,
      );
    const embed = primary.find(
      (n) => info(n).title === "词元嵌入" && dimsOf(n).b.length === 3,
    );
    const stackList = primary.filter(
      (n) => info(n).stack || info(n).stacks.length > 1,
    );
    const summary = [];
    const fork = overviewNodes.find(
      (n) => n.out.length >= 2 && n.out.length <= 4 && !n.out.every(auxLink),
    );
    if (join) {
      const sources = join.in.map((l) => text(nodes.get(l.a)));
      const target = join.out.length === 1 ? nodes.get(join.out[0].b) : null;
      summary.push(
        sources.join("、") +
          "在「" +
          text(join) +
          "」汇合" +
          (target ? "，结果传入「" + text(target) + "」" : "") +
          "。",
      );
    } else if (fork) {
      summary.push(
        "「" +
          text(fork) +
          "」将张量传给" +
          fork.out.map((l) => "「" + text(nodes.get(l.b)) + "」").join("、") +
          "。",
      );
    } else if (embed) {
      const { b } = dimsOf(embed);
      summary.push("每个词元映射为 " + b[2] + " 维向量。");
    } else if (ins.length)
      summary.push("从" + brief(ins.map((n) => text(n))) + "开始。");
    if (stackList.length && !join) {
      summary.push(
        brief(
          stackList.map((n) => {
            const { stack, stacks } = info(n);
            return (
              "「" +
              text(n) +
              "」" +
              (stack
                ? "包含 " + stack.children.length + " 个重复单元"
                : "包含 " +
                  stacks.map((v) => v.children.length).join("、") +
                  " 个单元组成的 " +
                  stacks.length +
                  " 组计算")
            );
          }),
        ) + "。",
      );
    }
    const output = outs.find((n) => info(n).title === "词表投影");
    if (output && results.size === 1 && dimsOf(output).b.length)
      summary.push(
        "输出每个位置的 " + dimsOf(output).b.at(-1) + " 个词表分数。",
      );
    else if (results.size > 1)
      summary.push("模型共返回 " + results.size + " 个张量。");
    else if (outs.length && !join)
      summary.push(
        "输出为" +
          brief(
            outs.map((n) => {
              const h = summaries.get(n.id),
                k = dimsOf(n).outKey;
              return h.outputName
                ? " " + h.outputName
                : "「" +
                    text(n) +
                    "」" +
                    (k ? "（" + briefShape(k) + "）" : "");
            }),
          ) +
          "。",
      );
    if (locale.en()) {
      summary.length = 0;
      if (join) {
        const dest = join.out.length === 1 ? nodes.get(join.out[0].b) : null;
        summary.push(
          join.in.map((l) => text(nodes.get(l.a))).join(", ") +
            " converge at " +
            text(join) +
            (dest ? ", then feed " + text(dest) : "") +
            ".",
        );
      } else if (fork)
        summary.push(
          text(fork) +
            " feeds " +
            fork.out.map((l) => text(nodes.get(l.b))).join(", ") +
            ".",
        );
      else if (embed)
        summary.push(
          "Each token maps to a vector of width " + dimsOf(embed).b[2] + ".",
        );
      else if (ins.length)
        summary.push(
          "Start with " + ins.slice(0, 4).map(text).join(", ") + ".",
        );
      if (!join)
        for (const n of stackList.slice(0, 3)) {
          const { stack, stacks } = info(n);
          summary.push(
            text(n) +
              (stack
                ? " contains " + stack.children.length + " repeated units."
                : " has groups of " +
                  stacks.map((v) => v.children.length).join(", ") +
                  " units."),
          );
        }
      if (output && results.size === 1 && dimsOf(output).b.length)
        summary.push(
          "Each position receives " +
            dimsOf(output).b.at(-1) +
            " vocabulary scores.",
        );
      else if (results.size > 1)
        summary.push("The model returns " + results.size + " tensors.");
      else if (outs.length && !join)
        summary.push(
          "Output: " +
            outs
              .slice(0, 4)
              .map((n) => summaries.get(n.id).outputName || text(n))
              .join(", ") +
            ".",
        );
    }
    const sentence = summary.join(locale.en() ? " " : "");
    return (
      '<section class="readRoute"><h3>沿图阅读 <span>' +
      esc(evidence()) +
      "</span></h3><p>" +
      esc(sentence || "点击关键步骤，沿连线查看输入和输出。") +
      "</p>" +
      focus
        .map((n) => {
          const { outKey } = dimsOf(n);
          const r = info(n).stack,
            count =
              r && r.len >= n.len * 0.55
                ? r === n
                  ? " × " + r.children.length
                  : locale.en()
                    ? " · " + r.children.length + " blocks"
                    : " · " + r.children.length + " 层"
                : "";
          return (
            '<button data-select="' +
            n.id +
            '" style="--tone:' +
            tones[info(n).role][0] +
            '"><i></i><strong>' +
            esc(text(n) + count) +
            "</strong><code>" +
            esc(outKey ? briefShape(outKey) : "") +
            "</code></button>"
          );
        })
        .join("") +
      '<div class="guideNote">' +
      (overviewNodes.some((n) => n.design?.foot?.length)
        ? "点击色块定位层内计算，⊕ 表示残差候选。"
        : "") +
      "虚线表示掩码、位置等辅助输入。语义标题为自动识别，点击节点可核对记录。</div></section>"
    );
  }
  function inspector(n, link) {
    const why =
      link && locale.en()
        ? text(nodes.get(link.a)) +
          " → " +
          text(nodes.get(link.b)) +
          " · " +
          link.keys.length +
          (link.keys.length > 1 ? " tensors" : " tensor")
        : link
          ? "从" +
            text(nodes.get(link.a)) +
            "传给" +
            text(nodes.get(link.b)) +
            "。" +
            (link.keys.length > 1
              ? "两者间记录了 " + link.keys.length + " 个张量。"
              : "")
          : explain(n);
    return (
      '<div class="purpose"><b>' +
      esc(evidence(n)) +
      "</b> · " +
      esc(why) +
      "</div>"
    );
  }
  function switchNames() {
    technical = !technical;
    $("names").setAttribute("aria-pressed", String(technical));
    $("names").textContent = technical ? "显示语义" : "显示原名";
    if (!D) return;
    stop();
    layout();
    draw();
    inspect();
    timeline();
    if (coverage.highlighted) frame(coverage.highlighted, true);
    else if (!isDetailed()) frame(null);
    else center(selected);
  }
  return {
    init,
    signature,
    fold,
    info,
    original,
    text,
    dimsOf,
    auxLink,
    measure,
    box,
    explain,
    overview,
    inspector,
    switchNames,
    evidence,
  };
})();
