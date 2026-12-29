// Structure is a projection over the recorded graph. Never append to events,
// calls, the tensor index, or the playback queue, even at the observation cut.
const coverage = (() => {
  const tr = (zh, en) => (locale.en() ? en : zh);
  let enabled = false,
    active = false,
    focus = null,
    missing = [],
    blocks = [],
    arcs = [],
    lookup = new Map();
  let seen,
    returned,
    reached,
    ref,
    edges,
    expanded = new Set(),
    index,
    hidden;
  const serial = new Set(),
    pivot = new Map();
  const emptyKey = (k) => T.get(k)?.shape?.includes(0) === true;
  const emptyLink = (l) => l.keys.length > 0 && l.keys.every(emptyKey);
  function empty(n) {
    if (!n || n.ghost || !E?.length || n === root) return false;
    if (n.call != null && C[n.call]?.emptyInput) return true;
    if (n.call != null && C[n.call]?.firstInputShape) return false;
    if (n.len === 1) {
      const e = E[n.start];
      return (
        !!e?.outputs?.length && e.outputs.every((t) => t.shape.includes(0))
      );
    }
    return false;
  }
  function emptyLabel() {
    return tr(
      "本次调用含零元素张量。保留调用记录，播放时不点亮空路径。",
      "Zero elements. The call is recorded but the empty path is not animated.",
    );
  }
  function reason() {
    return D.blocked.reason === "operator"
      ? tr(
          "算子执行失败。已保留此前的计算和注册结构。",
          "The operation failed. Earlier events and registered modules are preserved.",
        )
      : tr(
          "下一步依赖实际数值，未记录后续分支或模型输出。",
          "The next step needs concrete values. No later branch or model output was recorded.",
        );
  }
  function controls() {
    const [w, h] = dims();
    const small =
      active &&
      (focus || (selected !== root && isDetailed())) &&
      Math.min((w - 36) / W, (h - 54) / H) < 0.63;
    $("home").textContent = small
      ? tr("适配当前层", "Fit layer")
      : tr("适配全图", "Fit graph");
    $("home").title = small
      ? tr("保留父层与相邻区域，适配当前层", "Fit layer and nearby context")
      : tr("适配所有已展开的节点", "Fit all expanded nodes");
    $("fullExtent").hidden = !small;
    $("fullExtent").textContent = tr("全部节点", "All nodes");
    $("fullExtent").onclick = () => {
      stop();
      frame(null);
    };
  }
  function fit() {
    controls();
    if ($("fullExtent").hidden) return false;
    const g = index.get(focus) || selected;
    // Keep nearby ports and the parent title legible. All nodes remain
    // in the same SVG and the full extent stays available explicitly.
    frame({ ...g, w: g.w + 100, h: g.h + 148 }, true);
    return true;
  }
  const blocked = (n) =>
    D.blocked && n.start <= D.blocked.event && D.blocked.event <= n.end;
  const state = (m) =>
    seen.has(m) || returned.has(m)
      ? "observed"
      : reached.has(m)
        ? "container"
        : ref.has(m.id)
          ? "inferred"
          : "unknown";
  const labels = () => ({
    observed: IR.simulated
      ? tr("条件模拟", "Simulated")
      : tr("已执行", "Observed"),
    inferred: tr("静态推断", "Inferred"),
    unknown: tr("未验证", "Unverified"),
    cut: tr("停止点", "Stopped"),
    container: tr("容器", "Container"),
  });
  const badge = (s) => '<span class="cov ' + s + '">' + labels()[s] + "</span>";
  function bind() {
    focus = null;
    expanded.clear();
    serial.clear();
    pivot.clear();
    blocks = [];
    arcs = [];
    missing = [];
    lookup.clear();
    const ms = architecture.mods;
    enabled = !!(
      (D.forward || D.structureFlow) &&
      architecture.roots.length &&
      ms.length &&
      !D.hf
    );
    active = enabled;
    if (enabled) {
      const objects = (ids) => new Set(Array.from(ids, (id) => ms[id]));
      seen = objects(IR.seen);
      returned = objects(IR.returned);
      reached = objects(IR.reached);
      ref = new Set(IR.ref);
      edges = IR.inferred.filter(
        (e) => !["localOnly", "inactive"].includes(IR.staticBasis(...e)),
      );
      const pairs = new Set(edges.map(([a, b]) => a + "_" + b));
      for (const m of ms) {
        const a = m.children;
        if (
          a.length > 1 &&
          a.every(
            (v, i) =>
              /^\d+$/.test(v.name) &&
              (!i || pairs.has(a[i - 1].id + "_" + v.id)),
          )
        ) {
          serial.add(m.id);
          ref.add(m.id);
        }
      }
      for (const m of ms)
        if (!reached.has(m) && (!m.up || reached.has(m.up))) missing.push(m);
      for (const m of missing) {
        const pending = [m];
        while (pending.length) {
          let x = pending.pop();
          lookup.set(x, m);
          pending.push(...x.children);
        }
      }
    }
    skeleton();
    chrome();
  }
  // A navigation index of registered stages. It is built independently
  // from the event prefix and never introduces a data dependency.
  let stages = [],
    stageOf = new Map();
  let stageTargets = [];
  function skeleton() {
    stageTargets = [];
    stageOf.clear();
    stages = [];
    const roots = architecture.roots;
    if (!enabled || roots.length !== 1) return;
    const main = roots[0];
    let list = main.children.slice();
    // Open dominant wrappers while preserving their sibling output heads.
    for (let depth = 0; depth < 4; depth++) {
      const scores = list.map((m) => m.total || m.children.length);
      const i = scores.indexOf(Math.max(...scores)),
        major = list[i];
      if (
        !major ||
        !major.children.length ||
        major.children.every((c) => /^\d+$/.test(c.name)) ||
        major.children.length + list.length > 9
      )
        break;
      if (
        list.length > 1 &&
        scores[i] < scores.reduce((s, n) => s + n, 0) * 0.82
      )
        break;
      list.splice(i, 1, ...major.children);
    }
    for (const m of list) {
      const prev = stages.at(-1);
      if (
        prev &&
        /^\d+$/.test(m.name) &&
        prev.at(-1).up === m.up &&
        Number(m.name) === Number(prev.at(-1).name) + 1
      )
        prev.push(m);
      else stages.push([m]);
    }
    for (const [i, group] of stages.entries()) {
      // Passive containers can be nested (ModuleList of ModuleLists).
      // Resolve once, preferring the interrupted call, then the earliest
      // observed descendant, then a registered-only module.
      const stack = [...group].reverse();
      const end = D.blocked?.event ?? (D.failure ? E.length - 1 : -1);
      let stopped, first, pending;

      while (stack.length) {
        const m = stack.pop();
        stageOf.set(m.id, i);
        if (!stopped && m.instances.some((a) => a.start <= end && a.end >= end))
          stopped = m;
        if (!first && m.instances.length) first = m;
        if (!pending && lookup.has(m)) pending = m;
        for (let j = m.children.length - 1; j >= 0; j--)
          stack.push(m.children[j]);
      }
      stageTargets.push(stopped || first || pending || group[0]);
    }
  }
  function stageBar() {
    const nav = $("stages");
    nav.hidden = !active || !stages.length;
    if (nav.hidden) {
      nav.innerHTML = "";
      return;
    }
    nav.setAttribute("aria-label", tr("注册结构导航", "Registered stages"));
    const current = new Set();
    const add = (n) => {
      for (let a = n; a; a = a.parent) {
        const m = moduleOf(a);
        if (m && stageOf.has(m.id)) {
          current.add(stageOf.get(m.id));
          break;
        }
      }
    };
    if (wave) {
      for (const id of wave) add(nodes.get(id));
    } else if (index?.get(focus))
      current.add(stageOf.get(index.get(focus).m.id));
    else if (selected && selected !== root) add(selected);
    const cut = D.blocked ? leaves[D.blocked.event] : null;
    let cutStage;
    for (let a = cut; a; a = a.parent) {
      const m = moduleOf(a);
      if (m && stageOf.has(m.id)) {
        cutStage = stageOf.get(m.id);
        break;
      }
    }
    nav.innerHTML = stages
      .map((group, i) => {
        const m = group[0],
          n =
            group.length > 1
              ? group.length
              : m.children.length > 1 &&
                  m.children.every((c) => /^\d+$/.test(c.name))
                ? m.children.length
                : 0;
        const name = group.length > 1 ? m.type : caption(m);
        const target = stageTargets[i];
        const status =
          i === cutStage
            ? "cut"
            : group.some((c) => reached.has(c))
              ? "observed"
              : group.some((c) => ref.has(c.id))
                ? "inferred"
                : "unknown";
        return (
          '<button data-mid="' +
          target.id +
          '" data-stage="' +
          i +
          '" data-evidence="' +
          status +
          '" aria-pressed="' +
          current.has(i) +
          '" title="' +
          esc((m.path || m.type) + " · " + labels()[status]) +
          '"><i></i><span>' +
          esc(name) +
          "</span>" +
          (n ? "<b>×" + n + "</b>" : "") +
          "</button>"
        );
      })
      .join("");
    const target = nav.querySelector('[aria-pressed="true"]');
    if (target)
      nav.scrollLeft =
        target.offsetLeft - (nav.clientWidth - target.offsetWidth) / 2;
  }
  function chrome() {
    const el = $("coverage");
    el.hidden = !enabled;
    stageBar();
    if (!enabled) return;
    if (D.registrationOnly) {
      el.innerHTML =
        badge("inferred") +
        badge("unknown") +
        "<b>" +
        tr("未开始执行", "Not executed") +
        "</b>";
      return;
    }
    el.innerHTML =
      badge("observed") +
      (active ? badge("inferred") + badge("unknown") : "") +
      (D.blocked
        ? "<button data-cut>" +
          badge("cut") +
          " #" +
          D.blocked.event +
          "</button>"
        : "") +
      '<button data-context aria-pressed="' +
      active +
      '">' +
      (active
        ? tr("只看执行路径", "Trace only")
        : tr("显示完整结构", "Full structure")) +
      "</button>";
  }
  function marker(m) {
    if (!active) return "";
    const s = m.instances.some((c) => blocked(c)) ? "cut" : state(m);
    return '<i class="covDot ' + s + '" title="' + labels()[s] + '"></i>';
  }
  function summary() {
    if (!enabled || (!missing.length && !D.blocked)) return "";
    const n = seen.size + [...returned].filter((m) => !seen.has(m)).length;
    const short = missing.filter(
      (m, i) => !/^\d+$/.test(m.name) || missing[i - 1]?.up !== m.up,
    );
    return (
      '<section class="coverageSummary"><h3>' +
      tr("执行与结构", "Trace coverage") +
      "</h3><b>" +
      n +
      " / " +
      architecture.mods.length +
      "</b> " +
      tr("个注册模块有调用证据", "registered modules with call evidence") +
      "<p>" +
      tr(
        "青色标记表示捕获到调用。紫色虚线表示源码推断的可能路径，灰色模块仅确认已注册。未连线的模块仍可能存在依赖。",
        "Teal marks recorded calls. Dashed purple arrows are possible paths from source. Gray modules are registration only. Missing connections do not imply independence.",
      ) +
      "</p>" +
      (active && missing.length
        ? '<div class="missing">' +
          short
            .slice(0, 6)
            .map(
              (m) =>
                '<button data-context-mid="' +
                m.id +
                '">' +
                badge(state(m)) +
                esc(m.path || m.type) +
                "</button>",
            )
            .join("") +
          "</div>"
        : "") +
      "</section>"
    );
  }
  function call(m) {
    const forward = m.instances.filter((c) => c.method === "forward");
    const only =
      forward.length === 1
        ? forward[0]
        : m.instances.length === 1
          ? m.instances[0]
          : null;
    let n = only ? callNodes.get(only.id) : null;
    // Delegation to a private method on the very same object is not a
    // second registered boundary. Anchor the overlay at the inner call.
    while (
      n?.children.length === 1 &&
      moduleOf(n.children[0]) === m &&
      n.start === n.children[0].start &&
      n.end === n.children[0].end
    )
      n = n.children[0];
    return n;
  }
  function origin(m) {
    for (let a = m.up; a; a = a.up) {
      if (!a.instances.length) continue;
      let n = call(a);
      if (n) return n;
      // Reused objects cannot be attributed to an arbitrary invocation.
      if (a.instances.length > 1) continue;
    }
    return root;
  }
  function caption(m) {
    if ($("names").getAttribute("aria-pressed") === "true")
      return m.name || m.type;
    const key = m.name.toLowerCase();
    const dict = {
      embed_tokens: tr("词元嵌入", "Token embedding"),
      embeddings: tr("嵌入", "Embeddings"),
      layers: tr("网络层", "Layers"),
      block: tr("计算块", "Blocks"),
      feature_extractor: tr("特征提取", "Feature extractor"),
      feature_projection: tr("特征投影", "Projection"),
      patch_embeddings: tr("图块嵌入", "Patch embedding"),
      rotary_emb: tr("旋转位置编码", "Rotary embedding"),
      layer_norm: tr("归一化", "Layer norm"),
      decode_head: tr("解码头", "Decode head"),
      lm_head: tr("词表投影", "Vocabulary projection"),
      decoder: tr("解码器", "Decoder"),
      encoder: tr("编码器", "Encoder"),
      classifier: tr("分类投影", "Classifier"),
      norm: tr("归一化", "Normalization"),
      final_layer_norm: tr("末端归一化", "Final normalization"),
      experts: tr("候选专家", "Candidate experts"),
    };
    if (Object.hasOwn(dict, key)) return dict[key];
    if (/^\d+$/.test(key)) return m.name + " · " + m.type;
    return m.name || m.type;
  }
  function label(g) {
    const m = g.members[0],
      last = g.members.at(-1);
    if (g.members.length === 1 && serial.has(m.id))
      return caption(m) + " × " + m.children.length;
    return g.members.length === 1
      ? caption(m)
      : (m.up?.name || m.type) +
          " " +
          m.name +
          " – " +
          last.name +
          "  × " +
          g.members.length;
  }
  function prepare(top) {
    chrome();
    blocks = [];
    arcs = [];
    index = new Map();
    hidden = new Map();
    if (!active) return;
    const ms = architecture.mods,
      owners = new Map(),
      byParent = new Map();
    function group(p, list) {
      for (let i = 0; i < list.length;) {
        const m = list[i],
          arr = [m];
        i++;
        if (/^\d+$/.test(m.name))
          while (
            i < list.length &&
            list[i].up === m.up &&
            /^\d+$/.test(list[i].name) &&
            +list[i].name === +arr.at(-1).name + 1 &&
            state(list[i]) === state(m)
          )
            arr.push(list[i++]);
        if (arr.length < 4) {
          for (const a of arr) put(p, [a]);
        } else put(p, arr);
      }
    }
    function put(p, members) {
      const m = members[0],
        many = members.length > 1;
      const key = many ? "r" + m.id + "_" + members.at(-1).id : "m" + m.id;
      const expandable = !!(many || m.children.length);
      const g = {
        ghost: true,
        id: key,
        container: p,
        members,
        m,
        parts: [],
        links: new Map(),
        entries: [],
        w: 222,
        h: 57,
        expandable,
        open: expandable && expanded.has(key),
        status: state(m),
      };
      blocks.push(g);
      p.parts.push(g);
      index.set(key, g);
      for (const x of members) owners.set(x, g);
      if (g.open) {
        if (many && pivot.has(key) && members.length > 3) {
          const i = members.findIndex((c) => c.id === pivot.get(key));
          if (i >= 0) {
            if (i) put(g, members.slice(0, i));
            put(g, [members[i]]);
            if (i + 1 < members.length) put(g, members.slice(i + 1));
            return;
          }
        }
        if (many) {
          const step = members.length > 8 ? Math.ceil(members.length / 5) : 1;
          for (let i = 0; i < members.length; i += step)
            put(g, members.slice(i, i + step));
        } else if (
          m.children.length <= 8 &&
          m.children.every((c) => /^\d+$/.test(c.name))
        ) {
          for (const c of m.children) put(g, [c]);
        } else group(g, m.children);
      }
    }
    for (const m of missing) {
      const n = origin(m);
      let p = n;
      if (n !== root && !frameById.has(n.id)) {
        const fold = nodes.get(ownerAt[n.start]);
        const tail = IR.partial && (D.blocked?.event ?? E.length - 1);
        const boundary =
          Number.isInteger(tail) &&
          fold?.start <= tail &&
          fold?.end >= tail &&
          n.start <= tail &&
          n.end >= tail;
        const structural =
          stages[stageOf.get(m.id)]?.includes(m) ||
          (serial.has(m.up?.id) && m.up.children.length >= 3) ||
          (m.up === moduleOf(fold) && m.children.length > 0);
        if (!boundary || !structural || fold.through) {
          if (!hidden.has(fold)) hidden.set(fold, []);
          hidden.get(fold).push(m);
          continue;
        }
        // Keep the unobserved alternatives at the stopping boundary visible.
        p = fold.container || top;
      }
      if (p === root) p = top;
      if (!byParent.has(p)) byParent.set(p, []);
      byParent.get(p).push(m);
    }
    for (const [p, arr] of byParent) group(p, arr);
    function representative(m) {
      if (owners.has(m)) return owners.get(m);
      // A verified cross-boundary dependency retains its real registered
      // endpoints even when its passive container is folded.
      for (let a = m.up; a; a = a.up) {
        if (owners.has(a) && !owners.get(a).open) return owners.get(a);
        if (a.instances.length) break;
      }
      const n = call(m);
      if (n && nodes.has(n.id)) return n;
      // Folded endpoints keep their registered IDs on the arrow.
      return n && n.start >= 0 ? nodes.get(ownerAt[n.start]) || null : null;
    }
    for (const [a, b, line] of edges) {
      const basis = IR.staticBasis(a, b, line);

      let from = representative(ms[a]),
        to = representative(ms[b]);
      // Project an expanded run to its common outer frame. Edges inside
      // that frame still use its immediate children as their endpoints.
      const lineage = (node) => {
        const arr = [];
        while (node) {
          arr.unshift(node);
          if (!node.container?.ghost) break;
          node = node.container;
        }
        return arr;
      };
      const p1 = lineage(from),
        p2 = lineage(to);
      let depth = 0;
      while (p1[depth] && p1[depth] === p2[depth]) depth++;
      from = p1[depth];
      to = p2[depth];
      // Only siblings at the current scale. Never draw through a collapsed
      // module, across calls, or backwards from a guess into the trace.
      if (
        !from ||
        !to?.ghost ||
        from === to ||
        (from.container || top) !== to.container
      )
        continue;
      const contains = (card, m) => {
        for (let v = m; v; v = v.up) if (card.members.includes(v)) return true;
        return false;
      };
      if ((from.ghost && !contains(from, ms[a])) || !contains(to, ms[b]))
        continue;
      if (
        from.ghost &&
        from.members.length > 1 &&
        from.members.includes(ms[a]) &&
        from.members.at(-1) !== ms[a]
      )
        continue;
      if (
        to.members.length > 1 &&
        to.members.includes(ms[b]) &&
        to.members[0] !== ms[b]
      )
        continue;
      const p = to.container,
        key = from.id + "_" + to.id;
      if (p.links.has(key) || p.links.has(to.id + "_" + from.id)) continue;
      const r = {
        ghost: true,
        from,
        to,
        line,
        a,
        b,
        edges: [],
        keys: [],
        text:
          basis === "conditional"
            ? tr("条件", "guarded")
            : tr("推断", "inferred"),
      };
      p.links.set(key, r);
      arcs.push(r);
    }
  }
  // Unconnected branches share a tray inside their actual parent. Their
  // registration order never becomes a chain of tensor edges.
  function tray(n) {
    const linked = new Set();
    for (const r of n.links.values()) {
      linked.add(r.from);
      linked.add(r.to);
    }
    return n.parts.filter((v) => v.ghost && !linked.has(v));
  }
  function grid(n, cards, head) {
    if (!cards.length) return;
    const anchor = n.parts.find(
      (c) => !c.ghost && (blocked(c) || (D.failure && c.end === E.length - 1)),
    );
    if (
      anchor &&
      cards.length <= 3 &&
      n.w > 0 &&
      n.w < 900 &&
      !cards.some((c) => c.open)
    ) {
      const height = cards.length * 67;
      let y = Math.max(
        head + 5,
        Math.min(n.h - height - 5, anchor.dy - height / 2),
      );
      for (const c of cards) {
        c.dx = n.w + c.w / 2 + 6;
        c.dy = y + c.h / 2;
        y += 67;
      }
      n.h = Math.max(n.h, y + 5);
      n.w += Math.max(...cards.map((c) => c.w)) + 22;
      return;
    }
    const gap = 10,
      cols = Math.min(3, Math.ceil(Math.sqrt(cards.length)));
    let y = Math.max(n.h, head) + (n.h > head ? 14 : 6);
    for (let i = 0; i < cards.length; i += cols) {
      const row = cards.slice(i, i + cols);
      let x = 14,
        h = 0;
      for (const c of row) {
        c.dx = x + c.w / 2;
        c.dy = y + c.h / 2;
        x += c.w + gap;
        h = Math.max(h, c.h);
      }
      n.w = Math.max(n.w, x - gap + 14);
      y += h + gap;
    }
    n.h = y + 4;
  }
  const tones = {
    inferred: ["#7354bd", "#f4f0ff"],
    unknown: ["#66748a", "#f4f6f9"],
    observed: ["#007568", "#e0f6f1"],
    cut: ["#b34b14", "#fff0dd"],
  };
  function render() {
    const start =
      '<defs><marker id="candidateArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path fill="#7956c4" d="M0,0 10,5 0,10Z"/></marker></defs>';
    return (
      start +
      blocks
        .map((g) => {
          const [ink, bg] = tones[g.status],
            w = g.w,
            h = g.h,
            open = g.open,
            chosen = g === index.get(focus);
          const name = label(g);
          return (
            '<g class="structureCard' +
            (open ? " expanded" : "") +
            (chosen ? " picked" : "") +
            '" data-structure="' +
            g.id +
            '" data-evidence="' +
            g.status +
            '" transform="translate(' +
            (g.x - w / 2) +
            " " +
            (g.y - h / 2) +
            ')"><title>' +
            esc(g.m.path + " · " + g.m.type + " · " + labels()[g.status]) +
            "</title>" +
            '<rect rx="10" width="' +
            w +
            '" height="' +
            h +
            '" fill="' +
            bg +
            '" fill-opacity="' +
            (open ? 0.55 : 1) +
            '" stroke="' +
            (chosen ? ink : g.status === "inferred" ? "#c5b9e4" : "#c9d4df") +
            '" stroke-width="' +
            (chosen ? 2 : 1.15) +
            '" vector-effect="non-scaling-stroke"/>' +
            (open
              ? '<path d="M1 27H' +
                (w - 1) +
                '" stroke="' +
                ink +
                '" opacity=".16"/>'
              : "") +
            '<circle cx="11" cy="' +
            (open ? 14 : 18) +
            '" r="3" fill="' +
            ink +
            '"/>' +
            '<text x="20" y="' +
            (open ? 19 : 23) +
            '" font-size="14" font-weight="650" fill="#263a53">' +
            esc(fitText(name, (w - 61) / 14)) +
            "</text>" +
            (!open
              ? '<text x="14" y="43" font-size="12" fill="' +
                ink +
                '">' +
                esc(
                  fitText(
                    labels()[g.status] +
                      " · " +
                      (g.members.length > 1
                        ? g.m.type
                        : serial.has(g.m.id)
                          ? tr("顺序传递", "Sequential flow")
                          : g.m.children.length
                            ? g.m.children.length + tr(" 个子模块", " children")
                            : g.m.type),
                    15,
                  ),
                ) +
                "</text>"
              : "") +
            (g.expandable
              ? '<g data-expand-static="' +
                g.id +
                '" transform="translate(' +
                (w - 31) +
                " " +
                (open ? 4 : 9) +
                ')"><rect rx="6" width="23" height="22" fill="#fff" stroke="' +
                ink +
                '"/><path stroke="' +
                ink +
                '" stroke-width="1.7" d="M6 11H17' +
                (open ? "" : " M11.5 5.5V16.5") +
                '"/></g>'
              : "") +
            "</g>"
          );
        })
        .join("") +
      arcs
        .map(
          (r) =>
            '<g class="possible" data-possible="' +
            r.to.id +
            '"><title>' +
            esc(
              architecture.mods[r.a].path +
                " → " +
                architecture.mods[r.b].path +
                " · forward L" +
                r.line,
            ) +
            '</title><path d="' +
            pathLine(r.points) +
            '" stroke-width="2" stroke-dasharray="6 4" fill="none" stroke="#7956c4" marker-end="url(#candidateArrow)"/><rect x="' +
            (r.x - 32) +
            '" y="' +
            (r.y - 9) +
            '" rx="5" width="64" height="18" fill="#f1ecff"/><text x="' +
            r.x +
            '" y="' +
            (r.y + 4) +
            '" text-anchor="middle" font-size="12" fill="#6946b4">' +
            r.text +
            "</text></g>",
        )
        .join("")
    );
  }
  function decorate(n, svg, open) {
    if (!active) return svg;
    const s = blocked(n) ? "cut" : empty(n) ? "unknown" : "observed",
      [ink, bg] = tones[s];
    let code = "";
    if (!open) {
      const count = hidden.get(n)?.length || 0;
      const tag = count ? "+" + count : "";
      code =
        '<rect pointer-events="none" x="1" y="10" width="4" height="' +
        (n.h - 20) +
        '" rx="2" fill="' +
        ink +
        '"/>';
      if (tag)
        code +=
          '<g transform="translate(' +
          (n.w - 60) +
          ' -9)"><rect width="53" height="18" rx="7" stroke="' +
          ink +
          '" fill="' +
          bg +
          '"/><text x="26" y="13" font-size="11" text-anchor="middle" fill="' +
          ink +
          '">' +
          tag +
          "</text></g>";
    }
    return (
      svg
        .replace("data-node=", 'data-evidence="' + s + '" data-node=')
        .slice(0, -4) +
      code +
      "</g>"
    );
  }
  function details(m) {
    const rows = edges.filter(([a, b]) => a === m.id || b === m.id);
    const items = rows
      .slice(0, 12)
      .map(
        ([a, b, line]) =>
          "<p><code>" +
          esc(architecture.mods[a].path + " → " + architecture.mods[b].path) +
          "</code><br>forward · L" +
          line +
          "</p>",
      )
      .join("");
    return (
      "<section>" +
      badge(state(m)) +
      "<h2>" +
      esc(caption(m)) +
      "</h2><code>" +
      esc(m.path) +
      "</code><p>" +
      esc(m.type) +
      "</p><p>" +
      tr(
        "本次没有捕获此模块的独立执行。注册信息和可能路径不提供实际张量、分支命中或输出。",
        "No independent execution captured. Registration and possible paths supply no measured tensors, selected branches or outputs.",
      ) +
      "</p>" +
      architecture.details(m) +
      (items
        ? "<h3>" +
          tr("源码中的可能依赖", "Possible dependencies in source") +
          "</h3>" +
          items
        : "") +
      m.children
        .map(
          (c) =>
            '<button class="wide" data-context-mid="' +
            c.id +
            '">' +
            esc(c.name + " · " + c.type) +
            "</button>",
        )
        .join("") +
      "</section>"
    );
  }
  function pick(g, pan = true) {
    if (!g) return;
    stop();
    traced = null;
    edge = null;
    bundleId = null;
    tkey = null;
    staticModule = g.m;
    focus = g.id;
    selected = root;
    architecture.focusTree(g.m);
    draw();
    timeline();
    inspect();
    showPanel();
    $("inspect").parentNode.scrollTop = 0;
    if (pan) {
      // Show local siblings as context when the whole group stays readable.
      const [w, h] = dims(),
        parent = g.container;
      const fit =
        parent?.ghost &&
        !g.open &&
        parent.w * 0.85 <= w - 40 &&
        parent.h * 0.85 <= h - 90;
      frame(fit ? { ...parent, w: parent.w + 40, h: parent.h + 60 } : g, true);
    }
  }
  function inspectStatic() {
    const g = index.get(focus);
    if (!g) return false;
    position(g);
    $("inspect").innerHTML =
      g.members.length === 1
        ? details(g.m)
        : "<section>" +
          badge(g.status) +
          "<h2>" +
          esc(label(g)) +
          "</h2><p>" +
          tr(
            "选择任意层，在原位继续展开。",
            "Select a layer to expand in place.",
          ) +
          "</p>" +
          g.members
            .map(
              (m) =>
                '<button class="wide" data-context-mid="' +
                m.id +
                '">' +
                esc(m.path) +
                "</button>",
            )
            .join("") +
          "</section>";
    return true;
  }
  function jump(m) {
    if (!active || !lookup.has(m)) return false;
    expanded.clear();
    pivot.clear();
    const first = lookup.get(m),
      n = origin(first);
    if (n !== root) {
      expose(n);
      if (n.children.length) openGroups.add(n.id);
    }
    project();
    layout();
    const ancestors = new Set();
    for (let a = m; a; a = a.up) ancestors.add(a);
    for (let i = 0; i < 80; i++) {
      const card = blocks.findLast((g) =>
        g.members.some((x) => ancestors.has(x)),
      );
      if (!card) break;
      if (card.m === m && card.members.length === 1) {
        pick(card);
        return true;
      }
      if (card.open || !card.expandable) break;
      const unit = card.members.find((c) => ancestors.has(c));
      if (card.members.length > 3 && unit) pivot.set(card.id, unit.id);
      expanded.add(card.id);
      layout();
    }
    draw();
    return false;
  }
  function trail() {
    const g = index.get(focus),
      a = [];
    for (let p = g; p?.ghost; p = p.container) a.unshift(p);
    $("trail").hidden = false;
    $("trail").innerHTML =
      "<button data-context-home>" +
      tr("模型总览", "Overview") +
      "</button>" +
      a
        .map(
          (p) =>
            icon("right", 12) +
            '<button data-structure="' +
            p.id +
            '">' +
            esc(label(p)) +
            "</button>",
        )
        .join("");
    $("trail").scrollLeft = 1e5;
    position(g);
  }
  function position(g) {
    const pane = $("location");
    const levels = [];
    for (let a = g.m; a; a = a.up) levels.unshift(a);
    const leaf = levels.findLast(
      (m) => m.up && m.up.children.length > 1 && /^\d+$/.test(m.name),
    );
    const at = leaf ? leaf.up.children.indexOf(leaf) : -1;
    const src = g.members[0].id,
      dst = g.members.at(-1).id;
    const prev = edges
      .filter(([a, b]) => b === src)
      .map(([a]) => architecture.mods[a]);
    const next = edges
      .filter(([a, b]) => a === dst)
      .map(([, b]) => architecture.mods[b]);
    const btn = (m, text) =>
      '<button data-mid="' +
      m.id +
      '" title="' +
      esc(m.path) +
      '">' +
      esc(text) +
      "</button>";
    const bar = leaf
      ? '<div class="scopeNav">' +
        (at ? btn(leaf.up.children[at - 1], tr("上一个", "Prev")) : "") +
        "<strong>" +
        esc(leaf.up.name) +
        " " +
        (at + 1) +
        " / " +
        leaf.up.children.length +
        "</strong>" +
        (at + 1 < leaf.up.children.length
          ? btn(leaf.up.children[at + 1], tr("下一个", "Next"))
          : "") +
        "</div>"
      : "";
    const boundary = (list, title) =>
      list.length
        ? '<div class="portPath">' +
          title +
          list
            .slice(0, 3)
            .map((m) => btn(m, m.path || m.type))
            .join("") +
          "</div>"
        : "";
    const route =
      boundary(prev, tr("推断来源", "Possible sources")) +
      boundary(next, tr("推断去向", "Possible destinations"));
    pane.hidden = false;
    pane.innerHTML =
      '<div class="row"><b>' +
      tr("全图位置", "Position") +
      '</b><span class="flex"></span><button data-context-home>' +
      tr("返回总览", "Overview") +
      '</button></div><div class="scopePath">' +
      levels
        .slice(0, -1)
        .map((m) => btn(m, m.name || m.type))
        .join(" › ") +
      " › <b>" +
      esc(label(g)) +
      "</b></div>" +
      bar +
      route;
  }
  function openBoundary() {
    if (!active || !E.length) return;
    const incomplete = D.blocked || D.failure;
    if (!incomplete) return;
    // Expand the registered wrapper, not every helper on the fault stack.
    openGroups.clear();
    const rootCall = call(architecture.roots[0]) || callNodes.get(entry?.id);
    if (rootCall) {
      expose(rootCall);
      if (rootCall.children.length) openGroups.add(rootCall.id);
    }
    const end = D.blocked?.event ?? E.length - 1;
    // Expand the wrapper, not the stack. The interrupted unit and the
    // untouched range can then share one boundary in the overview.
    const stop = leaves[end];
    if (!stop) return;
    const branch = path(stop);
    for (const v of branch) {
      const m = moduleOf(v);
      if (
        m &&
        /^\d+$/.test(m.name) &&
        m.up &&
        serial.has(m.up.id) &&
        m.up.children.some((other) => lookup.has(other))
      ) {
        const next = m.up.children.find((other) => lookup.has(other));
        const wrapper = origin(next);
        const parent = moduleOf(wrapper);
        // A dependency leaving an entire submodel belongs AFTER its
        // unvisited layers. Keep that frame open and fold just its captured
        // prefix, so the output head never looks parallel to the suffix.
        if (
          parent &&
          wrapper !== rootCall &&
          branch.includes(wrapper) &&
          wrapper.start <= v.start &&
          wrapper.end === end &&
          edges.some(
            ([a, b]) => a === parent.id && lookup.has(architecture.mods[b]),
          )
        ) {
          if (!wrapper.prefixNode && wrapper.children.length > 1) {
            const prefix = pack(wrapper.children, wrapper.name);
            prefix.through = m.name;
            wrapper.prefixNode = prefix;
            assign(wrapper, [prefix]);
          }
          if (wrapper.prefixNode) {
            expose(wrapper.prefixNode);
            openGroups.delete(wrapper.prefixNode.id);
            break;
          }
        }
        expose(v);
        openGroups.delete(v.id);
        break;
      }
    }
  }
  function reset() {
    focus = null;
    expanded.clear();
    pivot.clear();
    if (D.registrationOnly)
      for (const m of architecture.roots) expanded.add("m" + m.id);
  }
  function click(e) {
    const el = e.target.closest(
      "[data-context-home],[data-context],[data-cut],[data-context-mid],[data-structure],[data-possible],[data-expand-static]",
    );
    if (!el || (moved && $("graph").contains(el))) return false;
    const a = el.dataset;
    if (a.contextHome != null) home();
    else if (a.context != null) {
      active = !active;
      home();
    } else if (a.cut != null) reveal(leaves[D.blocked.event]);
    else if (a.contextMid != null) jump(architecture.mods[+a.contextMid]);
    else {
      const g = index.get(a.expandStatic || a.structure || a.possible);
      if (!g) return true;
      if (a.expandStatic || (e.detail === 2 && g.expandable)) {
        if (g.open) expanded.delete(g.id);
        else expanded.add(g.id);
        layout();
        pick(index.get(g.id));
      } else pick(g, !$("graph").contains(el));
    }
    return true;
  }
  return {
    empty,
    emptyLabel,
    emptyLink,
    reason,
    controls,
    fit,
    openBoundary,
    stageBar,
    trail,
    bind,
    marker,
    summary,
    prepare,
    tray,
    grid,
    render,
    decorate,
    click,
    jump,
    reset,
    inspectStatic,
    clear() {
      focus = null;
    },
    get active() {
      return active;
    },
    get highlighted() {
      return index.get(focus);
    },
    get boxes() {
      return blocks;
    },
    get paths() {
      return arcs;
    },
    get detailed() {
      return expanded.size > 0;
    },
  };
})();
