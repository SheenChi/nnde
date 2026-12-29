// The only boundary between the v2 interchange records and the graph.
// IDs are local to a recording. Neither labels nor registration order prove flow.
const graphIR = (() => {
  function compile(doc) {
    const { events, calls } = doc,
      modules = doc.modules || [];
    const onnx = doc.sourceKind === "onnx" || /^ONNX/i.test(doc.engine || "");
    const source = doc.hf
      ? "hypothesis"
      : onnx
        ? "onnx"
        : doc.registrationOnly
          ? "registration"
          : doc.forward ||
              doc.sourceKind === "meta" ||
              /\bMeta\b/i.test(doc.engine || "")
            ? "meta"
            : doc.sourceKind === "runtime" ||
                /^PyTorch\b/i.test(doc.engine || "")
              ? "runtime"
              : "unknown";
    const failed = doc.blocked?.event;
    const partial = !!(
      doc.registrationOnly ||
      doc.failure ||
      doc.blocked ||
      doc.forward?.complete === false
    );
    const fail = (what) => {
      throw Error("Invalid NNDE graph · " + what);
    };
    const valid = (v, n) => Number.isSafeInteger(v) && v >= 0 && v < n;
    const assumptions = doc.forward?.assumptions ?? [];
    if (!Array.isArray(assumptions)) fail("assumptions");
    const controls = [];
    let cursor = 0,
      predicates = 0;
    events.forEach((e, i) => {
      if ("control" in e) {
        const c = e.control;
        if (
          !c ||
          "assumption" in e ||
          !["scalar", "mask", "capacity", "selection", "transfer"].includes(
            c.kind,
          ) ||
          (c.kind !== "capacity" && typeof c.expression !== "string") ||
          (c.kind === "scalar" &&
            (e.op !== "_local_scalar_dense" ||
              !(typeof c.value === "boolean" || Number.isInteger(c.value)))) ||
          (["capacity", "mask"].includes(c.kind) &&
            (!valid(c.total, Number.MAX_SAFE_INTEGER) ||
              !valid(c.selected, c.total + 1))) ||
          (c.kind === "capacity" &&
            (e.op !== "mul.Tensor" ||
              ![c.axis, c.limit, c.dropped].every(Number.isSafeInteger) ||
              c.dropped !== c.total - c.selected))
        )
          fail("control proof");
        controls.push({ ...c, event: i });
      }
      if (!("assumption" in e)) return;
      if (e.assumption !== cursor) fail("assumption reference");
      const r = assumptions[cursor++];
      if (source !== "meta" || r?.event !== i) fail("assumption event");
      if (
        r.kind === "predicate" &&
        e.op === "_local_scalar_dense" &&
        typeof r.value === "boolean"
      ) {
        predicates++;
        return;
      }
      const { k, width, axis, rows, counts } = r;
      if (
        !["topk", "argmax", "max.dim"].includes(r.kind) ||
        e.op !== r.kind ||
        !["spread", "compact"].includes(doc.forward?.scenario) ||
        ![width, k, axis, rows].every(
          (n) => Number.isSafeInteger(n) && n >= 0,
        ) ||
        k < 1 ||
        k > width ||
        (r.kind === "topk" ? e.outputs[1]?.shape?.[axis] !== k : k !== 1) ||
        e.outputs.length !== (r.kind === "argmax" ? 1 : 2) ||
        e.outputs.at(-1)?.shape?.reduce((a, b) => a * b, 1) !== rows * k ||
        !Array.isArray(counts) ||
        counts.length !== width ||
        counts.some((n) => !valid(n, rows + 1)) ||
        counts.reduce((a, b) => a + b, 0) !== rows * k
      )
        fail("index allocation");
    });
    if (
      cursor !== assumptions.length ||
      predicates !== (doc.forward?.decisionsUsed ?? 0)
    )
      fail("missing assumption");
    const simulated = cursor > 0,
      conditionalFrom = assumptions[0]?.event ?? Infinity;
    const parent = (v, n) => v === -1 || valid(v, n);
    if (!Array.isArray(modules)) fail("modules");
    const children = modules.map(() => []),
      roots = [],
      paths = new Map();
    modules.forEach((m, id) => {
      if (!parent(m.parent, modules.length) || id === m.parent)
        fail("module #" + id);
      (m.parent < 0 ? roots : children[m.parent]).push(id);
      if (typeof m.path === "string")
        paths.set(m.path, paths.has(m.path) ? null : id);
    });
    const order = [...roots];
    for (let i = 0; i < order.length; i++)
      for (const c of children[order[i]]) order.push(c);
    if (order.length !== modules.length) fail("registration cycle");
    const spans = calls.map((c, id) => {
      if (
        !parent(c.parent, id) ||
        (c.module != null && !parent(c.module, modules.length))
      )
        fail("call #" + id);
      return { start: Infinity, end: -1 };
    });
    if (
      doc.blocked &&
      (!valid(failed, events.length) ||
        failed !== events.length - 1 ||
        events[failed].outputs.length)
    )
      fail("stop");
    const tensors = new Map(),
      uses = new Map(),
      reads = [],
      byTensor = new Map(),
      keys = [];
    events.forEach((e, id) => {
      if (!parent(e.call, calls.length)) fail("operator #" + id);
      const span = spans[e.call];
      if (span) {
        span.start = Math.min(id, span.start);
        span.end = id;
      }
      // Keep duplicate tensor uses, including x+x. Input positions in an
      // exported graph include initializers and omitted optional ports.
      const positions = new Map();
      if (onnx && Array.isArray(e.inputNames))
        e.inputNames.forEach((name, j) => {
          if (!positions.has(name)) positions.set(name, []);
          positions.get(name).push(j);
        });
      const aliases = new Set(e.storageInputs || []);
      if ([...aliases].some((j) => !valid(j, e.inputs.length)))
        fail("storage port #" + id);
      let nextPort = 0;
      e.inputs.forEach((key, j) => {
        if (!tensors.has(key)) fail("tensor " + key + " → #" + id);
        const name = tensors.get(key).name;
        const port = aliases.has(j)
          ? null
          : (positions.get(name)?.shift() ?? nextPort++);
        const basis =
          source === "hypothesis"
            ? events[parseInt(key, 10)]?.gap
              ? "unresolved"
              : e.evidence === "conditional"
                ? "conditional"
                : e.src?.[1] > 0
                  ? "sourceHint"
                  : "hypothesis"
            : aliases.has(j)
              ? "storage"
              : source === "runtime" && tensors.get(key).device === "meta"
                ? "meta"
                : source;
        const r = {
          from: parseInt(key, 10),
          to: id,
          key,
          port,
          index: j,
          basis: basis === "meta" && id >= conditionalFrom ? "scenario" : basis,
          attempt: id === failed,
        };
        reads.push(r);
        uses.get(key).push(id);
        byTensor.get(key).push(r);
      });
      keys.push(
        e.outputs.map((t, j) => {
          const key = id + ":" + j;
          tensors.set(key, t);
          uses.set(key, []);
          byTensor.set(key, []);
          return key;
        }),
      );
    });
    const seen = new Set(),
      returned = new Set(),
      reached = new Set();
    for (let i = spans.length - 1; i >= 0; i--) {
      const s = spans[i],
        c = calls[i],
        p = spans[c.parent];
      if (s.end < 0) continue;
      if (p) {
        p.start = Math.min(p.start, s.start);
        p.end = Math.max(p.end, s.end);
      }
      if (valid(c.module, modules.length)) seen.add(c.module);
    }
    if (!doc.hf && !onnx)
      for (const id of doc.moduleReturns || []) {
        if (!valid(id, modules.length)) fail("module return");
        returned.add(id);
      }
    for (const r of doc.forward?.rows || []) {
      const id = paths.get(r.path);
      if (id != null) returned.add(id);
    }
    for (let i = order.length - 1; i >= 0; i--) {
      const id = order[i];
      if (seen.has(id) || returned.has(id)) reached.add(id);
      if (reached.has(id) && modules[id].parent !== -1)
        reached.add(modules[id].parent);
    }
    const inferred = [],
      ref = new Set(),
      warnings = [];
    const sf = doc.structureFlow;
    if (sf && !onnx && !doc.hf) {
      for (const id of Array.isArray(sf.referenced) ? sf.referenced : [])
        if (valid(id, modules.length)) ref.add(id);
      const unique = new Set();
      for (const row of Array.isArray(sf.edges) ? sf.edges : []) {
        if (
          !Array.isArray(row) ||
          row.length !== 3 ||
          !valid(row[0], modules.length) ||
          !valid(row[1], modules.length) ||
          row[0] === row[1] ||
          !Number.isSafeInteger(row[2]) ||
          row[2] < 1
        ) {
          warnings.push("Invalid static relation");
          continue;
        }
        const [a, b, line] = row,
          key = row.join("/");
        if (unique.has(key)) continue;
        unique.add(key);
        ref.add(a);
        ref.add(b);
        inferred.push([a, b, line]);
      }
      if (sf.truncated) warnings.push("Static analysis budget reached");
    }
    // Call-local edges and container summaries are inspection evidence.
    // Never project them onto a single module vertex or into tensor playback.
    const staticPaths = [];
    if (sf && !onnx && !doc.hf)
      for (const field of ["callEdges", "routes"]) {
        if (!Array.isArray(sf[field])) continue;
        for (const row of sf[field]) {
          const sites = row?.sites,
            lines = row?.lines;
          if (
            !Array.isArray(sites) ||
            sites.length > 1026 ||
            (field === "routes" ? sites.length < 3 : sites.length !== 2) ||
            !sites.every(
              (s) =>
                Array.isArray(s) &&
                s.length === 2 &&
                valid(s[0], modules.length) &&
                Number.isSafeInteger(s[1]) &&
                s[1] > 0,
            ) ||
            !Array.isArray(lines) ||
            lines.length !== sites.length - 1 ||
            !lines.every((l) => Number.isSafeInteger(l) && l > 0)
          ) {
            warnings.push("Invalid static path");
            continue;
          }
          staticPaths.push({
            kind: field === "routes" ? "via" : "call",
            basis: row.conditional ? "conditional" : "static",
            sites,
            lines,
          });
        }
      }
    const flags = new Map();
    for (const name of ["conditional", "localOnly", "inactive"]) {
      if (Array.isArray(sf?.[name]))
        for (const row of sf[name]) {
          if (
            Array.isArray(row) &&
            row.length === 3 &&
            row.every(Number.isInteger)
          )
            flags.set(row.join("/"), name);
        }
    }
    const staticBasis = (a, b, line) =>
      flags.get([a, b, line].join("/")) || "static";
    const results = [];
    for (const k of doc.results || []) {
      if (k == null) {
        warnings.push("Unresolved result");
        continue;
      }
      if (!tensors.has(k) || partial) fail("result " + k);
      results.push(k);
    }
    const structure = doc.hf ? "weights" : onnx ? "recovered" : "registration";
    function valueBasis(k) {
      const t = tensors.get(k);
      if (!t) return "unknown";
      if (parseInt(k, 10) >= conditionalFrom) return "scenario";
      if (source === "onnx")
        return t.device === "Web CPU" ||
          t.observed === true ||
          t.stat != null ||
          t.sample != null ||
          t.device === "CPU"
          ? "runtime"
          : t.inferred
            ? "hypothesis"
            : "onnx";
      if (source === "runtime" && t.device === "meta") return "meta";
      return source;
    }
    // Projection removes internal edges, never adds inferred relations.
    function project(owners) {
      const groups = new Map();
      for (const r of reads) {
        const a = owners[r.from],
          b = owners[r.to];
        if (a === b) continue;
        const id = a + "_" + b;
        if (!groups.has(id))
          groups.set(id, {
            id,
            a,
            b,
            set: new Set(),
            reads: [],
            basis: new Set(),
          });
        const l = groups.get(id);
        l.set.add(r.key);
        l.basis.add(r.basis);
        l.reads.push(r);
      }
      return groups;
    }
    function exportGraph() {
      return {
        schema: "nnde.graph/1",
        name: doc.name,
        analysis: doc.hf?.analysis,
        comparison: doc.hf?.comparison,
        probe: doc.hf?.probe,
        sourceMap: doc.hf?.sourceMap,
        revision: doc.hf?.revision || doc.forward?.revision,
        source,
        simulated,
        assumptions,
        scenario: doc.forward?.scenario,
        structure,
        partial,
        stop: doc.blocked || null,
        failure: doc.failure || null,
        warnings: [...(doc.warnings || []), ...warnings],
        modules: modules.map((m, id) => ({
          id,
          parent: m.parent,
          path: m.path,
          type: m.type,
          aliases: m.aliases || [],
          sourceOnly: m.sourceOnly,
          runtimeOnly: m.runtimeOnly === true,
          evidence:
            doc.hf || onnx
              ? structure
              : returned.has(id)
                ? "returned"
                : seen.has(id)
                  ? "captured"
                  : reached.has(id)
                    ? "contains"
                    : ref.has(id)
                      ? "referenced"
                      : "registration",
        })),
        moduleReturns: doc.moduleReturns || [],
        calls: calls.map((c, id) => ({
          id,
          parent: c.parent,
          module: c.module ?? null,
          conditional: spans[id].end >= conditionalFrom,
          definition: c.definition,
          site: c.line ? [c.file, c.line] : undefined,
          guards: c.guards,
          iterations: c.iterations,
          containers: c.containers,
          iterationSpans: c.iterationSpans,
          method: c.method || c.name,
          span: spans[id].end >= 0 ? [spans[id].start, spans[id].end] : null,
        })),
        operators: events.map((e, id) => ({
          id,
          call: e.call,
          inputNames: e.inputNames,
          outputNames: e.outputNames,
          op: e.op,
          kind: e.kind,
          src: e.src,
          projectSite: e.projectSite,
          evidence: e.evidence,
          gap: e.gap,
          parameterKey: e.parameterKey,
          parameterModule: e.parameterModule,
          unbound: e.unbound,
          modulePath: e.modulePath,
          moduleType: e.moduleType,
          parameterless: e.parameterless,
          functional: e.functional,
          verification: e.verification,
          guards: e.guards,
          opaque: e.opaque,
          predicate: e.predicate,
          alternatives: e.alternatives,
          control: e.control,
          assumption: e.assumption,
          conditional: e.evidence === "conditional" || id >= conditionalFrom,
          attempt: id === failed,
          outputs: keys[id],
          weights: e.weights || [],
        })),
        tensors: Array.from(tensors, ([id, t]) => ({
          id,
          shape: t.shape,
          dtype: t.dtype,
          name: t.name || doc.names?.[id],
          basis: valueBasis(id),
        })),
        reads,
        staticPaths,
        staticRelations: inferred.map(([from, to, line]) => ({
          from,
          to,
          line,
          basis: staticBasis(from, to, line),
        })),
        results,
      };
    }
    return {
      source,
      assumptions,
      controls,
      simulated,
      conditionalFrom,
      structure,
      partial,
      events,
      calls,
      modules,
      keys,
      tensors,
      uses,
      reads,
      byTensor,
      spans,
      roots,
      children,
      returned,
      seen,
      reached,
      results,
      inferred,
      staticPaths,
      staticBasis,
      ref,
      warnings,
      valueBasis,
      project,
      exportGraph,
      canStep: !doc.hf && !!events.length,
    };
  }
  return { compile };
})();
if (typeof module !== "undefined" && module.exports) module.exports = graphIR;
