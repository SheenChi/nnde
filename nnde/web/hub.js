// Only the explicit import action makes network requests. Never evaluate
// repository code or fetch a checkpoint as a fallback for missing metadata.
const hub = (() => {
  const part = /^[a-zA-Z0-9_][\w.-]*$/;
  function repo(value) {
    const s = value.trim().replace(/\/+$/, "");
    const match = s.match(
      /^(?:https:\/\/huggingface\.co\/)?([\w.-]+)\/([\w.-]+)(?:\/(?:tree|blob|resolve)\/([\w.-]+)(?:\/.*)?)?(?:[?#].*)?$/i,
    );
    if (
      !match ||
      !match
        .slice(1)
        .filter(Boolean)
        .every((x) => part.test(x) && !x.includes(".."))
    )
      throw Error("请输入公开模型主页地址或组织名/模型名");
    return { id: match[1] + "/" + match[2], revision: match[3] || "main" };
  }
  const message = (en, zh) =>
    typeof locale === "undefined" || locale.en() ? en : zh;
  const sha = /^[a-f0-9]{40}$/;
  function snapshot(request, revision, entries) {
    const target = revision || request.revision;
    const hits = entries.filter(
      (r) =>
        r.id === request.id &&
        sha.test(r.revision) &&
        (r.revision === target || (!revision && target === "main")),
    );
    return hits.length === 1 ? hits[0] : null;
  }
  async function fetchModel(
    input,
    signal,
    progress = () => {},
    mirror = false,
  ) {
    const origin = mirror
      ? "https://hf-mirror.com/"
      : "https://huggingface.co/";
    const { id, revision } = repo(input);
    const hosted =
      typeof document !== "undefined" &&
      document.body?.dataset.hubService === "1";
    const audit = [];
    const archive =
      !hosted &&
      !mirror &&
      typeof document !== "undefined" &&
      document.getElementById("hubSnapshots");
    const entries = archive ? JSON.parse(archive.textContent) : [];
    const request = { id, revision };
    const fallback = snapshot(request, null, entries);
    async function get(
      url,
      limit = 1024 * 1024,
      range = null,
      service = false,
    ) {
      signal.throwIfAborted();
      const ctl = new AbortController();
      const cancel = () => ctl.abort();
      signal.addEventListener("abort", cancel, { once: true });
      const timer = setTimeout(
        cancel,
        service
          ? 50000
          : fallback && url.startsWith(origin + "api/")
            ? 5000
            : 18000,
      );
      try {
        const res = await fetch(url, {
          credentials: "omit",
          cache: "no-store",
          referrerPolicy: "no-referrer",
          signal: ctl.signal,
          headers: range ? { Range: "bytes=" + range } : {},
        });
        if (!res.ok) {
          if (service) {
            const info = await res.json().catch(() => null);
            throw Error(
              "Space HTTP " +
                res.status +
                (info?.error ? " · " + info.error : ""),
            );
          }
          ctl.abort();
          throw Object.assign(Error("HTTP " + res.status), {
            status: res.status,
          });
        }
        if (
          range &&
          (res.status !== 206 ||
            !res.headers
              .get("Content-Range")
              ?.startsWith("bytes " + range + "/"))
        ) {
          ctl.abort();
          throw Error("仓库未允许仅读取文件头");
        }
        const reader = res.body.getReader();
        let length = 0;
        const chunks = [];
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          length += value.byteLength;
          if (length > limit) {
            ctl.abort();
            throw Error("元数据文件过大");
          }
          chunks.push(value);
        }
        if (range && length !== limit)
          throw Error(message("Truncated Safetensors header", "文件头不完整"));
        audit.push({
          url,
          bytes: length,
          range,
          commit: res.headers.get("X-Repo-Commit"),
        });
        const bytes = new Uint8Array(length);
        let start = 0;
        for (const chunk of chunks) {
          bytes.set(chunk, start);
          start += chunk.length;
        }
        return range ? bytes : new TextDecoder().decode(bytes);
      } catch (error) {
        signal.throwIfAborted();
        if (error.name === "AbortError" || error.name === "TypeError")
          throw Object.assign(
            Error(
              error.name === "AbortError"
                ? message("Request timed out", "读取超时")
                : service
                  ? message(
                      "Space metadata service unavailable",
                      "Space 元数据服务不可用",
                    )
                  : message(
                      "Browser could not reach the Hub. Check network or browser restrictions.",
                      "浏览器无法连接模型仓库，请检查网络或浏览器访问限制。",
                    ),
            ),
            { unavailable: true },
          );
        throw error;
      } finally {
        clearTimeout(timer);
        signal.removeEventListener("abort", cancel);
      }
    }
    const optional = async (fn) => {
      try {
        return await fn();
      } catch {
        signal.throwIfAborted();
        return null;
      }
    };
    if (hosted) {
      progress(
        message(
          "Reading public metadata via Space…",
          "通过 Space 读取公开模型元数据…",
        ),
      );
      const url = "/api/model/" + id + "/" + revision;
      const data = JSON.parse(await get(url, 24 * 1024 ** 2, null, true));
      if (
        data.id !== id ||
        !sha.test(data.revision) ||
        (sha.test(revision) && revision !== data.revision)
      )
        throw Error(message("Revision mismatch", "模型版本不符"));
      // Only optional GitHub source lookup remains in the browser.
      if (!data.src) {
        audit.length = 0;
        data.src = await optional(() =>
          source(data.config, new Set(), null, data.card),
        );
        data.audit.push(...audit);
      }
      delete data.card;
      signal.throwIfAborted();
      return data;
    }
    progress("读取模型配置和文件清单…");
    let api;
    try {
      if (!mirror)
        api = JSON.parse(
          await get(
            origin +
              "api/models/" +
              id +
              (revision === "main" ? "" : "/revision/" + revision),
            4 * 1024 ** 2,
          ),
        );
    } catch (error) {
      signal.throwIfAborted();
      if (
        fallback &&
        (error.unavailable || error.status === 429 || error.status >= 500)
      )
        return { snapshot: fallback, offline: true };
      // Some repositories expose raw files without an accessible listing.
    }
    const pinned = sha.test(api?.sha) ? api.sha : null;
    if (sha.test(revision) && pinned && revision !== pinned)
      throw Error(message("Revision mismatch", "模型版本不符"));
    const saved = pinned && snapshot(request, pinned, entries);
    if (saved) return { snapshot: saved, offline: false };
    let rev = pinned || revision;
    let base = origin + id + "/raw/" + rev + "/";
    const files = new Set((api?.siblings || []).map((x) => x.rfilename));
    let config;
    try {
      config = JSON.parse(await get(base + "config.json"));
      if (!config || typeof config !== "object" || Array.isArray(config))
        throw new SyntaxError();
    } catch (error) {
      signal.throwIfAborted();
      const detail =
        error instanceof SyntaxError
          ? message("Invalid JSON", "JSON 格式无效")
          : error.message;
      throw Error("config.json · " + detail);
    }
    const resolved = audit.at(-1)?.commit;
    if (sha.test(resolved)) {
      if (sha.test(rev) && rev !== resolved)
        throw Error(message("Revision mismatch", "模型版本不符"));
      rev = resolved;
      base = origin + id + "/raw/" + rev + "/";
    }
    if (mirror && !sha.test(rev))
      throw Error(
        message("Mirror did not identify the revision", "镜像未返回版本号"),
      );
    async function source(config, files, base, cardText) {
      const modelType = config.model_type;
      if (!part.test(modelType) || typeof modelType !== "string") return null;
      const stem = modelType.replace(/-/g, "_");
      const target = "modeling_" + stem + ".py";
      const local =
        [...files].find((f) => f === target) ||
        [...files].find((f) => /^modeling_[\w]+\.py$/.test(f));
      async function code(url) {
        const body = await get(url, 2 * 1024 ** 2);
        if (!body.includes("def forward(")) return null;
        return { url, body };
      }
      if (local) {
        const result = await optional(() => code(base + local));
        if (result) return result;
      }
      // A model card may point to a separate implementation. Only consult a
      // matching project name, and restrict tree and source reads to GitHub.
      const external = await optional(async () => {
        if (files.size && !files.has("README.md")) return null;
        const card = base ? await get(base + "README.md") : cardText || "";
        const normalize = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
        const refs = [
          ...card.matchAll(/https:\/\/github\.com\/([\w-]+)\/([\w.-]+)/gi),
        ];
        const link = refs.find(
          (m) => normalize(m[2].replace(/\.git$/, "")) === normalize(stem),
        );
        if (!link) return null;
        const project = link[1] + "/" + link[2].replace(/\.git$/, "");
        const tree = JSON.parse(
          await get(
            "https://api.github.com/repos/" +
              project +
              "/git/trees/HEAD?recursive=1",
            3 * 1024 ** 2,
          ),
        );
        const entry = tree.tree.find(
          (x) =>
            x.type === "blob" &&
            x.path.split("/").at(-1) === target &&
            x.path.split("/").every((s) => part.test(s)),
        );
        if (!entry || !/^[a-f0-9]{40}$/.test(tree.sha)) return null;
        return code(
          "https://raw.githubusercontent.com/" +
            project +
            "/" +
            tree.sha +
            "/" +
            entry.path,
        );
      });
      return (
        external ||
        optional(() =>
          code(
            "https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/" +
              stem +
              "/" +
              target,
          ),
        )
      );
    }
    async function index() {
      const file =
        ["model.safetensors.index.json", "pytorch_model.bin.index.json"].find(
          (f) => files.has(f),
        ) || (!files.size ? "model.safetensors.index.json" : null);
      if (file) {
        const read = async () =>
          JSON.parse(await get(base + file, 12 * 1024 ** 2));
        const idx = files.size ? await read() : await optional(read);
        if (idx?.weight_map) return { file, weights: idx.weight_map };
      }
      if (!files.size) {
        const legacy = "pytorch_model.bin.index.json";
        const idx = await optional(async () =>
          JSON.parse(await get(base + legacy, 12 * 1024 ** 2)),
        );
        if (idx?.weight_map) return { file: legacy, weights: idx.weight_map };
      }
      if (files.size && !files.has("model.safetensors")) return null;
      const url = origin + id + "/resolve/" + rev + "/model.safetensors";
      const buf = await get(url, 8, "0-7");
      const length = Number(new DataView(buf.buffer).getBigUint64(0, true));
      if (length <= 0 || length > 12 * 1024 ** 2) return null;
      const header = JSON.parse(
        new TextDecoder().decode(await get(url, length, "8-" + (length + 7))),
      );
      delete header.__metadata__;
      return { file: "model.safetensors · 仅文件头", weights: header };
    }
    progress("读取权重目录并静态分析公开源码…");
    const [idx, src] = await Promise.all([
      index(),
      optional(() => source(config, files, base)),
    ]);
    signal.throwIfAborted();
    if (!idx)
      throw Error(
        "未找到可读的权重索引或 Safetensors 文件头。只有配置无法恢复模块路径，已停止，未加载权重。",
      );
    return { id, revision: rev, config, ...idx, src, audit };
  }
  function init() {
    let active;
    const dialog = $("hubDialog");
    const local = document.body.dataset.localForward === "1";
    $("traceMode").hidden = !local;
    $("needService").hidden = local;
    const mode = $("useForward");
    const verify = $("verifyCPU");
    verify.checked = false;
    $("verifyMode").hidden = !local;
    verify.onchange = () => {
      if (verify.checked) mode.checked = false;
      mode.onchange();
    };
    mode.checked = false;
    mode.onchange = () => {
      if (mode.checked) verify.checked = false;
      $("plans").hidden = $("planNote").hidden = !mode.checked;
      $("staticNote").hidden = mode.checked;
      $("hubLoad").textContent = mode.checked
        ? "追踪 Forward"
        : local
          ? verify.checked
            ? "分析并校验"
            : "分析仓库"
          : "加载结构图";
      for (const id of ["tokens", "frames", "valid", "scenario", "decisions"])
        $(id).disabled = !mode.checked;
      $("hubStatus").textContent = "";
    };
    mode.onchange();
    $("catalogTools").hidden = !local;
    let rev;
    const resetCatalog = () => {
      rev = null;
      $("catalogPane").hidden = true;
      $("traceMode").hidden = !local;
      $("catalogFile").replaceChildren();
      mode.onchange();
    };
    $("hubURL").oninput = () => {
      verify.checked = false;
      resetCatalog();
    };
    $("browseFiles").onclick = () => {
      resetCatalog();
      if ($("hubURL").reportValidity())
        $("hubForm").onsubmit({ preventDefault() {}, browserOnly: true });
    };
    const mirror = document.createElement("button");
    const allowMirror = document.body.dataset.hubMirror === "1";
    if (allowMirror) {
      mirror.type = "button";
      mirror.onclick = () => {
        if ($("hubURL").reportValidity())
          $("hubForm").onsubmit({ preventDefault() {}, useMirror: true });
      };
      $("hubLoad").before(mirror);
    }
    const show = () => {
      if (allowMirror) {
        mirror.textContent = message(
          "Load via hf-mirror.com",
          "通过 hf-mirror.com 加载",
        );
        $("staticNote").textContent = message(
          "Load graph contacts Hugging Face. If blocked, choose the third-party mirror to share the public repository ID and revision with hf-mirror.com. Mirror data can lag behind the Hub. No full weights or model code execution.",
          "默认直连 Hugging Face。若受限，可选择第三方镜像，将公开仓库名和版本发送至 hf-mirror.com。镜像可能有延迟。不会下载完整权重或执行模型代码。",
        );
      }
      stop();
      verify.checked = false;
      mode.onchange();
      if (document.body.dataset.hubService === "1")
        $("staticNote").textContent = message(
          "The Space reads public Hub metadata for this repository and revision. Optional source lookup uses GitHub. Local files stay in your browser. No model code runs.",
          "Space 服务端按仓库和版本读取公开元数据，浏览器可能从 GitHub 查找源码。本地文件留在浏览器，不执行模型代码。",
        );
      dialog.showModal();
      $("hubURL").focus();
    };
    $("hubOpen").onclick = show;
    $("hubChoose").onclick = show;
    const cancel = () => {
      active?.abort();
      active = null;
      dialog.close();
    };
    dialog.oncancel = cancel;
    $("hubClose").onclick = cancel;
    $("hubForm").onsubmit = async (e) => {
      e.preventDefault();
      if (active) return;
      const ctl = (active = new AbortController());
      const status = $("hubStatus");
      const busy = (on) => {
        mirror.disabled = on;
        $("browseFiles").disabled =
          $("catalogFile").disabled =
          $("hubLoad").disabled =
          $("hubURL").disabled =
          verify.disabled =
          mode.disabled =
            on;
      };
      busy(true);
      status.className = "";
      try {
        let doc;
        const address = $("hubURL").value.trim();
        const readCatalog = async (reason) => {
          status.textContent = locale.en()
            ? "Discovering checkpoints and Python entry points…"
            : "查找检查点与源码入口…";
          const body = { source: address };
          if (rev) {
            body.revision = rev;
            body.file = $("catalogFile").value;
            if (!body.file)
              throw Error(locale.en() ? "Select a file" : "请选择文件");
          }
          const auto = verify.checked && !reason;
          if (auto)
            status.textContent = locale.en()
              ? "Checking environment, inputs and CPU dependencies…"
              : "识别环境、构造输入并校验 CPU 依赖…";
          const res = await fetch(auto ? "/verify" : "/catalog", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
            signal: ctl.signal,
          });
          const data = await res.json();
          if (!res.ok)
            throw Error([reason, data.error].filter(Boolean).join(" · "));
          if (data.files) {
            rev = data.revision;
            $("catalogFile").replaceChildren(
              new Option(
                (locale.en() ? "Select one of " : "请选择文件 · 共 ") +
                  data.files.length,
                "",
              ),
              ...data.files.map((f) => new Option(f, f)),
            );
            $("catalogPane").hidden = false;
            $("traceMode").hidden = true;
            $("staticNote").hidden = true;
            $("catalogReason").textContent =
              (reason ? reason + " · " : "") +
              (locale.en()
                ? "Select a checkpoint to match with source code."
                : "多个检查点可用。选择一个版本，自动匹配源码和数据流。");
            $("hubLoad").textContent = locale.en()
              ? "Analyze selection"
              : "分析所选模型";
            status.textContent = "";
            return null;
          }
          const graph = data.version === 2 ? data : hfGraph(data);
          if (reason) graph.warnings.push(reason);
          return graph;
        };
        if (
          local &&
          (rev ||
            (!mode.checked && !e.browserOnly) ||
            (/\/(tree|blob|resolve)\/[^/]+\/.+/.test(address) &&
              !address.endsWith("/config.json")))
        ) {
          doc = await readCatalog();
          if (!doc) return;
        } else if (local && mode.checked && !e.browserOnly) {
          const source = $("hubURL").value.trim();
          repo(source);
          const body = { source };
          if ($("scenario").value !== "strict")
            body.scenario = $("scenario").value;
          if ($("decisions").value) body.decisions = $("decisions").value;
          for (const key of ["tokens", "frames", "valid"])
            if ($(key).value) body[key] = Number($(key).value);
          status.textContent = "读取配置，在本机追踪合成输入…";
          const res = await fetch("/forward", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
            signal: ctl.signal,
          });
          doc = await res.json();
          if (!res.ok) {
            if (!/404|model_type|未注册|请使用 https/.test(doc.error))
              throw Error(doc.error || "本机追踪失败");
            doc = await readCatalog(
              locale.en()
                ? "Forward unavailable · no root config or registered class"
                : "Forward 不可用，缺少入口配置或本地实现",
            );
            if (!doc) return;
          }
          ctl.signal.throwIfAborted();
        } else {
          try {
            const data = await fetchModel(
              $("hubURL").value,
              ctl.signal,
              (msg) => (status.textContent = msg),
              allowMirror && e.useMirror === true,
            );
            if (data.snapshot) {
              const entry = data.snapshot;
              const stream = new Blob([
                Uint8Array.from(atob(entry.payload), (c) => c.charCodeAt(0)),
              ])
                .stream()
                .pipeThrough(new DecompressionStream("gzip"));
              doc = await new Response(stream).json();
              ctl.signal.throwIfAborted();
              if (
                doc.name !== entry.id ||
                doc.sourceKind !== "meta" ||
                doc.forward?.revision !== entry.revision ||
                !doc.forward.complete
              )
                throw Error(message("Invalid trace archive", "追踪记录不匹配"));
              const label =
                (data.offline
                  ? message("Offline recording", "离线记录")
                  : message("Recorded Forward", "已录制前向")) +
                " · " +
                entry.revision.slice(0, 12);
              doc.engine = label;
              doc.forward.notes.unshift(
                label +
                  (data.offline
                    ? message(
                        " · Hub version not verified",
                        " · 未核对线上版本",
                      )
                    : ""),
              );
              const previous = records.findIndex(
                (r) =>
                  r.name === doc.name &&
                  r.engine === label &&
                  r.forward?.revision === entry.revision,
              );
              if (previous >= 0) {
                selectFile(previous);
                resetCatalog();
                dialog.close();
                status.textContent = "";
                return;
              }
            } else {
              doc = hfGraph(data);
              if (allowMirror && e.useMirror)
                doc.engine = "hf-mirror.com · " + data.revision.slice(0, 10);
            }
          } catch (error) {
            if (!local || ctl.signal.aborted) throw error;
            doc = await readCatalog(
              locale.en() ? "Static flow unavailable" : "静态执行顺序未知",
            );
            if (!doc) return;
          }
        }
        // A parameter inventory contains no execution edges. An already
        // opened, exact-revision trace can supply them without executing code.
        if (
          local &&
          !e.browserOnly &&
          !mode.checked &&
          !verify.checked &&
          !rev &&
          doc.hf?.inventory &&
          /^[a-f0-9]{40}$/.test(doc.hf.revision) &&
          doc.hf.analysis?.declarations?.length === 1
        ) {
          const hits = records.filter(
            (r) =>
              r.sourceKind === "meta" &&
              r.name === doc.hf.id &&
              r.forward?.revision === doc.hf.revision &&
              r.forward.complete === true &&
              r.forward.model === doc.hf.analysis.declarations[0] &&
              !r.forward.assumptions?.length &&
              r.results?.length,
          );
          if (hits.length === 1) {
            selectFile(records.indexOf(hits[0]));
            resetCatalog();
            dialog.close();
            notify(
              locale.en()
                ? "No static flow. Opened an existing weight-free trace for this revision."
                : "仓库仅有参数结构，已打开同版本的无权重 Forward 记录",
            );
            return;
          }
        }
        check(doc);
        records.push(doc);
        options();
        selectFile(records.length - 1);
        resetCatalog();
        dialog.close();
        status.textContent = "";
      } catch (e) {
        if (!ctl.signal.aborted) {
          status.className = "failure";
          status.textContent = e.message || String(e);
        }
      } finally {
        if (active === ctl) active = null;
        if (!active) busy(false);
      }
    };
  }
  return { init, repo, fetchModel, snapshot };
})();

// Static evidence is kept distinct from collected activations in the inspector.
function hubOverview(route = "") {
  const h = D.hf;
  if (h.analysis) {
    const a = h.analysis,
      en = locale.en(),
      training = /(^|\.)(train|training)(\.|$)/i.test(a.entry || "");
    const metric = (n, cn, eng) =>
      "<div><span>" +
      esc(en ? eng : cn) +
      "</span><b>" +
      compact(n) +
      "</b></div>";
    const gaps = a.gaps || [],
      unbound = a.unbound || [];
    const notices =
      (gaps.length
        ? '<div class="traceLimit"><b>' +
          (en ? "Unresolved values" : "数据流缺口") +
          " · " +
          gaps.length +
          "</b><p>" +
          (en
            ? "Unknown producers are shown separately. The path stops here."
            : "未知值单独标出。缺口前后没有直接连线，点击定位。") +
          "</p>" +
          gaps
            .slice(0, 6)
            .map((g) =>
              leaves[g.event]
                ? '<button class="wide" data-reveal="' +
                  leaves[g.event].id +
                  '">' +
                  esc(g.name) +
                  " · L" +
                  esc(g.source[1]) +
                  "</button>"
                : "",
            )
            .join("") +
          "</div>"
        : "") +
      (unbound.length
        ? "<details><summary>" +
          (en ? "Source only" : "仅见于源码") +
          " · " +
          unbound.length +
          '</summary><p class="note">' +
          (en
            ? "May be weightless or unmatched."
            : "这些调用可能没有参数，也可能与检查点版本不一致。") +
          '</p><pre class="source">' +
          esc(unbound.join("\n")) +
          "</pre></details>"
        : "") +
      (!a.entry && a.declarations?.length
        ? '<div class="mpath">' + esc(a.declarations.join(" · ")) + "</div>"
        : "");
    const stats = (x, y) => '<div class="totals">' + x + y + "</div>";
    return (
      '<section class="hf-info"><span class="tag">' +
      (h.inventory
        ? en
          ? "Checkpoint only"
          : "仅参数结构"
        : en
          ? "Python source · static"
          : "Python 源码 · 静态分析") +
      "</span><h2>" +
      esc(h.id.split(" · ")[0]) +
      '</h2><div class="note">' +
      esc(h.file) +
      "</div>" +
      (h.probe ? probePanel(h.probe) : "") +
      stats(
        metric(h.weights, "参数张量", "Weight tensors"),
        metric(a.reads, "推断依赖", "Inferred reads"),
      ) +
      (h.comparison
        ? '<div class="comparisonBox">'
        : '<div class="traceLimit">') +
      (h.comparison
        ? comparisonPanel(h.comparison)
        : h.inventory
          ? en
            ? "No unique supported source entry. No edges inferred."
            : "未匹配到可解析的源码入口。保留参数层级，不推测连线。"
          : (training
              ? en
                ? "Training code. May include labels and losses. "
                : "匹配到训练代码，包含标签与损失计算，无法确认部署推理路径。"
              : "") +
            (en
              ? "Static paths only. No measured shapes or values. φ selects alternatives."
              : "未运行模型，维度和值未知。φ 表示按条件选择，分支可能互斥。")) +
      "</div>" +
      notices +
      (a.entry
        ? "<h3>" +
          (a.declared
            ? en
              ? "Declared entry"
              : "配置声明入口"
            : en
              ? "Inferred entry"
              : "结构匹配入口") +
          '</h3><div class="mpath">' +
          esc(a.entry) +
          "</div>" +
          hubEvidence({
            src: [D.calls[0].definition[0], a.entryLine],
            explain: en
              ? "Source revision may differ from training."
              : "源码版本与训练时版本可能不同。",
          })
        : "") +
      stats(
        metric(a.sourceFiles, "候选源码文件", "Source files"),
        metric(a.uncalled, "未定位调用的参数模块", "Unlocated modules"),
      ) +
      (a.opaque.length
        ? "<details><summary>" +
          (en ? "Unresolved internals" : "未解析的内部计算") +
          '</summary><pre class="source">' +
          esc(a.opaque.join("\n")) +
          "</pre></details>"
        : "") +
      "<details><summary>" +
      (en ? "Revision and requests" : "仓库版本与读取记录") +
      '</summary><div class="mpath">' +
      esc(h.revision) +
      '</div><pre class="source">' +
      esc(h.audit.map((x) => x.url + " · " + x.bytes + " B").join("\n")) +
      '</pre></details><button class="wide" id="saveHF">保存静态结构 JSON</button></section>'
    );
  }
  const total = h.audit.reduce((sum, item) => sum + item.bytes, 0);
  return (
    '<section class="hf-info"><div class="row"><span class="tag">Hugging Face · 静态结构</span></div><h2>' +
    esc(D.name) +
    '</h2><div class="note">' +
    esc(h.arch) +
    "</div>" +
    '<div class="totals"><div><span>索引张量</span><b>' +
    compact(h.weights) +
    "</b></div><div><span>读取元数据</span><b>" +
    Math.round(total / 1024) +
    " KiB</b></div></div>" +
    '<div class="traceLimit">' +
    (h.structureOnly
      ? locale.en()
        ? "Module hierarchy only. No reliable execution order."
        : "仅显示模块层级，执行顺序未知。"
      : locale.en()
        ? "Dotted paths are estimates. Playback requires an execution trace."
        : "点线为推断路径。播放需要执行记录。") +
    (h.uncertain?.length
      ? "<br>" +
        (locale.en() ? "Unverified" : "未确认") +
        " · " +
        esc(h.uncertain.join(" / "))
      : "") +
    "</div>" +
    (h.inventory
      ? "<p>" +
        (locale.en()
          ? "Groups follow the selected file’s parameter paths. Shapes are parameter shapes. Activations and call order are unavailable."
          : "按所选文件的参数路径分组。卡片显示子模块数或首个参数的形状。缺少执行证据，无法显示激活和调用顺序。") +
        "</p>"
      : "<p>模块来自权重目录。连线和维度按" +
        (h.source ? "源码、" : "") +
        "配置及结构规律推断，未运行模型。</p>" +
        '<div class="note">B 为批次，T 为时间步，S 为序列长度。T′ 表示降采样后的时间步。图中使用概念维度，省略变形、分块和缓存细节。</div>') +
    (h.languageOutput
      ? '<p class="note">图示一次前向传播，到词表分数为止。生成时会用新词元继续解码。</p>'
      : "") +
    "</section>" +
    route +
    (h.sections.length
      ? "<section><h3>选择要展开的层</h3>" +
        h.sections
          .map((s) => {
            const n = callNodes.get(
              architecture.mods[s.module]?.instances[0]?.id,
            );
            if (!n) return "";
            return (
              "<h4>" +
              esc(s.title) +
              '</h4><div class="steps">' +
              n.children
                .map(
                  (k, i) =>
                    '<button data-repeat="' +
                    k.id +
                    '">' +
                    (i + 1) +
                    "</button>",
                )
                .join("") +
              "</div>"
            );
          })
          .join("") +
        "</section>"
      : "") +
    '<section class="hf-info"><h3>分析依据</h3>' +
    row("版本", String(h.revision).slice(0, 10)) +
    row("目录", h.file) +
    (h.inventory
      ? ""
      : row(
          "源码线索",
          h.source
            ? h.linked + " / " + E.length + " 个节点"
            : "未匹配，按结构推断",
        )) +
    "<details><summary>查看读取记录</summary>" +
    h.audit
      .map(
        (x) =>
          '<p class="note">' + esc(x.url) + " · " + compact(x.bytes) + " B</p>",
      )
      .join("") +
    '</details><button class="wide" id="saveHF">保存静态结构 JSON</button></section>'
  );
}
function hubEvidence(e) {
  const location = e.src.join(":");
  const excerpt = D.lines?.[location];
  const url = D.hf.sourceMap?.[e.src[0]] || D.hf.source;
  const detail = [...(e.guards || []), e.predicate].filter(Boolean).join(" · ");
  const meaning = e.gap
    ? locale.en()
      ? "Unresolved producer. No path through this operation."
      : "此处的值无法静态确定，路径在这里断开。"
    : e.parameterKey
      ? (locale.en() ? "Parameter reference · " : "参数引用 · ") +
        e.parameterKey
      : e.unbound
        ? (locale.en() ? "Source only · " : "仅源码可见 · ") + e.unbound
        : e.alternatives
          ? locale.en()
            ? "Choose one path"
            : "互斥路径，按条件选取"
          : e.opaque
            ? locale.en()
              ? "Call site only. Internals unresolved."
              : "仅定位到调用，内部计算未解析。"
            : "";
  let anchor = "";
  if (
    excerpt &&
    /^https:\/\/(raw\.githubusercontent\.com|huggingface\.co)\//.test(url)
  ) {
    const link = url
      .replace(
        /^https:\/\/raw\.githubusercontent\.com\/([^/]+\/[^/]+)\//,
        "https://github.com/$1/blob/",
      )
      .replace("/raw/", "/blob/");
    anchor =
      '<a target="_blank" rel="noreferrer noopener" href="' +
      esc(link + "#L" + e.src[1]) +
      '">查看对应源码 ↗</a>';
  }
  return (
    '<div class="hf-evidence"><b>' +
    (excerpt ? "源码线索 · " + esc(location) : "静态推断") +
    "</b>" +
    (excerpt ? '<pre class="source">' + esc(excerpt) + "</pre>" + anchor : "") +
    "<p>" +
    esc(
      [meaning, detail, e.explain].filter(Boolean).join(" · ") ||
        (locale.en()
          ? "Inferred dependency. No captured activations."
          : "静态依赖，未采集激活值。"),
    ) +
    "</p></div>"
  );
}

function comparisonJump(i, text) {
  const id = leaves[i]?.id;
  return id == null
    ? "<span>" + esc(text) + "</span>"
    : '<button class="cmpJump" data-reveal="' +
        id +
        '">' +
        esc(text) +
        "</button>";
}
function comparisonPanel(r) {
  const en = locale.en(),
    rate = (n, d) => (d ? ((100 * n) / d).toFixed(2) + "%" : "—");
  const items = (pairs, label) =>
    !pairs.length
      ? ""
      : '<details class="cmpDiff"><summary>' +
        label +
        " · " +
        pairs.length +
        "</summary>" +
        pairs
          .slice(0, 100)
          .map(
            ([a, b]) =>
              "<div>" +
              comparisonJump(r.indices[b] ?? r.indices[a], a + " → " + b) +
              "</div>",
          )
          .join("") +
        "</details>";
  return (
    '<div class="cmp"><strong>' +
    (en ? "CPU Forward · random weights" : "CPU Forward · 随机初始化") +
    "</strong><div>" +
    esc(r.inputs.map((s) => s.join("×")).join(" + ")) +
    '</div><div class="cmpRates">' +
    [
      [en ? "Matched" : "一致", r.tp],
      [en ? "Extra" : "错连", rate(r.fp, r.tp + r.fp)],
      [en ? "Missing" : "漏连", rate(r.fn, r.tp + r.fn)],
    ]
      .map(([k, v]) => "<span>" + k + "<b>" + v + "</b></span>")
      .join("") +
    "</div>" +
    (en
      ? "Leaf calls and selected functions. Static paths may include inactive branches."
      : "按叶子模块和部分函数对照。静态图保留未走分支。") +
    (r.observedElsewhere?.length
      ? "<div>" +
        (en ? "Seen at other input sizes · " : "其他输入下已执行 · ") +
        r.observedElsewhere.length +
        "</div>"
      : "") +
    items(r.staticOnly, en ? "Static only · locate" : "仅静态 · 点击定位") +
    items(r.forwardOnly, en ? "Forward only" : "仅 Forward") +
    "</div>"
  );
}
function sourceInspection(n) {
  const c = C[n.call],
    r = D.hf.comparison,
    en = locale.en(),
    e = E[n.start];
  let s = "";
  if (c?.iterationSpans?.length) {
    s +=
      '<div class="cmp"><strong>' +
      esc(c.containers.join(" + ")) +
      '</strong><div class="cmpSteps">' +
      c.iterationSpans
        .map(([lo, hi], j) =>
          lo < hi
            ? comparisonJump(
                lo,
                (en ? "Step " : "第 ") + (j + 1) + (en ? "" : " 轮"),
              )
            : "",
        )
        .join("") +
      "</div></div>";
  }
  if (n.len !== 1) return s;
  const v = e.verification;
  const type = e.parameterless
    ? en
      ? "Weight-free layer"
      : "无参数层"
    : e.functional
      ? en
        ? "Functional operation"
        : "函数式算子"
      : "";
  if (type)
    s +=
      '<div class="note">' +
      type +
      " · " +
      esc(e.moduleType || e.op) +
      "</div>";
  if (!v || !r) return s;
  const fmt = (t) => t.map((d) => d.join(" × ") || "scalar").join(" / ");
  return (
    s +
    '<div class="cmp"><strong>' +
    esc(v.label) +
    "</strong><div>" +
    (v.shapes
      ? (en ? "CPU output · " : "CPU 输出 · ") +
        esc(fmt(v.shapes)) +
        "<br>" +
        (en ? "Matched dependencies · " : "吻合的输入依赖 · ") +
        v.confirmed
      : en
        ? "Not observed for this input"
        : "本次输入未经过") +
    "</div>" +
    (v.parents || [])
      .map((x) => comparisonJump(r.indices[x], "← " + x))
      .join("") +
    "</div>"
  );
}
function edgeComparison(edge) {
  const en = locale.en(),
    a = nodes.get(edge.a),
    b = nodes.get(edge.b);
  const src = a?.len === 1 && E[a.start].verification?.label;
  const dst = b?.len === 1 && E[b.start].verification;
  const label =
    src && dst?.parents?.includes(src)
      ? en
        ? "Observed CPU dependency"
        : "CPU 已观察到这条依赖"
      : src &&
          dst &&
          D.hf.comparison.staticOnly.some(
            ([x, y]) => x === src && y === dst.label,
          )
        ? en
          ? "Static only for this input"
          : "本次输入未经过此依赖"
        : en
          ? "Static path · expand to inspect leaf calls"
          : "静态路径 · 展开查看叶子调用对照";
  return '<div class="traceLimit">' + label + "</div>";
}

function probePanel(p) {
  const en = locale.en();
  const messages = {
    ok: ["Forward 已完成", "Forward completed"],
    version: [
      "已安装版本不符合仓库声明",
      "Installed version conflicts with repository",
    ],
    mismatch: ["参数清单不匹配", "Checkpoint mismatch"],
    "no-entry": ["未匹配到 Forward 入口", "No matched Forward entry"],
    framework: ["框架暂不支持", "Unsupported framework"],
    isolation: ["隔离环境不可用", "Isolation unavailable"],
    "runtime-failed": ["运行环境失败", "Runtime failed"],
    dependency: [
      "依赖缺失或定义不支持",
      "Missing dependency or unsupported definition",
    ],
    inputs: ["未找到可运行的输入", "Input search failed"],
    constructor: ["构造参数不足或实例化失败", "Could not instantiate model"],
    budget: ["超出资源上限", "Resource limit"],
    timeout: ["校验超时", "Timed out"],
  };
  const label = (messages[p.status] || [
    "无法完成校验",
    "Verification unavailable",
  ])[+en];
  const line = (k, v) =>
    v ? "<div>" + esc(k) + " · " + esc(v) + "</div>" : "";
  return (
    '<details class="probeInfo" ' +
    (p.status === "ok" ? "" : "open") +
    "><summary>" +
    esc(label) +
    (p.versionWarnings?.length
      ? en
        ? " · Version differs"
        : " · 版本有差异"
      : "") +
    "</summary>" +
    line(
      en ? "Runtime" : "运行环境",
      [
        p.python ? "Python " + p.python : "",
        p.torch ? "PyTorch " + p.torch : p.framework,
      ]
        .filter(Boolean)
        .join(" / "),
    ) +
    line(en ? "Version mismatch" : "版本不符", p.versionWarnings?.join(", ")) +
    line(en ? "Declared" : "依赖声明", p.requirements?.join(", ")) +
    line(en ? "Imported" : "源码导入", p.imports?.join(", ")) +
    line(en ? "Isolation" : "隔离", p.isolation) +
    line(en ? "State tensors matched" : "参数与缓冲区匹配", p.matched) +
    line(en ? "Mismatches" : "不匹配", p.mismatches) +
    line(
      en ? "Inferred arguments" : "推导的构造参数",
      p.arguments?.join(", "),
    ) +
    line(en ? "Input attempts" : "尝试输入", p.inputAttempts) +
    (p.names || [])
      .map((k, i) => line(k, p.dtypes[i] + " " + p.inputs[i].join(" × ")))
      .join("") +
    line(en ? "Reason" : "提示", p.reason) +
    (p.status === "ok"
      ? ""
      : en
        ? "Static view retained. No accuracy score."
        : "保留静态结果，不计算准确率。") +
    "</details>"
  );
}
