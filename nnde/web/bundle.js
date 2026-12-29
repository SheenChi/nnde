(() => {
  // Demo assets enter through the same loader and worker as local files.
  const examples = new Map();
  $("tryTorch").onclick = () => {
    if (!examples.has("torchDemo")) {
      const doc = JSON.parse($("torchDemo").textContent);
      check(doc);
      records.push(doc);
      examples.set("torchDemo", records.length - 1);
      options();
    }
    selectFile(examples.get("torchDemo"));
  };
  async function example(id, name, text, autoRun) {
    if ($("import").disabled) return;
    const prior = examples.get(id);
    if (prior != null) selectFile(prior);
    else {
      const bytes = Uint8Array.from(atob($(id).textContent), (c) =>
        c.charCodeAt(0),
      );
      const file = new File([bytes], name);
      await read(file);
      if (!runtime.isActive(file)) return;
      examples.set(id, records.length - 1);
    }
    runtime.startManual([text], autoRun);
  }
  $("example").onclick = () =>
    example(
      "demoBytes",
      "GatedResidual.onnx",
      "[[-2,1,-1,2],[0,3,-3,4]]",
      false,
    );
  $("preview").onclick = $("explore").onclick = () =>
    example("layerBytes", "GatedBlocks.onnx", "[[1,-2,0.5,3,-1,0,2,1]]", true);
})();
// A bundle supplies the same two local files as the ordinary import UI.
// Keep it separate from parsing, grouping and the execution worker.
(async function openBundle() {
  const model = $("modelBytes");
  if (!model.textContent) return;
  const title = model.dataset.title;
  const card = $("landing").firstElementChild;
  const heading = card.querySelector("h1");
  const caption = card.querySelector("p");
  const original = [heading.textContent, caption.textContent];
  heading.textContent = title;
  caption.textContent = "正在加载内置模型和输入，随后将在本机推理…";
  document.title = title + " · Dataflow Explorer";
  const controls = [
    $("choose"),
    $("tryTorch"),
    $("example"),
    $("explore"),
    $("preview"),
    $("import"),
    $("hubChoose"),
  ];
  controls.forEach((b) => (b.disabled = true));
  function unpack(tag, name) {
    const encoded = tag.textContent;
    tag.remove();
    if (Uint8Array.fromBase64)
      return new File([Uint8Array.fromBase64(encoded)], name);
    const parts = [];
    for (let i = 0; i < encoded.length; i += 65536) {
      const chunk = atob(encoded.slice(i, i + 65536));
      const bytes = new Uint8Array(chunk.length);
      for (let j = 0; j < chunk.length; j++) bytes[j] = chunk.charCodeAt(j);
      parts.push(bytes);
    }
    return new File(parts, name);
  }
  try {
    await new Promise((resolve) => setTimeout(resolve, 0));
    const file = unpack(model, title + ".onnx");
    const input = unpack(
      $("inputBytes"),
      $("inputBytes").dataset.label + ".npz",
    );
    $("import").disabled = false;
    await read(file);
    runtime.startBundle(file, input);
  } catch (e) {
    notify("加载内置示例失败 · " + e.message);
  } finally {
    controls.forEach((b) => (b.disabled = false));
    [heading.textContent, caption.textContent] = original;
  }
})();
