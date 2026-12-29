// Presentation strings never enter a trace or a grouping key.
const locale = (() => {
  const catalog = {
    模型示例: "Examples",
    "离线记录 · 无需下载权重": "Offline records · no weights required",
    "点「开始调试」或选中算子，按 [ 和 ] 查看上一步和下一步。用「来源」和「流向」沿张量依赖跳转。切换输入、输出端口可查看不同分支。ONNX 重跑后，数值对比以同一模型上次成功的推理为准。":
      "Choose Start debugging or select an operation. Use [ and ] to step back and forward. Follow From and To for tensor dependencies. Switch ports to inspect branches. ONNX comparisons use the last successful run of the same model.",
    在模型结构图上看数据流: "See how data flows through a model",
    "从输入到输出，跟随数据经过每一层。展开任意模块，查看内部计算和张量变化。":
      "Follow an input to the output. Expand a module in place to see its operations and how the tensors change.",
    "运行 ONNX 示例": "Run ONNX example",
    "查看 PyTorch 记录": "Explore PyTorch trace",
    "HF · 仅参数结构": "HF · parameter tree",
    浏览器静态解析: "Browser only",
    分析仓库: "Analyze repository",
    "校验静态图 · CPU Forward": "Verify static graph · CPU Forward",
    "在本机隔离进程执行仓库中的模型定义。只对可信仓库启用。自动构造输入和随机权重，不安装依赖。":
      "Runs model definitions from the repository in an isolated local process. Enable only for trusted sources. Uses synthetic inputs and random weights. No dependency installation.",
    分析并校验: "Analyze and verify",
    仅从配置和索引推断结构: "Infer structure from config and index",
    "只读参数目录，不执行模型": "Read tensor names and shapes only",
    选择权重文件: "Select a checkpoint",
    打开参数结构: "Open parameter tree",
    索引策略: "Index policy",
    严格追踪: "Strict",
    模拟分散: "Simulate spread",
    模拟集中: "Simulate compact",
    布尔选择序列: "Boolean choices",
    "可选，如 01": "Optional, e.g. 01",
    "默认在未知值处停止。模拟会指定未知浮点分数的 Top-K、Argmax 和 Max 索引。0 和 1 依次指定未知布尔值，路径仅在所选条件下成立。":
      "Strict stops at unknown values. Simulation supplies Top-K, Argmax and Max indices for unknown floating scores. Each 0 or 1 supplies one unknown boolean. The resulting path is conditional.",
    隐藏维度: "Hidden dimensions",
    部分追踪: "Partial trace",
    停止点: "Stopped",
    等待实际值: "Needs values",
    图像掩码: "Pixel mask",
    配对相似度: "Pair similarity",
    加权汇合: "Weighted merge",
    专家路由: "Expert routing",
    路由统计: "Router statistics",
    路由打分: "Router scores",
    路由未确认: "Unknown routing",
    路由选择: "Select",
    候选专家: "Candidate experts",
    专家命中与权重: "Expert selection and weights",
    专家: "Expert",
    按索引分发: "Dispatch",
    选取视觉特征: "Select visual features",
    池化与相似度细节: "Pooling and similarity details",
    序列拼接: "Join sequences",
    关键点检测: "Keypoint detection",
    描述子提取: "Descriptors",
    提取单通道: "Extract channel",
    骨干网络: "Backbone",
    多尺度特征融合: "Multi-scale fusion",
    相对预测头: "Relative head",
    度量预测头: "Metric head",
    文本嵌入: "Text embeddings",
    掩码来源: "Mask source",
    归一化顺序: "Norm order",
    池化方式: "Pooling method",
    特征投影: "Feature projection",
    跨模块顺序: "Module order",
    投影内部结构: "Projection internals",
    模态汇合方式: "Modality fusion",
    条件残差: "Conditional skip",
    交叉注意力来源: "Cross-attention source",
    多路投影来源: "Projection input",
    小型初始化向量已转至: "Small initialized vectors moved to",
    控制: "Control",
    分块归属: "Chunk mapping",
    整理特征: "Pack features",
    截取与时间合并: "Trim & merge frames",
    时间合并: "Merge frames",
    特征注入: "Feature fusion",
    卷积前端: "Conv frontend",
    注意力加权: "Attention weighting",
    查看推断路径: "Inferred path",
    残差: "Skip",
    "投影与 ReLU": "Linear + ReLU",
    "投影与 Sigmoid": "Linear + Sigmoid",
    "投影与 Softmax": "Linear + Softmax",
    返回首页: "Home",
    "从输入到输出，看懂模型": "Follow the data through your model",
    "在同一张图上展开模块，跟踪分支和残差，查看每一步的张量形状与数值。":
      "Expand modules, follow branches and residuals, and inspect shapes and values on one graph.",
    运行分层示例: "Run interactive demo",
    返回当前模型: "Back to model",
    "可拖入本地文件，解析和推理均在浏览器中完成。":
      "Drop a local file here. Parsing and inference stay in your browser.",
    分层示例: "Inside a gated network",
    "重复块 × 3": "Block × 3",
    "点击 ＋ 展开模块，选择连线查看实测值":
      "Use + to expand, then select a link to see values.",

    池化与投影: "Pool & project",
    "合成输入 · 无权重前向，仅记录本次路径与形状，无激活值。":
      "Synthetic input. Weight-free execution records the path and shapes only. No activation values.",
    投影实测: "projection produced",
    个占位符: "placeholder tokens",
    本机未注册: "No local implementation for",
    "。请安装可信模型库并用 --library 指定本地模块，或选择静态结构。":
      ". Register a trusted local model with --library or use static analysis.",
    "请使用 https://huggingface.co/组织/模型 或 组织/模型":
      "Use https://huggingface.co/owner/model or owner/model",
    无效模型类名: "Invalid model class",
    "缺少 model_type，无法选择本地实现":
      "Cannot select an implementation without model_type",
    "存在实体参数，停止无权重追踪":
      "Found materialized parameters. Trace stopped.",
    "模型没有唯一可用的 forward 入口": "No unambiguous forward entry point",
    文本长度超过: "Token count exceeds",
    该编码器要求: "Required number of frames:",
    "帧，请清空帧数或输入": "frames. Clear the length or enter",
    该入口不接受有效长度掩码: "This model does not accept a length mask",
    "该入口没有音频特征，请清空音频长度":
      "No audio features expected. Clear the audio length.",
    无法确定: "Cannot determine",
    占位符数量: "placeholder count",
    未返回单个序列: "did not return a single sequence",
    无法自动构造输入: "Cannot synthesize inputs for",
    "超过 100000 个事件，未生成不完整的图":
      "The trace exceeds 100,000 events. No partial graph was generated.",
    未捕获全部返回值: "Some outputs were not captured",
    另一条追踪任务正在运行: "Another trace is running",
    "追踪超时，已结束工作进程": "Timed out. The worker was stopped.",
    追踪进程退出: "Trace worker exited",
    "只允许 Hugging Face 配置": "Only Hugging Face configs are allowed",
    "配置超过 2 MiB": "Config exceeds 2 MiB",
    长度必须是整数: "Length must be an integer",
    需要在: "must be between",
    到: "and",
    之间: "",
    步骤说明: "Step guide",
    示例输入: "Sample input",
    项目全图: "Project",
    模型模块: "Module",
    函数: "Function",
    输入: "Input",
    算子: "Operator",
    运算组: "Operations",
    重复调用: "Repeated calls",
    跨层连接: "Skip connection",
    格式转换: "Conversion",
    数组处理: "Array operation",
    融合调用: "Fused call",
    "请选择由 nnde 生成的 v2 JSON 记录": "Choose a v2 JSON trace from nnde",
    "无效的 Forward 形状记录": "Invalid forward shapes",
    "无效调用 #": "Invalid call #",
    "无效事件 #": "Invalid event #",
    无效张量: "Invalid tensor",
    位置与掩码: "Position & mask",
    生成掩码: "Build mask",
    次调用: "calls",
    项: "items",
    "仅元数据 ·": "Metadata only ·",
    空张量: "Empty tensor",
    未保存切片: "No slice saved",
    全景采样: "Sample",
    张量切片: "Tensor slice",
    看切片: "Show slice",
    看全景: "Show sample",
    预览数值: "Preview values",
    "正在解析…": "Parsing…",
    "导入失败 ·": "Import failed ·",
    "打开 ONNX / JSON": "Open ONNX / JSON",
    拼接与重排: "Concatenate and reshape",
    拼接张量: "Concatenate",
    批归一化: "Batch norm",
    层归一化: "Layer norm",
    卷积: "Convolution",
    矩阵乘加: "Matmul + add",
    全局平均池化: "Global average pool",
    最大池化: "Max pool",
    池化: "Pooling",
    一维卷积: "1D convolution",
    二维卷积: "2D convolution",
    三维卷积: "3D convolution",
    线性变换: "Linear map",
    截断负值: "ReLU",
    "GELU 激活": "GELU",
    "映射到 0 到 1": "Sigmoid",
    计算概率分布: "Softmax",
    逐元素相加: "Add",
    逐元素相乘: "Multiply",
    逐元素相减: "Subtract",
    逐元素相除: "Divide",
    沿已有维度拼接: "Concatenate",
    沿新维度堆叠: "Stack",
    调整视图: "View",
    重排形状: "Reshape",
    交换两个维度: "Transpose",
    调整维度顺序: "Permute",
    截取一段: "Slice",
    选取指定位置: "Select",
    求和: "Sum",
    计算均值: "Mean",
    矩阵乘法: "Matmul",
    批量矩阵乘法: "Batched matmul",
    "移除长度为 1 的维度": "Squeeze",
    插入一个维度: "Unsqueeze",
    自适应平均池化: "Adaptive avg pool",
    上采样: "Upsample",
    查找嵌入向量: "Embedding lookup",
    多头注意力: "Multi-head attention",
    注意力计算: "Attention",
    创建全零张量: "Zeros",
    按原形状创建零张量: "Zeros like",
    分配张量空间: "Allocate",
    复制张量: "Copy",
    分离梯度: "Detach",
    数组转为张量: "Array to tensor",
    张量转为数组: "Tensor to array",
    生成正态随机数: "Normal sample",
    长短期记忆网络: "LSTM",
    "Transformer 编码层": "Transformer layer",
    "Transformer 编码器": "Transformer encoder",
    流向: "To",
    来自: "From",
    其他层: "Other layers",
    重复执行: "Repeat",
    次: "times",
    第: "No.",
    输入数据: "Input data",
    模型输入: "Model input",
    按掩码融合嵌入: "Masked fusion",
    计算示意: "Illustration",
    个静态节点: "static nodes",
    "源码线索 · L": "Source · L",
    结构推断: "Inferred structure",
    点击展开这组调用: "Expand these calls",
    个算子: "operators",
    层: "layers",
    "选择调用 · 共": "Choose call ·",
    个重复单元: "repeated units",
    "个模块 ·": "modules ·",
    个权重条目: "weights",
    "静态推断 · 未加载完整权重": "Inferred · No weights loaded",
    个模块: "modules",
    个事件: "events",
    "份张量 ·": "tensors ·",
    收起: "Collapse",
    原位展开: "Expand here",
    输出: "Output",
    起止: "Boundary",
    全图位置: "In context",
    返回总览: "Overview",
    残差候选: "Possible residual",
    注意力: "Attention",
    重复块: "Block",
    分支: "Branch",
    汇合: "Merge",
    自动识别: "Detected patterns",
    更多结果: "More results",
    模型总览: "Overview",
    个节点: "nodes",
    初始化器元素: "Initializer elements",
    模型参数量: "Parameters",
    推断模块: "Inferred modules",
    注册模块: "Registered modules",
    "按导出路径和算子结构推断层级。初始化器按名称去重，包含缓冲区。":
      "Hierarchy inferred from exported paths and operators. Counts include buffers and use initializer names.",
    分支内的模型调用: "Calls by branch",
    "图中的层名可直接点击，默认展开该分支的首次调用。也可以选择下方编号。":
      "Select a layer to inspect its first call in this branch, or pick a call number below.",
    张量连线: "Tensor edge",
    "此路径是目录容器。选择子模块查看推断的计算过程。":
      "This path is a container. Select a child to explore its inferred operations.",
    "本次没有捕获独立调用。选择子模块查看它的计算。":
      "No separate call was captured. Choose a child to inspect its operations.",
    "以下为标准注意力的等价运算。实际内核可能融合步骤，未展开可选掩码及缓存。":
      "Equivalent attention operations. Kernels can fuse steps. Optional masks and caches are omitted.",
    "根据 ONNX 路径或拓扑推断。计数包含引用的初始化器。":
      "Inferred from ONNX paths or topology. Includes referenced initializers.",
    "−　收起这一层": "− Collapse layer",
    "＋　原位展开": "＋ Expand here",
    取消追踪: "Stop tracing",
    追踪张量: "Trace tensor",
    传递的张量: "Tensors on this edge",
    上游: "Upstream",
    末端张量: "Final tensors",
    下游及模型输出: "Downstream and outputs",
    其余: "Remaining",
    份: "more",
    推断尺寸: "Inferred shape",
    尺寸: "Shape",
    类型: "Type",
    最小: "Min",
    均值: "Mean",
    最大: "Max",
    非有限值: "Non-finite",
    产生于: "Produced by",
    位置: "Location",
    计算参数: "Arguments",
    在图中定位产生它的运算: "Locate producer",
    模块结构: "Module tree",
    步: "steps",
    重播: "Replay",
    继续: "Resume",
    播放数据流: "Play flow",
    路同级: "parallel paths",
    依赖讲解: "Data flow",
    级: "levels",
    暂停: "Pause",
    无匹配层: "No matching layers",
    权重条目: "Weights",
    模块参数量: "Parameters",
    直接子模块: "Child modules",
    共享路径: "Shared paths",
    权重与缓冲区: "Weights & buffers",
    未读形状: "Shape unavailable",
    缓冲区: "Buffer",
    参数: "Parameter",
    "调用与运算 ·": "Calls & operations ·",
    标量: "Scalar",
    音频有效长度: "Valid audio length",
    有效: "valid",
    "· 前向形状": "· Forward shapes",
    模型入口: "Model entry",
    按掩码融合: "Masked fusion",
    "残差候选 ·": "Possible residual ·",
    "同层首个输出 ·": "First output ·",
    "Forward · 模块形状": "Forward · Module shapes",
    "无权重前向 ·": "Weight-free forward ·",
    "使用合成输入，记录本次路径和形状，不包含激活值。":
      "Synthetic input. Only this path and its shapes were recorded. No activations.",
    本次追踪信息: "Trace details",
    构建与追踪: "Build and trace",
    秒: "s",
    "· 进程峰值": "· Peak memory",
    含启动与读取配置: "Including startup and config",
    版本: "Revision",
    本地配置: "Local config",
    "保存追踪 JSON": "Save trace JSON",
    输入词元: "Token IDs",
    解码器词元: "Decoder IDs",
    图像像素: "Pixels",
    输入采样值: "Samples",
    输入特征: "Features",
    特征掩码: "Feature mask",
    注意力掩码: "Attention mask",
    位置编号: "Position IDs",
    分段编号: "Segment IDs",
    输入嵌入: "Input embedding",
    解码: "Decoder",
    编码: "Encoder",
    共享模块: "Shared module",
    "层 ·": "layers ·",
    残差相加: "Residual add",
    拓扑候选: "Topology match",
    堆叠张量: "Stack",
    调整轴顺序: "Transpose",
    准备输入张量: "Prepare inputs",
    归一化与点积: "Norm & dot product",
    "Softmax 归一化": "Softmax",
    调整张量布局: "Reformat",
    多组卷积: "Conv groups",
    卷积与池化: "Conv & pool",
    卷积特征提取: "Conv features",
    顺序模块: "Sequential",
    标记替换位置: "Mask positions",
    构造掩码: "Build mask",
    旋转位置编码: "Rotary embedding",
    位置嵌入: "Position embedding",
    词表投影: "Vocab projection",
    分类投影: "Classifier",
    音频编码: "Audio encoder",
    视觉编码: "Vision encoder",
    文本解码: "Text decoder",
    文本编码: "Text encoder",
    视觉特征投影: "Vision projection",
    文本特征投影: "Text projection",
    图像分块嵌入: "Patch embedding",
    词元嵌入: "Token embedding",
    特征嵌入: "Feature embedding",
    "RMS 归一化": "RMS norm",
    归一化: "Norm",
    "查询投影 Q": "Query Q",
    "键投影 K": "Key K",
    "值投影 V": "Value V",
    输出投影: "Output projection",
    门控投影: "Gate projection",
    上行投影: "Up projection",
    下行投影: "Down projection",
    交叉注意力: "Cross-attention",
    自注意力: "Self-attention",
    前馈网络: "Feed-forward",
    特征编码: "Encoder",
    序列解码: "Decoder",
    卷积提取: "Convolution",
    输入预处理: "Preprocess",
    合并分支: "Merge",
    线性投影: "Linear projection",
    等价计算示意: "Equivalent operations",
    静态推断: "Inferred",
    "Meta 前向": "Meta forward",
    "ONNX 推理": "ONNX run",
    "ONNX 图定义": "ONNX graph",
    运行记录: "Recorded run",
    组: "Group",
    线性: "Linear",
    前馈: "FFN",
    无后续引用: "No consumer",
    路汇合: "inputs",
    路分支: "branches",
    支路: "Side",
    "次调用 ·": "calls ·",
    传出: "Forwarded",
    "· 返回": "· Returns",
    等: "of",
    "定位重复组 ·": "Go to group ·",
    "定位首层 ·": "Go to first layer ·",
    "▶ 重新推理": "▶ Run again",
    "▶ 运行推理": "▶ Run inference",
    手填: "Manual",
    形状: "Shape",
    "· 从文件读取实际维度": "· Read shape from file",
    "可复现的随机浮点数 · −1 到 1": "Seeded floats · −1 to 1",
    "全零 / 空字符串": "Zero / empty string",
    "此模型无需输入。": "No inputs required.",
    "个输入 ·": "inputs ·",
    个输出: "outputs",
    取消推理: "Cancel run",
    "关闭 ×": "Close ×",
    "本次未更新，仍显示上次结果。": "No update. Showing previous results.",
    "未生成结果。": "No results.",
    "需要内嵌权重的单文件 ONNX。当前文件引用了外部权重。":
      "Use a single ONNX file with embedded weights. This model references external weights.",
    "模型文件达到 2 GiB，无法在浏览器中保留全部中间张量。":
      "The file is at least 2 GiB. The browser cannot retain all intermediate tensors.",
    "正在检查输入…": "Checking inputs…",
    "无法启动 WebAssembly，请尝试新版 Chrome 或 Edge。":
      "WebAssembly failed to start. Try a recent Chrome or Edge.",
    "推理引擎无法执行该图，请检查输入形状、算子集版本和浏览器可用内存。错误码":
      "Inference failed. Check input shapes, opset and memory. Error code",
    "推理完成 ·": "Inference complete ·",
    "份张量 · 点算子或连线查看数值":
      "tensors · Select an operator or edge to see values",
    "内置输入 ·": "Bundled input ·",
    "从输入开始 →": "Start at input →",
    "首个参数层 ·": "First parameter layer ·",
    "其他相邻算子 ·": "Other neighbors ·",
    "▶　提供输入，运行推理": "▶ Run with inputs",
    "当前为静态结构。推理后可查看各算子实测值。":
      "Static graph. Run inference to inspect values.",
    传递: "Transferred",
    模型输出: "Model output",
    "· 无数据": "· No data",
    可选端口未连接: "Optional port disconnected",
    "参数 ·": "Parameter ·",
    实测张量: "Measured tensors",
    "次 · CPU": "· CPU",
    个值: "values",
    "请输入公开模型主页地址或组织名/模型名":
      "Enter a public model URL or owner/model",
    仓库未允许仅读取文件头:
      "The repository does not support header-only requests",
    元数据文件过大: "Metadata too large",
    "读取模型配置和文件清单…": "Reading config and file list…",
    "无法读取 config.json，请检查公开模型地址、网络和访问权限。":
      "Cannot read config.json. Check the URL, network and access.",
    "model.safetensors · 仅文件头": "model.safetensors · Header only",
    "读取权重目录并静态分析公开源码…":
      "Reading index and analyzing public source…",
    "未找到可读的权重索引或 Safetensors 文件头。只有配置无法恢复模块路径，已停止，未加载权重。":
      "No readable index or Safetensors header. Configuration alone cannot resolve module paths. No weights loaded.",
    "追踪 Forward": "Trace forward",
    加载结构图: "Load graph",
    "读取配置，在本机追踪合成输入…":
      "Reading config and tracing a synthetic input locally…",
    本机追踪失败: "Local trace failed",
    "Hugging Face · 静态结构": "Hugging Face · Static graph",
    索引张量: "Indexed tensors",
    读取元数据: "Metadata read",
    "模块来自权重目录。连线和维度按":
      "Module paths come from the weight index. Edges and shapes are inferred from ",
    "源码、": "source, ",
    "配置及结构规律推断，未运行模型。":
      "configuration and structural patterns. The model has not run.",
    "B 为批次，T 为时间步，S 为序列长度。T′ 表示降采样后的时间步。图中使用概念维度，省略变形、分块和缓存细节。":
      "B is batch size, T time, S sequence length and T′ downsampled time. Shapes omit reshaping, chunking and cache details.",
    "图示一次前向传播，到词表分数为止。生成时会用新词元继续解码。":
      "One forward pass ends at vocabulary scores. Generation continues with new tokens.",
    选择要展开的层: "Choose a layer",
    分析依据: "Evidence",
    目录: "Index",
    源码线索: "Source matches",
    "未匹配，按结构推断": "No match. Inferred from structure.",
    查看读取记录: "Inspect requests",
    "保存静态结构 JSON": "Save graph JSON",
    "查看对应源码 ↗": "View source ↗",
    "源码线索 ·": "Source ·",
    "连线表示推断的主数据流，未采集激活值。":
      "Main flow is inferred. No activations recorded.",
    分发给: "feeds",
    路数据进入: "inputs into",
    同一张量: "Tensor",
    经直连和变换两条路径进入: "reaches both paths into",
    "两路从 #": "Paths from #",
    "分出，短路含一次投影，在加法处汇合":
      "split. The shortcut includes a projection and rejoins at addition.",
    融合算子: "Fused operator",
    "矩阵乘法 → Softmax → 矩阵乘法": "Matmul → Softmax → Matmul",
    "· 运算组": "· Operation group",
    "权重目录为空或超过 60,000 个条目":
      "Empty or oversized index (60,000 entries max)",
    音频: "Audio ",
    视觉: "Vision ",
    权重目录层级或路径异常: "Invalid weight path or hierarchy",
    "模型目录超过 40,000 个模块，请缩小到单个子模型":
      "More than 40,000 modules. Choose a submodel.",
    配置路径: "Config path",
    编码层: "Encoder layer",
    解码层: "Decoder layer",
    重复层: "Repeated layer",
    "静态图过大，暂不支持超过 45,000 个图节点":
      "Static graph exceeds 45,000 nodes",
    符号维度: "Symbolic shape",
    静态分析: "Static analysis",
    "标准注意力的等价计算示意。实际内核可能融合步骤，未包含可选掩码与缓存分支。":
      "Equivalent attention. Kernels can fuse steps. Optional masks and caches omitted.",
    "Attention 计算": "Attention",
    "Q × Kᵀ · 缩放": "Q × Kᵀ · Scale",
    "加权求和 × V": "Weighted sum × V",
    "个查询头 ·": "query heads ·",
    "个 KV 头": "KV heads",
    "依照双归一化 Transformer 结构推断的残差。":
      "Residual inferred from a dual-norm Transformer.",
    特征提取: "Feature extraction",
    位置编码相加: "Add positions",
    特征: "Features",
    "词元向量与位置向量相加，按嵌入路径推断。":
      "Token and position vectors added based on embedding paths.",
    特征汇合: "Feature merge",
    "根据掩码将编码特征写入嵌入序列的对应位置。":
      "Insert encoded features at masked positions in the sequence.",
    "检测到多路输入，具体合并方式未知。":
      "Multiple inputs detected. Unknown merge operation.",
    共享嵌入输出投影: "Shared output projection",
    "由因果语言模型结构推断，可能与输入词嵌入共享权重。":
      "Inferred causal LM head. May share input embedding weights.",
    没有可展开的模块路径: "No expandable module path",
    "HF · 静态推断": "HF · Inferred",
    "无效的 NPY 文件": "Invalid NPY",
    "NPY 头部无效": "Invalid NPY header",
    "需要 C 顺序的 NPY": "Use a C-order NPY",
    "NPY 类型": "NPY dtype",
    与所需类型: "expected",
    "不一致，请使用小端数组": ". Use a little-endian array",
    "NPY 数据长度与形状不符": "NPY shape and length disagree",
    数组维度过多: "Too many dimensions",
    嵌套数组各行长度必须一致: "All rows must have equal length",
    "此浏览器不支持 float16，请使用新版 Chrome":
      "Use a browser with float16 support",
    数值不符合: "Invalid value for",
    "，大整数请用引号包裹": ". Quote large integers",
    暂不支持此输入类型: "Unsupported input type",
    "输入文件超过 256 MiB": "Input file exceeds 256 MiB",
    "NPZ 缺少": "Missing NPZ key",
    "请填入数组、导入文件或选择示例值":
      "Enter an array, load a file, or choose example values",
    "请使用有效的 JSON 数组或标量": "Enter a valid JSON array or scalar",
    "需要形状 [": "Expected shape [",
    "]，收到 [": "], got [",
    动态维: "Dynamic dimension",
    与其他输入不一致: "differs across inputs",
    "单个输入最大 256 MiB": "Max 256 MiB per input",
    "形状 [": "Shape [",
    "] 需要": "] requires",
    "个值，收到": "values, got",
    个: "items",
    "此浏览器不支持查看 float16，请使用新版 Chrome":
      "Use a browser with float16 support",
    暂不支持读取: "Cannot read",
    张量: "tensor",
    "NPZ 超过 256 MiB": "NPZ exceeds 256 MiB",
    "NPZ 解压后超过 256 MiB": "Unpacked NPZ exceeds 256 MiB",
    "正在准备模型与离线推理引擎…": "Preparing offline runtime…",
    "正在执行主图 ·": "Running graph ·",
    "份计算结果与参数…": "results and parameters…",
    "正在计算统计量并关联算子端口…": "Computing statistics and matching ports…",
    缺少结果: "Missing result",
    "文件损坏或不是受支持的 ONNX 模型": "Corrupt or unsupported ONNX",
    "模型引用外部权重，浏览器推理需要内嵌权重":
      "External weights. Browser inference requires embedded weights",
    "控制流只显示主图，未展开内部子图":
      "Main graph only. Control flow subgraphs omitted",
    未展开稀疏初始化器: "Sparse initializers omitted",
    "部分输入未解析，可能包含外部依赖或未排序节点":
      "Some inputs unresolved. Check external dependencies or node order",
    "浏览器无法启动离线 ONNX 解析器": "Cannot start the offline ONNX parser",
    画布背景: "Canvas background",
    雾蓝: "Mist",
    纯白: "White",
    暖沙: "Sand",
    深夜: "Night",
    显示点阵: "Show dots",
    双指滚动平移: "Pan on two-finger scroll",
    "捏合缩放，拖动平移。按 0 适配全图，按 1 回到 100%。":
      "Pinch to zoom. Drag to pan. Press 0 to fit or 1 for 100%.",
    逐层维度: "Shapes",
    使用说明: "Guide",
    导出全景图: "Export SVG",
    "打开模型，查看数据流": "Explore model data flow",
    "输入 Hugging Face 模型地址，或拖入 ONNX 与运行记录":
      "Paste a Hugging Face URL or drop an ONNX model or trace",
    "从 Hugging Face 加载": "Load from Hugging Face",
    "选择 .onnx 或 .json 文件": "Choose .onnx or .json",
    试用残差模型: "Try a residual network",
    "本地文件离线处理 · 仅在导入公开仓库时联网":
      "Local files stay in your browser. Only public repository imports need a connection.",
    模型结构: "Model tree",
    折叠: "Collapse",
    适配全图: "Fit graph",
    显示原名: "Raw names",
    定位调用: "Locate call",
    示例注释: "Demo notes",
    在结构图上追踪数据: "Tracing tensors on the graph",
    "总览默认显示自动识别的语义标题，「显示原名」可对照实际路径或算子名。紫色 × N 表示重复结构，内部色块是首层计算摘要，⊕ 表示残差候选。点击色块可定位原图中的计算，虚线提示掩码或位置等辅助数据。点击节点上的 ＋ 或双击节点，计算会在原地展开。带边框的区域就是父模块。点击 − 收起，点「适配全图」保留展开状态，点「模型总览」恢复输入到输出的初始布局。上方路径可定位父层，右侧位置图可跳转到其他阶段。重复调用的模块列表以分支内第一次调用为例，可从下拉菜单切换调用。左侧模块树会在同一张图上展开到目标层。":
      "The overview uses inferred titles. Raw names reveals the recorded names. A × N badge groups similar calls. Click a chip for a sample operation in the first layer. ⊕ marks a possible residual. Dashed lines indicate auxiliary tensors. Use + or double-click to expand a node in place. Click − to collapse it. Fit graph keeps expanded groups. Overview restores the original layout. Use the breadcrumb, model tree or context map to navigate.",
    "ONNX 箭头来自图中声明的张量依赖。Hugging Face 静态图以配置、权重路径及可匹配的源码推断主数据流，箭头和形状不代表实际执行。蓝色为选中步骤的输入，青色为输出。播放时高亮当前计算，浅色轮廓标出所在模块。点击连线可切换它传递的张量。「追踪张量」会在图上高亮相关路径，按 Esc 可解除追踪。+N 表示还有 N 份张量。右侧可同时查看模块参数、张量切片和执行位置。":
      "ONNX arrows show declared dependencies. Static Hugging Face paths and shapes are estimates. Blue indicates incoming tensors, teal indicates outgoing tensors. During playback the receiving module lights up within its parent. Select an edge to inspect tensors. Trace tensor follows its dependencies. Press Esc to stop. +N means additional tensors share the link.",
    "滚轮或捏合缩放，拖动画布平移。在画布设置中可把双指滚动改为平移。按 0 适配全图，按 1 回到 100%。点缩放百分比适配全部已展开的节点。点击缩略图跳到相应区域。按 / 搜索，方向键按图中顺序移动，空格播放或暂停。播放沿张量依赖逐级点亮节点，独立分支可以同时高亮。点下方分支名暂停并切换讲解，左右键逐级查看，按 Esc 结束讲解。选中展开的模块时只播放它的内部，选中普通节点时从这里向下游播放。时间间隔不代表耗时。没有箭头的两步没有记录到直接依赖。":
      "Scroll or pinch to zoom. Drag to pan. Canvas settings can switch two-finger scrolling to pan. Press 0 to fit and 1 for 100%. Click the minimap to navigate or press / to search. Use Space to play or pause and arrow keys to step. Select a branch below to pause and inspect it. Esc ends playback. Expanded modules play locally. Other nodes play downstream. Levels show dependencies, not elapsed time.",
    "重复结构可单独展开一次调用或某一层。按 Esc 收起所在组。编号从 1 起，代码路径从 0 起。已注册但未捕获调用的模块只显示静态参数。值来自记录的切片与采样。未采集的路径、普通 Python 对象和部分融合运算内部无法还原。":
      "Choose a layer number inside a repeated group. UI numbering starts at 1 and code paths at 0. Uncalled modules only show static data. Samples are limited to recorded values. Unobserved paths and fused internals may be unavailable.",
    "拖入 ONNX 静态模型或 v2 JSON 记录，导出图保留当前展开状态。打开 ONNX 后点「运行推理」，填写模型输入或加载 NPY / NPZ。运行后点算子查看各端口的实测值，点张量翻页查看。仅采集主图，未展开控制流子图或融合算子的内部。JSON 记录不含可运行模型。未知维度显示为 ?。自动识别结果来自张量关系与路径推断，可在右侧点击定位。示例注释默认关闭，只影响文字。":
      "Drop an ONNX model or v2 JSON. Export preserves the current layout. To run ONNX, enter inputs or import NPY or NPZ files. Click operators and tensors for measured values. Only the main graph is instrumented. JSON traces do not contain executable models. Unknown dimensions appear as ?. Inferred patterns can be inaccurate. Demo notes affect labels only.",
    "使用 Hugging Face 时，粘贴公开模型主页地址或仓库 ID。右侧编号从 1 开始，可直接展开对应层。点击带源码线索的算子可查看匹配的代码行。注意力可展开为等价计算示意。静态图省略缓存、可选分支和部分变形。通过「保存静态结构 JSON」可离线重开。":
      "For Hugging Face, paste a public URL or repository ID. Choose a layer number on the right. Source matches point to code. Expanded attention can show equivalent operations. The actual implementation may fuse them.",
    第三方许可: "Third-party licenses",
    "输入公开模型主页地址或仓库 ID":
      "Enter a public model URL or repository ID",
    "执行无权重 Forward": "Run a weight-free forward pass",
    "文本 token 数": "Text tokens",
    音频长度: "Audio length",
    有效长度: "Valid length",
    "本机 Python 仅读取配置，自动构造单批输入并执行已安装的模型。图像尺寸由配置决定。音频长度按帧或采样点计。无预训练权重，不生成激活值。":
      "Local Python reads the config and creates one synthetic batch using an installed model. Image size follows the config. Audio length is in frames or samples. No pretrained weights or activation values.",
    "无权重 Forward 需从终端启动": "For a weight-free forward pass, run ",
    "，在服务页面打开此对话框。":
      " and reopen this dialog on the local server.",
    "只读取 Hugging Face 配置、权重索引或 Safetensors 文件头。可能从 GitHub 查找公开模型源码，仅作文本分析。不会执行仓库代码或下载完整权重。":
      "Reads config, weight index or Safetensors headers. May inspect public GitHub source as text. No repository code runs and full weights are not downloaded.",
    运行推理: "Run inference",
    恢复内置输入: "Restore sample",
    示例值: "Example",
    全零: "Zeros",
    "导入 NPZ": "Import NPZ",
    "使用预处理后的张量。NPZ 按输入名匹配。示例值只用于检查数据流。":
      "Provide preprocessed tensors. NPZ keys match input names. Examples are for checking flow only.",
    "离线 CPU 推理会保留主图中间张量，大模型或长序列可能超出浏览器内存。":
      "Offline CPU inference retains intermediate tensors. Large models and long sequences can exhaust browser memory.",
    清除结果: "Clear results",
    运行并查看数据流: "Run and explore",
    起始下标: "Offset",
    上一页: "Previous",
    下一页: "Next",
    "下载 NPY": "Save NPY",
    "返回图中 ×": "Back to graph ×",
    "按模块返回顺序列出张量形状，包括辅助输入。点击路径在原图中定位。灰色行表示本次未记录到独立算子。":
      "Shapes are ordered by module return time and include auxiliary inputs. Select a path to locate it. Gray rows have no separate operator in this trace.",
    首个张量维度变化: "First tensor shape changes",
    序号: "No.",
    模块: "Module",
    切换项目记录: "Switch trace",
    常用模型: "Examples",
    画布设置: "Canvas settings",
    快捷键与说明: "Help and shortcuts",
    "查找层、算子或 #事件": "Search layers, ops or #event",
    "查找层、算子或事件": "Search layers, operators or events",
    切换模块树: "Toggle model tree",
    "收起细节，恢复输入到输出的总览": "Restore the input-to-output overview",
    适配所有已展开的节点: "Fit all expanded nodes",
    在语义标题与原始名称之间切换: "Toggle semantic and original labels",
    定位当前前向调用: "Locate current forward call",
    定位前向调用: "Locate forward call",
    切换详情: "Toggle inspector",
    模型结构与张量数据流: "Model and tensor graph",
    全图导航: "Minimap",
    缩小: "Zoom out",
    画布缩放: "Zoom level",
    放大: "Zoom in",
    适配全部节点: "Fit graph (0)",
    实际大小: "Actual size (1)",
    定位选中层: "Locate selected layer",
    切换流向: "Change direction",
    切换全屏画布: "Toggle full canvas",
    上一个可见步骤: "Previous step",
    下一个可见步骤: "Next step",
    "https://huggingface.co/组织/模型": "https://huggingface.co/owner/model",
    模型地址: "Model URL",
    自动: "Auto",
    全部: "All",
    按模块路径或类型搜索: "Search module path or type",
    搜索形状记录: "Search shapes",
    显示语义: "Semantic names",
    沿图阅读: "Reading the graph",
    结束讲解: "End playback",
    "结束讲解 (Esc)": "End playback (Esc)",
    "输入 JSON 数组，嵌套数组自动识别形状":
      "Enter a JSON array. Nested arrays determine the shape.",
    "点击色块定位层内计算，⊕ 表示残差候选。":
      "Select a chip to explore the first layer. ⊕ indicates a possible residual. ",
    "虚线表示掩码、位置等辅助输入。语义标题为自动识别，点击节点可核对记录。":
      "Dashed lines indicate auxiliary tensors such as masks. Titles are inferred. Select a node to verify its trace.",
    定位首层: "First layer",
    定位重复组: "Locate group",
    拓扑推断: "Inferred topology",
    选择调用: "Select call",
    "正在加载内置模型和输入，随后将在本机推理…":
      "Loading the built-in model and inputs for local inference…",
    "加载内置示例失败 ·": "Failed to open sample ·",
    内置测试输入: "Test input",
    步骤: "Step",
    等价计算: "Equivalent operations",
    个张量: "tensors",
    依赖: "Dependencies",
    "点击关键步骤，沿连线查看输入和输出。":
      "Select a step to inspect its inputs and outputs.",
    注意力头: "Attention heads",
    无激活值: "No activations",
    切换模型: "Switch model",
  };
  const get = (k) => {
    try {
      return localStorage.getItem("nnde." + k);
    } catch {
      return null;
    }
  };
  function save(k, v) {
    try {
      localStorage.setItem("nnde." + k, v);
    } catch {}
  }
  let english = get("lang") !== "zh";
  const hasHan = /[\u3400-\u9fff]/;
  const keys = Object.keys(catalog).sort((a, b) => b.length - a.length);
  const match = new RegExp(
    keys.map((s) => s.replace(/[.*+?^$\x7b\x7d()|[\]\\]/g, "\\$&")).join("|"),
    "g",
  );
  function t(s) {
    if (!english || typeof s !== "string" || !hasHan.test(s)) return s;
    if (Object.hasOwn(catalog, s.trim()))
      return s.replace(s.trim(), () => catalog[s.trim()]);
    // Keep unrecognized identifiers and user-supplied text intact.
    const value = s
      .replace(/\b1 个事件/g, "1 event")
      .replace(/阶段 (\d+) · 卷积/g, "Stage $1 · Conv")
      .replace(/阶段 (\d+) · /g, "Stage $1 · ")
      .replace(/第 (\d+) 层 · /g, "Layer $1 · ")
      .replace(/第 (\d+) 次调用/g, "Call $1")
      .replace(/第 (\d+) 次 · CPU/g, "Run $1 · CPU")
      .replace(/(\d+) 路同级/g, "$1 paths")
      .replace(/(\d+) 级$/, "$1 levels")
      .replace(/组 (\d+) ×/g, "Group $1 ×")
      .replace(match, (k) => catalog[k]);
    if (hasHan.test(value)) return s;
    return value
      .replaceAll("、", ", ")
      .replaceAll("。", ". ")
      .replaceAll("，", ", ")
      .replaceAll("（", " (")
      .replaceAll("）", ")")
      .replaceAll("「", "“")
      .replaceAll("」", "”");
  }
  // Keep original labels on each DOM node so toggling is lossless. Never edit
  // the embedded report, form values, SVG geometry, attributes used by logic,
  // source excerpts or binary payloads.
  const source = new WeakMap();
  const attributes = ["title", "placeholder", "aria-label"];
  function render(node) {
    if (node.nodeType !== 1 && node.nodeType !== 3) return;
    if (node.nodeType === 1) {
      if (node.matches("script,style,pre,[translate=no]")) return;
      for (const attr of attributes)
        if (node.hasAttribute(attr))
          localize(node, attr, node.getAttribute(attr));
      for (let c = node.firstChild; c; c = c.nextSibling) render(c);
    } else if (
      node.parentElement &&
      !node.parentElement.closest("script,style,pre,[translate=no]")
    ) {
      localize(node, "text", node.data);
    }
  }
  function localize(el, key, value) {
    const old = source.get(el)?.[key];
    if (!old && (!english || !hasHan.test(value))) return;
    const raw = value === old?.shown ? old.raw : value;
    const shown = t(raw);
    if (shown === value) return;
    const map = source.get(el) || {};
    map[key] = { raw, shown };
    source.set(el, map);
    if (key === "text") el.data = shown;
    else el.setAttribute(key, shown);
  }
  function chrome() {
    document.documentElement.lang = english ? "en" : "zh-CN";
    $("language").textContent = english ? "ZH" : "EN";
    $("language").title = english ? "切换到中文" : "Switch to English";
    $("language").setAttribute("aria-label", $("language").title);
  }
  function init() {
    chrome();
    render(document.body);
    const observer = new MutationObserver((changes) => {
      if (!english) return;
      for (const c of changes) {
        if (c.type === "attributes")
          localize(
            c.target,
            c.attributeName,
            c.target.getAttribute(c.attributeName) || "",
          );
        else if (c.type === "characterData") render(c.target);
        else for (const el of c.addedNodes) if (el.isConnected) render(el);
      }
    });
    observer.observe(document.body, {
      subtree: true,
      childList: true,
      characterData: true,
      attributeFilter: attributes,
    });
    $("language").onclick = () => {
      english = !english;
      modelGallery.init();
      save("lang", english ? "en" : "zh");
      chrome();
      render(document.body);
      if (!D) return;
      const playing = !!timer;
      const old = selected;
      const anchor = old === root ? null : [old.x * z + x0, old.y * z + y0];
      layout();
      if (wave)
        tick(beat - 1, playing, Math.max(0, waves[beat - 1].indexOf(old)));
      else {
        draw();
        inspect();
        timeline();
      }
      if (anchor) {
        x0 = anchor[0] - old.x * z;
        y0 = anchor[1] - old.y * z;
        transform();
      } else if (!canvas.manual() && $("landing").hidden)
        frame(coverage.highlighted || null, !!coverage.highlighted);
      render(document.body);
    };
  }
  return { get, save, t, init, en: () => english };
})();
