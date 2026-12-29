# 模型回归基准

Before full regression tests review docs/fixture-sources.md and run `python -m deploy.fixtures` from the project root. Restored metadata stays local and is excluded from packages.

## 0.21 通用性测试

`anonymous.json.gz` 固定四份公开配置，`neutral.json` 保存八个视觉网络与四个无权重模型的独立对照规模和允许的漏线集合。见[运行步骤及统计口径](../../docs/architecture.md)。下面各节保留此前各轮测试时的数据。

## 0.20 新增 12 个模型与 40 次受控中断

`holdout12.json.gz` 只用于测试，固定模型配置、输入规格、注册树、CPU 返回的调用前缀、静态边及其证据，也记录尚未恢复的同级依赖。运行时无需查表。追踪测试传入匿名模型地址，禁止连接网络和调用权重加载器。

| 固定配置 | 注册模块 | 自动追踪 | 返回调用 | 数字连续层 | 同级依赖 | 漏线 | 静态边未覆盖 |
|---|---:|---|---:|---:|---:|---:|---:|
| [jetmoe/jetmoe-8b](https://huggingface.co/jetmoe/jetmoe-8b/tree/d8fd02ccf7911aa8148a63c7984ffd2e465b0352) | 414 | _to_copy | 3 | 23 / 23 | 216 / 289 | 73 | 0 |
| [facebook/vit-mae-base](https://huggingface.co/facebook/vit-mae-base/tree/25b184bea5538bf5c4c852c79d221195fdd2778d) | 353 | 完整 | 351 | 18 / 18 | 202 / 203 | 1 | 0 |
| [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b) | 233 | 完整 | 182 | 17 / 17 | 140 / 141 | 1 | 0 |
| [nvidia/segformer-b0-finetuned-ade-512-512](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/489d5cd81a0b59fab9b7ea758d3548ebe99677da) | 213 | 完整 | 221 | 4 / 10 | 95 / 149 | 54 | 0 |
| [apple/mobilevit-small](https://huggingface.co/apple/mobilevit-small/tree/6c8612545dc98676d27bc518fa521d9e9af23e34) | 318 | 完整 | 312 | 12 / 12 | 201 / 207 | 6 | 0 |
| [google/pegasus-x-base](https://huggingface.co/google/pegasus-x-base/tree/cd8a69a4c88a469312423199b8dcd331f6af8b08) | 361 | 完整 | 456 | 22 / 22 | 192 / 303 | 111 | 0 |
| [state-spaces/mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf/tree/1e76775f628fbf1350fbe4dbb3d971ba64af25a1) | 222 | 完整 | 245 | 23 / 23 | 120 / 241 | 121 | 0 |
| [microsoft/speecht5_asr](https://huggingface.co/microsoft/speecht5_asr/tree/53615c10408485422e09a12cda191a747f4bbe34) | 361 | 完整 | 363 | 22 / 22 | 265 / 302 | 37 | 0 |
| [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) | 224 | 完整 | 235 | 11 / 11 | 110 / 146 | 36 | 0 |
| [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) | 31351 | nonzero | 12 | 47 / 47 | 7243 / 7245 | 2 | 11622 |
| [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3) | 552 | 完整 | 550 | 40 / 40 | 411 / 414 | 3 | 0 |
| [facebook/mask2former-swin-tiny-ade-semantic](https://huggingface.co/facebook/mask2former-swin-tiny-ade-semantic/tree/c8cf1b5e823aee214d937d0d001c1850ba44ef6a) | 491 | 完整 | 589 | 35 / 35 | 208 / 343 | 135 | 0 |
| 合计 | 35093 | 10 完整，2 部分 | 3519 | 274 / 280 | 9403 / 9983 | 580 | 11622 |

**如何理解结果**

- 在上一版能生成记录的同一组 9 个模型上，CPU 观察到 8937 对同级依赖。静态恢复从 8246 对提高到 8568 对，遗漏从 691 对降至 369 对。以前将并行投影串成链的 3 条错误边已删除，4 路到融合层的依赖保留。其余 3 个原来导入失败的模型现在都能显示结构，其中 2 个完成追踪。
- 12 个模型中 Qwen3 占同级样本的 7245 对。其余 11 个模型共恢复 2160 / 2738 对。Mamba、Mask2Former 和 Pegasus-X 分别仍漏 121、135 和 111 对。连续编号本身不构成连线依据，缺失的 6 对来自交错执行的不同阶段。
- 静态边还包含跨层依赖。21178 条推断中有 9532 条获直接证据，24 条仅有间接路径，11622 条至少有一个端点未执行。两次观察中未发现两个端点都运行却完全没有依赖证据的静态边。这个结果不能证明每条静态边正确。稀疏专家和不同输入可能选择的分支仍需更多实测。
- 使用 PyTorch 2.8.0、Transformers 4.57.6 和合成输入。独立 CPU 观察器用种子 421、732 各执行一次原生模型，核对返回顺序、路径、输入输出形状及张量来源。大于 3 亿参数时采用共享随机池的偏移视图。没有加载训练权重，不验证数值、预测质量或真实路由比例。
- 对 10 个可完成的模型，在模块返回次数的 10%、50%、85% 处各注入一次 Python 异常，另在 50% 处各注入一次非法变形。核对中断前的事件和所有注册模块、父级、静态边。40 次均保持相同注册树和推断边，无虚构输出。自然停止的 2 个模型单独核对其已返回前缀。
- 浏览器在 1280 × 720 离线核对 52 份记录的 608 个界面状态。检查阶段导航稳定性、卡片重叠、外框样式、126 次搜索跳转、逐层展开、静态边证据与张量投影。另检查 128 组播放场景的 722 级依赖和 858 次直接下游选择。未发现静态卡片误亮、同级分支串亮、播放卡片裁切或跳转目标错误。最低首页缩放为 63.3%。检查范围限本轮采样及视口。

**复测命令**

在仓库根目录安装项目及 Forward 依赖，另安装 accelerate 和 playwright-core。完整 CPU 核对需要足够内存，可在 `--holdout` 后面指定单项键（如 `seg`）。改进解析器后应先核实差异，再更新固定证据。

```bash
python -m unittest discover -s tests -p test_holdout.py -v
python tests/verify_overlay_cpu.py --holdout
python tests/build_holdout.py ../NNDE-Holdout-0.21.0.html
CHROME_BIN=/path/to/chrome node tests/holdout-browser.cjs ../NNDE-Holdout-0.21.0.html
```

## 上一组 12 个模型的同图叠加回归

`overlay12.json.gz` 保存公开配置、版本、可选的预处理配置、注册路径与父级、CPU 核对通过的模块调用前缀、停止条件和静态边证据。浏览器和解析器均不读取此文件。模型名只在测试和示例中使用。

| 模型及固定提交 | 初始注册模块 | Meta 结果或停止算子 | 已返回调用 | 恢复的连续层依赖 | 恢复的同级依赖 / CPU 观察 | 未覆盖的静态边 |
|---|---:|---|---:|---:|---:|---:|
| [allenai/led-base-16384](https://huggingface.co/allenai/led-base-16384/tree/38335783885b338d93791936c54bb4be46bebed9) | 204 | _local_scalar_dense | 2 | 10 | 134 / 146 | 0 |
| [allenai/longformer-base-4096](https://huggingface.co/allenai/longformer-base-4096/tree/301e6a42cb0d9976a6d6a26a079fef81c18aa895) | 252 | _local_scalar_dense | 6 | 11 | 126 / 126 | 0 |
| [google/reformer-crime-and-punishment](https://huggingface.co/google/reformer-crime-and-punishment/tree/8fcd50a33ea773f3bacf3fecdf193c9ca2c060ac) | 104 | _local_scalar_dense | 1 | 5 | 37 / 43 | 0 |
| [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5) | 5335 | nonzero | 12 | 15 | 3217 / 3219 | 0 |
| [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/tree/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9) | 7639 | nonzero | 10 | 23 | 1759 / 1761 | 2802 |
| [facebook/hubert-base-ls960](https://huggingface.co/facebook/hubert-base-ls960/tree/dba3bb02fda4248b6e082697eee756de8fe8aa8a) | 220 | 完整 | 217 | 17 | 176 / 177 | 0 |
| [google/canine-s](https://huggingface.co/google/canine-s/tree/75d6d0b3f4d0bffed0ca7ddd0b73949977d4ca02) | 284 | 完整 | 281 | 11 | 178 / 189 | 0 |
| [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) | 299 | 完整 | 298 | 21 | 201 / 271 | 0 |
| [microsoft/deberta-v3-xsmall](https://huggingface.co/microsoft/deberta-v3-xsmall/tree/4b419818330868dff6a60ad3e6b1c730f8b8c0c6) | 237 | 完整 | 259 | 11 | 146 / 170 | 0 |
| [facebook/maskformer-swin-tiny-ade](https://huggingface.co/facebook/maskformer-swin-tiny-ade/tree/ea43bbf72d30ee4278deb93bc3d8bd2856c4c6ec) | 418 | 完整 | 407 | 34 | 236 / 274 | 2 |
| [google/owlvit-base-patch32](https://huggingface.co/google/owlvit-base-patch32/tree/cbc355fb364588351c5d51c7f74465e8e7ec6f72) | 319 | 完整 | 319 | 22 | 226 / 231 | 0 |
| [ibm-granite/granite-3.0-1b-a400m-base](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/tree/d91cbed802d85eb1b32374623331f6ab2b37403a) | 343 | _to_copy | 10 | 23 | 265 / 267 | 0 |
| 合计 | 15654 | 6 完整，6 部分 | 1822 | 203 / 203 | 6701 / 6874 | 2804 |

**统计方法**

- 独立观察器在原生模型上用前后钩子和 TorchDispatch 跟踪张量来源。按完整路径、类型、父级核对构造时已注册的模块，运行中新建的模块单独保留。只对已经返回的调用逐项比较顺序和输入输出形状，未返回的调用不计入前缀。
- 同级依赖表示同一父模块下，输出张量经零个或多个算子流入另一模块，途中没有被其他同级模块替代。连续层是其中数字名称相差 1 且从小到大的子集。合并不同种子的证据后，仍有 173 条同级依赖未恢复。此口径不能统计全部可能分支。
- 从静态边出发共 9621 条，包含跨级关系。6793 条有直接来源证据，24 条只观察到间接依赖，2804 条缺少至少一个端点的执行记录。间接证据集中在路由器与输出投影，不能当成直接张量边。未覆盖的边集中在稀疏专家。所有静态边在界面中始终是推断，均不参与张量播放。
- 模型采用原始配置，单批次、合成输入、eager 注意力，无检查点。CPU 对照用随机参数与种子 421，部分追踪的模型再跑种子 732。超过 3 亿参数时用同一随机池的偏移视图节约内存，可能共享存储。它只用于核对结构、形状与所观测路径，不验证实际预测或训练后的路由比例。
- 离线浏览器脚本核对 114 个总览、展开、断点、深层跳转和复位状态，另测 1280 × 720 下的 5 组定位操作、无事件的结构回退及 CPU 记录中的空输入。最后一条 OLMoE 对照有 1024 次专家调用，416 次输入为空。

**本地复测**

Python 精确基准使用 PyTorch 2.8.0 和 Transformers 4.57.6，其他版本跳过精确路径基准。独立 CPU 观察器还需要 accelerate 和足够的主机内存。浏览器脚本需 playwright-core 与 Chrome。单独复测 CPU 时可在命令末尾传入基准键，如 `led re`。

```bash
python -m unittest discover -s tests -p test_overlay_models.py -v
python tests/verify_overlay_cpu.py
CHROME_BIN=/path/to/chrome node tests/overlay-regression.cjs ../NNDE-Overlay-0.21.0.html
```

## 原有四模型

每个压缩 JSON 包含仓库名和提交号、配置、权重键及可用的头部维度、CPU 模块钩子形状和独立观察器的算子记录。分类标签映射替换为对应的数量。无权重值、输入波形或可执行模型代码。基准只由测试读取。

| 仓库 | CPU 输入 | 每次模块调用 | 核对重点 |
| --- | --- | ---: | --- |
| [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) | 100、200 有效帧，窗口 3000，文本 2 token | 702 | 24 层编码与 28 层解码、时间合并、投影、掩码及共享输出头 |
| [facebook/bart-base](https://huggingface.co/facebook/bart-base/tree/aadd2ab0ae0c8268c7c9693540e9904811f36177) | 编码 16，解码 16 或 5 | 177 | 两路输入、Q 与 K/V 的来源、双输出 |
| [google/mobilenet_v2_1.0_224](https://huggingface.co/google/mobilenet_v2_1.0_224/tree/75e607b00aeae1297cc89d026a118bce012f5c5a) | 224 × 224 图像 | 213 | 16 个块、10 条合法跳连、1001 类输出 |
| [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) | 16000 采样点 | 220 | 卷积前端、位置相加、24 条层内残差、49 × 32 输出 |

## 运行

在源码根目录执行。基准在主环境使用 PyTorch 2.8.0、Transformers 4.57.6。MOSS 使用 PyTorch 2.11.0、Transformers 5.6.2 和上述提交中经本机审查的原始配置与模型实现。设置环境变量时需提供本机已经安装且导出模型类的模块名。不同版本的实现可能改变路径和事件。

```bash
node tests/static-regression.cjs
python -m unittest discover -s tests
NNDE_TEST_LIBRARY=trusted_package.modeling /path/to/second/venv/bin/python -m unittest discover -s tests -p test_regression.py -k multimodal
CHROME_BIN=/path/to/chrome node tests/overview-regression.cjs ../NNDE-Regression-0.21.0.html
```

静态测试无须联网。另可按表格顺序向 `tests/static-regression.cjs` 传入四个建模源文件的本地路径，复查掩码、逐层归一化、条件跳连等需要源码证据的断言。文件只作文本解析。基准的后三个源码来自测试时的 Transformers 主分支，可能与本地包有差异。网页测试需要 playwright-core 及配套的回归 HTML。

## 结果口径

- Python 测试在禁止下载模型和连接网络时重新运行 Meta Forward，用 CPU 模块钩子记录逐项核对路径、模块类型、输入输出顺序和形状。MOSS 运行两次，其余各一次。BART 短解码输入只用于 CPU 图回放。
- 六份 CPU 记录采用随机参数、固定种子 421、eval、eager、关闭梯度和缓存。另一次执行用 TorchDispatchMode 跟踪读取的张量对象与返回端口。网页测试核对已保存的 11,636 次算子调用、返回维度及 12,987 条直接依赖。14 条补充关联单列核对，包括标量来源及原地写入。离线回放不会重新实例化 CPU 大模型。
- 浏览器测试在 1440 × 900 下检查 15 份记录。每次展开后从原始事件重算跨节点张量集合，检查事件区间覆盖和复位。静态图没有执行证据。模块形状一致也不能证明激活值、训练精度或未执行分支正确。


## 分支回归

新增的八份压缩 JSON 保存仓库版本、配置和可用的权重目录。图像尺寸缺失的样本另附预处理配置。测试替换仓库名，并对静态目录反序后再次解析。以下结果对应 PyTorch 2.8.0 和 Transformers 4.57.6。形状、调用次数和停止位置会随实现版本改变。

| 仓库与固定版本 | 无权重 Forward | 静态模式 | 核对重点 |
| --- | --- | --- | --- |
| [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) | 完整，309 次调用 | 双塔 | 两路独立编码，在相似度计算中汇合 |
| [llava-hf/llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf/tree/b234b804b114d9e37bb655e11cbbb5f5e971b7a9) | 完整，723 次调用 | 跨模态投影 | 视觉层选择、投影、掩码融合先于文本解码，输出 1×592×32064 |
| [dandelin/vilt-b32-finetuned-vqa](https://huggingface.co/dandelin/vilt-b32-finetuned-vqa/tree/d0a1f6ab88522427a7ae76ceb6e1e1e7b68a1d08) | 完整，240 次调用 | 缺少可读权重目录 | 图像与文本掩码、按序列拼接 |
| [microsoft/swin-tiny-patch4-window7-224](https://huggingface.co/microsoft/swin-tiny-patch4-window7-224/tree/d00d478bfaf1f417d34a1186673ad4b4be264c51) | 完整，252 次调用 | 仅层级 | 四阶段及不同输入尺寸下的形状变化 |
| [mistralai/Mixtral-8x7B-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0) | 停在 nonzero #161 | 候选路由 | 32 组，每组 8 个候选专家，64 次残差相加 |
| [google/switch-base-8](https://huggingface.co/google/switch-base-8/tree/92fe2d22b024d9937146fe097ba3d3a7ba146e1b) | 停在 nonzero #185 | 缺少可读权重目录 | 三份 CPU 记录分别调用专家 69、19 和 50 次 |
| [magic-leap-community/superpoint](https://huggingface.co/magic-leap-community/superpoint/tree/734450e9ffe229074f5998494ddc615475cdb20a) | 停在 nonzero #65 | 仅层级 | 关键点筛选需要实际数值 |
| [Intel/zoedepth-nyu-kitti](https://huggingface.co/Intel/zoedepth-nyu-kitti/tree/f364d4c7936e91f465abba182208dd68142bf0ca) | 停在标量读取 #3505 | 仅层级 | 深度分支选择需要实际数值 |

在源码根目录运行以下命令。最后一项需要 playwright-core、Chrome 和离线示例 HTML。

```bash
node tests/branches.cjs
python -m unittest discover -s tests -p test_branches.py -v
CHROME_BIN=/path/to/chrome node tests/branch-overview.cjs ../NNDE-Branches-0.21.0.html
```

- 静态测试检查张量来源、路由分支隔离、汇合顺序和反例。结构依据不足时只显示层级。缺少可读权重目录时无法生成静态记录。
- Python 测试禁用网络连接和预训练权重加载。完整的四次执行使用独立派发观察器保存的 8,088 次算子调用、8,972 条直接依赖进行核对。额外 110 条关联另行比对。SigLIP、Swin 和 ViLT 还使用 CPU 随机参数前向核对 801 次模块调用的输入输出形状。ViLT 对照时显式传入与 Meta 相同的掩码。未在 CPU 加载 LLaVA 7B。
- 四条部分记录只保留停止操作及之前的事件。停止操作有输入、没有输出，图中没有虚构的下游执行。可使用单独的 CPU 记录观察部分模型实际运行的分支。随机参数不代表训练后的路由。
- 离线网页含 8 份 Meta、6 份静态、11 份 CPU 记录。在 1440 × 900 下核对 25 个总览与 75 次展开后的区间覆盖、跨节点张量集合和复位，并测试停止点定位与候选专家分支隔离。


## 执行与结构叠加

从项目根目录运行以下测试。网页用例使用配套的八模型离线记录，顺序为四个部分追踪和四个完整追踪。

```bash
python -m unittest discover -s tests -p test_structure_flow.py -v
CHROME_BIN=/path/to/chrome node tests/overlay.cjs ../NNDE-Previous-0.21.0.html
```

- Python 反例覆盖循环中的串行状态传递、并行模块列表、未选择的条件分支、共享实例、Sequential、仅访问形状和读取不到源码的情况。
- 浏览器用例比对原始张量来源与投影端点，检查静态卡片不参与播放或产生张量。还会检查重复层组的外部依赖、深层模块搜索、缩放、语言、流向、停止点和无静态信息的旧版记录。
- `structureFlow.referenced` 保存由本机 forward 源码识别的注册模块 ID。`edges` 每项为来源 ID、目标 ID 和对应的源码行号。它们仅描述可能的模块依赖，无法证明本次分支命中。解析器保守处理多次调用、动态下标和未知函数，无法恢复的路径保持未连接。
- 模块 ID 只在同一份记录内有效。画布通过注册 ID 与实际调用对应，不拼接其他运行或同名模型的静态记录。仅收到权重目录的浏览器静态图仍使用原先的静态分析。
