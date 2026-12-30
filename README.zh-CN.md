# NNDE · Neural Network Dataflow Explorer

**[在线体验](https://huggingface.co/spaces/sheenchi/nnde)** · [English](README.md) · [观看完整演示](#中文演示) · [分章跟练](docs/tour.zh.md) · [开发与发布](docs/git.md) · [MIT](LICENSE)

**在模型结构图上，看数据怎样从输入流到输出。**

NNDE 是面向 PyTorch 和 ONNX 的神经网络可视化调试工具。用浏览器里的 ONNX 查看器运行推理，沿计算图逐层追踪张量变化，也可以在下载权重前查看 Hugging Face 模型结构。Tensor Diff 可以对比两种运行环境的中间输出。

给模型一组输入，先看整张图，再跟着高亮经过每一层。想知道某个模块里算了什么，就在原图展开它。点一条连线可以找到张量的来源和去向，选中算子可以对照输入、输出和形状变化。

## 中文演示

https://github.com/user-attachments/assets/ba8672e5-530f-42a1-b6bd-f9b7e065be65

[中文字幕](docs/tour.zh.srt) · [下载 1080p 高清版](https://raw.githubusercontent.com/SheenChi/nnde/main/docs/demo.zh.mp4) · [离线查看器](https://github.com/SheenChi/nnde/releases/latest)

## 先跑一遍

用 Chrome 或 Edge 打开独立查看器，点 **ZH** 切换为中文，再点击 **运行 ONNX 示例**，再点底部 **播放数据流**。也可以把 [blocks.onnx](nnde/web/blocks.onnx) 拖进页面，点击 **运行推理**，填入 `[[1,2,3,4,5,6,7,8]]`，复现视频里的四个输出概率。

源码根目录执行以下命令可生成单文件页面，只需要 Python 3.10+ 标准库。

```sh
python -m nnde viewer -o viewer.html
```

| 我手上有什么 | 在哪里打开 | 可以看到什么 |
| --- | --- | --- |
| 本地 ONNX 文件 | 浏览器拖入文件 | 静态计算图，推理成功后可查看中间张量和数值 |
| Hugging Face 地址 | 首页 **从 Hugging Face 加载** | 配置或源码可恢复的结构，本地服务还可为受支持的模型追踪无权重前向路径 |
| 已有 PyTorch 项目 | `nnde run` 启动原脚本 | 该输入实际经过的模块、算子、源码位置和张量采样 |
| PyTorch 模型与对应的 ONNX 文件 | `nnde diff` 对比 PyTorch 与 ONNX | 已配对张量的差异和最早观测到的超差位置 |

## 从 Hugging Face 实时读取模型

在[在线演示](https://huggingface.co/spaces/sheenchi/nnde)中选择 **Hugging Face**，粘贴公开仓库 ID 或完整链接。**加载结构图** 默认直连 Hugging Face。如果网络受限，点击 **通过 hf-mirror.com 加载**，仅本次向第三方镜像发送公开仓库名和版本。镜像可能有延迟，请核对提交号。两种方式均实时读取元数据，也可能向 GitHub 查询公开源码。静态结构无法证明执行顺序或实际张量值。

如果自托管环境有可用的 CPU 算力，运行 `python -m deploy.build_space out --docker`，将新目录里的文件部署到 Space。浏览器通过同源接口读取模型根目录配置、分片索引或 Safetensors 文件头。该服务不接受用户文件，也不执行仓库代码。省略 `--docker` 即可生成静态页面。

## 在结构图上跟踪张量

![ONNX 实测，两个分支在 Mul 汇合，右侧对照选中端口的数值](docs/debugger.png)

1. 点 **运行 ONNX 示例**。推理完成后，点右侧 **开始调试**，看矩阵乘法怎样把 `1 × 8` 变成 `1 × 16`。
2. 展开重复块，点第一个逐元素相乘。切换两个输入端口，分别沿 **来源** 回看 ReLU 和 Sigmoid 分支。点 **追踪** 高亮所选张量的路径。
3. 点 **重新推理**，把输入改成全零。回到同一算子，查看变化元素数和最大绝对差。点 **数值** 可以翻页看张量。
4. 点左上角项目名回到首页，选择 **查看 PyTorch 记录**。在第一次残差相加处，可以看到原项目的 `return x + self.transform(x)`，以及形状不变时的数值变化。

键盘 `[` 和 `]` 沿记录顺序前后移动。选中一整层时，按 `]` 跳过它。**来源** 和 **流向** 沿实际张量依赖移动。空格按依赖播放，按 `0` 适配全图，按 `/` 搜索。播放速度不代表算子耗时。

## 从 Hugging Face 打开模型

在首页选择 **从 Hugging Face 加载**，输入仓库地址。独立页面能读取可访问的配置和索引。某些仓库只能恢复参数树，无法由参数名确定真实的运算顺序。

需要查看执行路径时，在具备相应模型实现的本地环境运行 `nnde serve`，从服务页面勾选 **执行无权重 Forward**。视频中的语音模型使用了本机已安装的模型实现，具体启动参数见[分章跟练](docs/tour.zh.md)。无权重追踪只提供本次合成输入的路径和形状。

## 用现有 PyTorch 项目

在能够运行目标项目的 Python 环境里，从本仓库根目录安装。已安装适配本机的 PyTorch 时可以使用 `python -m pip install -e .`。首次预览版提供本地 wheel 和源码包。

```sh
python -m pip install -e '.[torch]'
python -m nnde run --source --json trace.json -o debug.html examples/project.py 16
```

切换到自己的项目目录，保留原来的配置、输入和启动参数。把 NNDE 选项放在入口前，入口后面的参数会传给原程序。脚本入口默认以脚本所在目录为项目根，包入口默认以当前目录为项目根。

```sh
nnde run --root . --source --json trace.json -o debug.html scripts/predict.py --input sample.wav
nnde run -m --json trace.json -o debug.html my_package.predict --input sample.wav
```

打开 `debug.html` 即可检查本次运行。也可以把服务器生成的 JSON 拖进本地查看器。无需给原模型注册钩子、修改 forward 或编写适配器。

![PyTorch 实测，残差支路、源码位置、输入与输出](docs/torch.png)

| 想查什么 | 操作与限制 |
| --- | --- |
| 哪一层维度变了 | 在总览展开形状变化列表，按首个输入和输出筛选。多端口算子可手动切换 |
| 哪一步产生了异常数值 | 点首个非有限值，检查输入端口再沿来源回溯。统计覆盖采集到的可读张量，最小值、均值与最大值只计算有限值 |
| 脚本中途报错 | 已有事件时，未捕获的普通异常会留下部分记录，命令以非零状态退出。仅当异常可对应到失败算子时才标出该算子。没有事件或进程被强杀时无法恢复 |
| 想减少开销 | 默认记录最多 100000 个事件。用 `--limit` 调整，达到上限会标记截断。用 `--sample 0` 关闭数值采集，保留形状、类型和依赖 |
| 想看源码 | `--source` 写入命中的项目源码行。默认保留文件名和行号。分享前检查数据、路径、异常信息和代码 |

**只运行信任的入口。** 命令会实际执行程序，包括它的网络请求和写文件操作。追踪会增加同步、内存和耗时。优先用短输入和单进程 eager 推理。编译段、自定义内核、子进程和图外计算的内部细节可能不可见。默认的 PyTorch 数值预览为局部切片与抽样，无法从 JSON 还原全部激活或再次运行模型。

### 复现两种常见错误

离线练习页 `NNDE-Debug-Lab-0.1.0.html` 把正常记录和两个故障放在同一个下拉列表中。也可以用源码里的[故障样例](examples/debug_failures.py)生成。

```sh
nnde run --root . --source -o shape.html examples/debug_failures.py shape
nnde run --root . --source -o nan.html examples/debug_failures.py nan
```

第一条命令故意以状态 1 退出。打开 `shape.html` 点 **算子失败**，可以看到上一层输出 4 个特征，而下一层需要 5 个。第二条命令正常执行完毕，但在 `nan.html` 里点 **首个非有限值** 可以发现除法输出了 1 个 NaN 和 3 个 Inf。切换到第二个输入，沿来源找到全零的分母。

## 在浏览器里运行自己的 ONNX

拖入内嵌权重的单文件 ONNX，先看主图。点 **运行推理**，输入 JSON 数组或导入 NPY、按输入名组织的 NPZ。模型外的图像归一化、分词和特征提取需要提前完成。先选较短序列或较小批次，保留中间张量可能显著增加内存占用。

- 图中的依赖来自 ONNX 声明。推理成功后，浏览器通过 ONNX Runtime Web 的 WASM CPU 后端取得主图端口值。控制流子图和融合算子的内部没有展开。
- 在同一个已打开的模型上重跑，会按张量名与上次成功结果对照。形状、类型匹配时，对非参数张量累计最多逐元素比较 200 万个值，超过预算的整张张量只展示可用摘要。差异列表不能证明其他张量逐元素相等。
- 输入有误时保留上次成功结果。清除推理结果后只显示静态图。外部权重、部分低精度和自定义算子可能无法运行。

## 对比 PyTorch 和 ONNX 的数值

下载发行包中的 `NNDE-Viewer-0.1.0.html` 并用 Chrome 或 Edge 打开。也可以从源码根目录构建单文件页面，这一步只需要 Python 3.10+ 标准库。

```sh
python -m nnde viewer -o viewer.html
```

1. 选择首页蓝色 **CAM++ · Tensor Diff** 卡片。看整张结构图和右侧对齐覆盖率。
2. 点 **首个超差**。图会展开到 `#52 avg_pool1d`，右侧列出 PyTorch 与 ONNX 的同一位置、最大绝对差、平均绝对差和余弦相似度。
3. 点 **输入来源 #49** 回看池化前的张量。返回首个超差点，再点 **切换到对照副本**。原始记录与对照记录使用同一个输入，当前层保持不变。
4. 点左上角项目名可回到首页。其他离线记录包括 ECAPA-TDNN、Whisper Tiny、ResNet-18 和普通 Python 项目。选 **运行 ONNX 示例** 可以在浏览器中修改输入并重新推理。

图中红色感叹号标出首个超差所在的范围，橙色 Δ 标出其他超差，绿色对勾代表该范围内有可比端口且均通过。灰色短横线表示没有可靠配对。未对齐端口不会被统计为通过。

### 对比自己的模型

从源码安装，再运行一个不需要下载权重的双分支示例。

```sh
python -m pip install -e '.[diff]'
python examples/diff_example.py changed.onnx --change
python -m nnde diff examples.diff_example:make changed.onnx --json report.json -o diff.html
```

示例把 ONNX 副本的 gate 偏置增加 0.25。打开 `diff.html`，可以看到偏差首先出现在该分支的 Gemm。移除 `--change` 重新导出即可生成无改动版本。

已有 PyTorch 实例时，可直接调用 Python 接口。请先加载与 ONNX 对应的权重，使用相同预处理得到的输入。

```python
from nnde import build
from nnde.diff import compare

report = compare(model.eval(), (x,), "model.onnx", atol=1e-4, rtol=1e-4)
build(report, "comparison.html")
print(report["diff"]["first"])
```

跨框架对比由本地 Python 程序完成。比较使用完整的已对齐张量，HTML 和 JSON 保存摘要与局部预览。**首个超差表示本次运行中最早观测到的超差端口**。导出融合、不可见算子和多条独立分支都可能影响判断。请查看[对齐依据、容差与局限](docs/tensor-diff.md)。

## 数据来自哪里

PyTorch 记录描述给定输入下观测到的路径。ONNX 依赖来自模型文件，数值来自推理。可选的仓库静态分析与无权重 Forward 用于探索结构，推断连线、合成输入与形状推演均不能证明真实激活值。查看右侧证据说明可区分来源。

[发行说明](CHANGELOG.md) · [贡献与测试](CONTRIBUTING.md) · [隐私与安全](SECURITY.md) · [调试实测](docs/validation.md) · [发布检查](docs/release.md) · [进阶用法与历史记录](docs/history.md) · [MIT](LICENSE) · [第三方声明](THIRD_PARTY.txt)

## 开发与发布

参见[发布步骤与 GitHub 主题](docs/publishing.md)、[第三方许可及演示来源](docs/licenses.md)和[安全说明](SECURITY.md)。完整回归测试需要先查看[上游来源](docs/fixture-sources.md)，再运行 `python -m deploy.fixtures`。普通用户无需下载测试配置。
