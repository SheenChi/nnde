# 0.28 自动 Forward 盲测

**本轮最主要的限制是运行覆盖率。** 最终版的 6 个新非 Transformers 架构中，5 个恢复了静态入口，3 个完成了实例化、状态清单匹配和真实 Forward，另外 3 个没有运行证据。只有 2 个同时完成追踪且没有发现投影边差异。

## 样本与分母

引擎指纹为 `7e104c4cf7430666c2b4ef6184bf1aae0145972415900b9df5b874caf2cfcc4b`。冻结后按预设任务词和下载排序检索公开仓库，要求含候选模型源码及检查点，排除已知仓库和显式 Transformers 标签。按固定规则选择文件，未按运行是否成功更换检查点。执行之前检查源码，分组见下表。搜索是便利抽样，无法代表整个 Hugging Face。

- 14 个候选中，2 个检查点无法读取，4 个仓库包含 Transformers 导入或相对框架依赖，2 个模型文件与首轮相同。这 8 个全部保留在全量结果中。对尚未确定框架的候选，不将它们算作已确认的非 Transformers。
- 其余 6 个组成未接入过的非 Transformers 子集，含无入口与无法运行的失败样本。这里的分类依据是代码依赖，网络本身仍可能包含注意力层。
- 错连率按静态独有边除以静态预测边，漏连率按执行独有边除以实际边。端点以模块路径或作用域加函数名和调用序号对齐。损失的整段路径也计入差异。静态独有可能包含其他输入可以触发的分支。没有实际执行的样本无法计分。

| 范围 | 追踪完成 | 吻合 | 静态独有 | 执行独有 | 错连率 | 漏连率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 新非 Transformers 架构，叶子模块和选定函数 | 3/6 | 2014 | 1 | 3 | 0.050% | 0.149% |
| 同上，仅叶子模块 | 3/6 | 1916 | 1 | 3 | 0.052% | 0.156% |
| 全部候选，叶子模块和选定函数 | 5/14 | 2259 | 169 | 159 | 6.96% | 6.58% |

子集中只有 3 个成功样本，实测依赖中的 1970 / 2017 来自同一个超分辨率模型。3 个模型等权时平均错连率为 0.017%，平均漏连率为 0.051%。全量结果受到重复实现的视觉编码器影响，该实现出现大量注意力边界与上游来源对齐差异。全量与子集应同时阅读。

## 逐个仓库与版本

最后一列依次表示吻合、静态独有、执行独有的依赖对。链接固定到本次读取的仓库版本。

| 编号 | 仓库 | 范围 | 结果 | 依赖对 |
| ---: | --- | --- | --- | ---: |
| 0 | [finetunes/cnn_from_scratch_mnist-seed_3](https://huggingface.co/finetunes/cnn_from_scratch_mnist-seed_3/tree/c61e35078d04d0769a4bec90a08ab2a48cc09c78) | 相同源码 | 完成 | 12 / 0 / 0 |
| 1 | [nisarganag/mnist-dense-autoencoder](https://huggingface.co/nisarganag/mnist-dense-autoencoder/tree/9fd7999fda731cf934dd29eb234b40f8a425c58f) | 新架构 | 完成 | 11 / 0 / 0 |
| 2 | [AXERA-TECH/3D-Speaker-Meeting-Summary](https://huggingface.co/AXERA-TECH/3D-Speaker-Meeting-Summary/tree/b55d044e8eb419c779dc15c4b3e486dfe531f67e) | 无法确认 | 检查点解析失败 | — |
| 3 | [sam0310/low-light-denoise-sr](https://huggingface.co/sam0310/low-light-denoise-sr/tree/951020dc60591033aa4a044d5f87585f75cb4643) | 新架构 | 完成 | 1967 / 1 / 3 |
| 4 | [MohanadKombar/brain-tumor-unet3d-brats](https://huggingface.co/MohanadKombar/brain-tumor-unet3d-brats/tree/899942967c026512dc5b33463020b1fe79affba0) | 新架构 | 实例化失败 | — |
| 5 | [anmolsehgal/gtzan-genre-cnn](https://huggingface.co/anmolsehgal/gtzan-genre-cnn/tree/1ab829e3f1a3263cfdf166bf65fef90745e7e593) | 新架构 | 完成 | 36 / 0 / 0 |
| 6 | [laion/FlashSR_One-step_Versatile_Audio_Super-resolution](https://huggingface.co/laion/FlashSR_One-step_Versatile_Audio_Super-resolution/tree/02f023d307e5f17b915d60b731e78a9664d7029f) | 框架混入 | 入口未匹配 | — |
| 7 | [gatilin/grt-30m-omni-polar-vocoder](https://huggingface.co/gatilin/grt-30m-omni-polar-vocoder/tree/d70b47737bb6a16b29256511172f940d36f1da82) | 框架混入 | 依赖解析失败 | — |
| 8 | [bosonai/higgs-audio-v3-stt](https://huggingface.co/bosonai/higgs-audio-v3-stt/tree/2ffd1aa39f5a1266931e405cba12e404a9f994b2) | 无法确认 | 检查点解析失败 | — |
| 9 | [Akomon/ecg-latent-diffusion-monolith](https://huggingface.co/Akomon/ecg-latent-diffusion-monolith/tree/fd0b7b4a601d37f5d26e709f0c471263d9865d21) | 新架构 | 入口未匹配 | — |
| 10 | [rewicks/lidirl-lstm-aug](https://huggingface.co/rewicks/lidirl-lstm-aug/tree/71b8587bf956c06fb6c8f4e6a6a77376c148dbf1) | 框架混入 | 依赖解析失败 | — |
| 11 | [domi29/vit-table-segmentation-geometry-aware](https://huggingface.co/domi29/vit-table-segmentation-geometry-aware/tree/2e9d89ed1816ff9427e550802c2d1737104c5ced) | 相同源码 | 完成 | 233 / 168 / 156 |
| 12 | [tokenrumpun/Tiny-Malaysian-STT-CTC-PyTorch](https://huggingface.co/tokenrumpun/Tiny-Malaysian-STT-CTC-PyTorch/tree/f95e8af8ad90693e95137060b66a343285b22c7a) | 新架构 | 依赖解析失败 | — |
| 13 | [zer0int/CLIP-Registers-Gated_MLP-ViT-L-14](https://huggingface.co/zer0int/CLIP-Registers-Gated_MLP-ViT-L-14/tree/8cc90544d6c1adfae1a6cb2e3714638c122514c0) | 框架混入 | 超过资源限制 | — |

## 可以复查的差异

超分辨率模型使用循环追加卷积、PixelShuffle、LeakyReLU，再把列表展开成 Sequential。静态图从 `upsample.3` 直接连到 `tail.0`，实际路径为 `upsample.3 → upsample.4 → upsample.5 → tail.0`。两个末尾无参数层都没有出现在权重键中。冻结后保留这个反例，没有按仓库名修补。命令行重新从 URL 加载 `best.pth` 后与盲测记录的差异一致。

另外两个跑通的新模型分别是稠密自编码器和音频分类 CNN，均未发现投影差异。前者在本机 PyTorch、NumPy 版本与仓库声明不同的情况下完成，界面保留了版本提示。3D UNet 在构造时出现 NameError，ECG 仓库不能唯一恢复 Forward 入口，语音 CTC 模型的依赖解析停在 logging。后者反映了隔离执行器的导入支持范围。

## 第一轮与回归集

首次冻结选择 10 个候选，仅 1 个完成。修正版本冲突诊断、依赖处理、可达方法提取和元组构造后，同一批回放完成 4 个，扩展口径 421 对吻合、299 对静态独有、382 对执行独有。回放不是新盲测。两个批次的清单、失败原因和逐边差异均已保留。

0.27 的 8 个固定仓库使用真实 URL 重新加载。自动流程只接收入口分析结果、仓库元数据、源码和配置。7 个可执行入口全部完成，DAC 仍保留参数树。测试构造参数和输入答案没有传给执行器。固定集对照独立 CPU 记录，不代表新仓库成功率。盲测使用合成输入和随机参数，仅检查单个可运行样本的结构依赖。对运行记录本身的完整性、所有底层 ATen 操作、端口顺序、预训练结果和其他分支不作保证。
