# Security and data boundaries

Run only trusted projects and factories. The local tracer executes Python with your permissions. Keep the local server on loopback. Use static inspection for unfamiliar code.

Traces and reports can contain tensor values, statistics, source excerpts, paths, exceptions and confidential model details. Use synthetic inputs. Inspect every export before sharing. Disable value sampling with `--sample 0` and leave source collection off for private projects.

Local files can be viewed without upload. Public repository imports contact external hosts. Treat HTML as executable code and inspect untrusted JSON in your own viewer. Large files can exhaust local resources.

Report suspected vulnerabilities through the host’s private reporting channel when available. Otherwise ask for a private contact without including details. Keep secrets, private traces and exploit details out of public issues.

# 安全与数据边界

- `nnde run` 在当前 Python 环境实际执行目标程序，权限和副作用与本地执行相关。请仅对已审查的项目使用。对未知模型仓库优先查看静态元数据。导入本地实现、使用额外 Python 环境和运行仓库校验均需信任对应的代码及依赖。
- CLI 默认保留张量抽样、统计量及执行位置。使用 `--sample 0` 可关闭张量值采集。不要在含敏感数据的项目上开启 `--source`。文件名、异常文本、参数名、配置、路径、维度和日志也可能含有敏感信息。分享前逐项检查 JSON 和 HTML，最好用合成输入复现。
- 离线查看器内置前端依赖。打开本地 ONNX 和记录、运行示例无需上传文件。用户主动加载公开仓库时，浏览器可能访问 Hugging Face 或 GitHub。本地 Python 服务应保持在回环地址，不要直接暴露到公网。
- HTML 是可执行页面。只打开来自可信来源的 HTML。检查外部记录时，使用自己的查看器导入 JSON。模型和输入可能消耗大量内存和计算资源。请在受控环境处理不可信文件。
- 对安全问题，请通过项目托管平台的私密报告渠道联系维护者。若尚无渠道，请先仅询问联系方式。不要在公开 issue 中提交利用细节、密钥、用户数据、私有模型或完整运行记录。
