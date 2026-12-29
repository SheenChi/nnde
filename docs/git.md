# Git 仓库与发布说明

项目名为 Neural Network Dataflow Explorer，建议仓库名为 `nnde`。主分支为 `main`，首个本地版本使用带注释的标签 `v0.1.0`。本仓库从整理后的文件建立一次初始提交。旧工作目录内的预览包、模型权重、缓存和个人启动配置不进入 Git 历史。

## 使用本地仓库

```sh
git status --short --branch
git log --oneline --decorate -5
git tag --list
git switch -c feature/my-change
python -m pip install -e '.[diff]'
python -m unittest discover -s tests -p 'test_diff.py' -v
```

提交前检查 `git diff --check` 和 `git diff --cached`。新模型尽量只提供最小可复现测试，不在匹配逻辑里识别仓库名。详见[贡献指南](../CONTRIBUTING.md)。

## 从 Git bundle 恢复版本

发行附件中的 bundle 保留初始提交和标签。源码 ZIP 不含 .git 目录。

```sh
git clone NNDE-0.1.0.bundle dataflow-explorer
cd dataflow-explorer
git show --stat v0.1.0
python -m nnde viewer -o viewer.html
```

## 首次公开托管

先在托管平台准备一个空仓库，并核对当前提交作者、许可、演示数据、视频和历史记录。下面的命令供决定公开后使用，当前分发包不设置远端。

```sh
git remote add origin "${REPOSITORY_URL:?请先设置远端仓库地址}"
git remote -v
git push --set-upstream origin main
git push origin v0.1.0
```

[发布说明](publishing.md)中提供 GitHub 简介、Topics 设置命令和 Hugging Face Spaces 部署步骤。

## 目录与检查

| 路径 | 用途 |
| --- | --- |
| nnde/trace.py | PyTorch 事件、调用栈、激活快照 |
| nnde/diff.py | 通用端口匹配、ONNX 推理和数值误差 |
| nnde/web/diff.js | 图上标记、首个超差和详情导航 |
| nnde/web/gallery-index.json | 独立示例清单和对照切换关系 |
| nnde/web/gallery.json.gz | 可离线加载的示例记录 |
| examples/ | 小型示例和本地模型采集入口 |
| tests/ | 单元、浏览器和保留样本回归 |
| deploy/ | 静态站与本地发行包构建 |

GitHub Actions 配置提供 CPU 和离线浏览器基础测试。完整的[本地发布检查](release.md)另需模型依赖、网络与充足内存。运行 `python -m deploy.build_space path/to/empty-folder` 可生成纯静态站点。静态站可以运行浏览器 ONNX 推理和查看已生成的 Tensor Diff，跨框架采集需要本地 Python。
