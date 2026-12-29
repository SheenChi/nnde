# 参与开发

Before full regression tests review docs/fixture-sources.md and run `python -m deploy.fixtures` from the project root. Restored metadata stays local and is excluded from packages.

请从一个可复现的调试问题开始，注明 Python、PyTorch、浏览器版本，以及失败前最后一次操作。优先提供可分享的最小模型和合成输入。

## 本地检查

从源码根目录执行。前三条测试覆盖 CLI 入口、执行结果、报错保留和数值边界。浏览器测试还需 Node、playwright-core 及 Chrome。

```sh
python -m pip install -e '.[torch,onnx]'
python -m unittest discover -s tests -p 'test_debug.py'
python -m unittest discover -s tests -p 'test_capture.py'
python -m unittest discover -s tests -p 'test_diff.py'
npm install --no-save --no-package-lock playwright-core
export CHROME_BIN=/path/to/chrome
RUN="$(mktemp -d)"
python tests/verify_debug.py "$RUN"
node tests/dataflow.cjs "$RUN/demo.html"
node tests/diff-browser.cjs "$RUN/demo.html"
```

浏览器测试使用离线上下文。完整的[发布检查](docs/release.md)还会访问公开仓库，并需要额外的模型依赖。请在独立工作目录保留输出，不要将本地 trace 或真实数据提交进仓库。

## 改动约定

1. 通用规则根据算子、调用栈、端口或模型声明工作。模型名称、示例标题和仓库 ID 只能出现在样本、文档和测试里，不能决定解析结果。
2. 追踪变更需要对照原始执行结果，并覆盖中断、复用、分支或重命名中相关的情形。不要把推测的静态路径标成实测。
3. 交互改动要保留折叠和展开时的张量依赖，检查中英文、不同背景、无数值记录和键盘操作。为问题补充回归测试。
4. 新增分发资源需注明来源、版本和许可。不要把私有模型、下载缓存、用户输入或机器路径放进示例。
