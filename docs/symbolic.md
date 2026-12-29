# 整数表达式与条件路由

## 严格模式下能得到什么

当 Meta 只提供形状时，NNDE 尝试对有已知来源的整数或布尔表达式常量折叠。例如，输入长度 16 可以确定 `arange(16)[-1] + 1` 的结果。它不能确定恰好具有 16 个元素的一段模型激活的最大值。

- 入口包括已知整数控制量、整数范围和常量工厂。只传播支持的纯函数，如切片、变形、算术、比较、计数和归约。保留表达式摘要、计算结果和张量版本。原地写入后旧绑定失效。
- 普通张量继续走 Meta，只对小型整数及布尔分量在 CPU 上求值。单个结果上限 262,144 个元素，单次追踪累计预算 4,194,304，表达式深度上限 48。超限或未知值不会自动填充。此实现不求解任意符号方程，也不会遍历 Python 所有可达分支。
- 如果消费者需要读标量、具体布尔索引、nonzero、已知整数排序或显式传到 CPU，先尝试使用上述证据。只对仍无法确定的单元素布尔量消费用户的选择。Python 控制读不会画成虚构的激活边。
- 右侧「表达式求值」可选事件并定位。原始记录中查看 `events[i].control`，图导出中查看 `operators[i].control`。求值摘要供人阅读，不能当作可执行 Python。JSON 中首次假设以后的操作按条件路径解释。

## 路由情景

```sh
nnde forward org/repo --tokens 80 --scenario compact -o compact.html
nnde forward org/repo --tokens 80 --scenario spread -o spread.html
```

在本地服务 Hugging Face 对话框中选择「索引策略」。集中和分散会作用于未知浮点分数的 Top-K、Argmax 和按维度 Max 的索引，包括非路由用途。原有 Top-K 规则见[条件路径](conditions.md)。Max 和 Argmax 相当于选择一个位置。Max 的分数保留 Meta，索引即使没有后续消费者也可能记录为假设。假设次数不等于路由层数。直接通过 scatter 或 masked_fill 写入的负无穷排除项，在可证明掩码时会跳过。无法找出足够候选时会停止。任意包装函数、复杂别名和非标准屏蔽规则可能无法识别。

引擎观察二值选择矩阵与其累计次数阈值掩码的乘法，记录当前轴、阈值、过滤前后计数。这个算子模式可能出现在普通筛选操作中。它统计被保留的分配数，不能单独证明样本是否丢失。计数只有在本次情景下成立。

## 离线复测

```sh
PYTHONPATH=. python tests/verify_dynamic.py /tmp/nnde-dynamic
node tests/control-browser.cjs /tmp/nnde-dynamic/controls.html
```

需要[发布验收环境](release.md)。七份旧配置保存在 tests/baselines/dynamic7.json.gz。三份严格样本继续核对 855 对同父模块依赖。四份路由配置分别用严格、分散和集中方式运行，逐项检查树、调用、输入输出形状、计数和停止原因。额外一组合成输入让累计计数超过容量。CPU 对照只验证相同分配下的执行形状。没有下载预训练权重。
