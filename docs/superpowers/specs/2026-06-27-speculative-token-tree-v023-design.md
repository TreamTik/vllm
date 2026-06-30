# v023 上游支持 speculative_token_tree 设计

## 背景

当前对标上游版本为 `/root/worktrees/vllm-v023`。该版本的 `SpeculativeConfig` 已支持多种 speculative decoding 方法，但没有公开的 `speculative_token_tree` 配置字段。与此同时，下游 `vllm-ascend` 仍保留了部分 tree attention 相关测试和残留逻辑。

本次工作的第一阶段只面向上游 `v023`：为 `speculative_token_tree` 建立正式的公共配置入口、校验规则和公共框架透传路径，为后续 Ascend 下游兼容提供稳定基线。

## 目标

第一阶段目标：

- 在 `SpeculativeConfig` 中正式新增 `speculative_token_tree`
- 允许用户通过 `--speculative-config` 传入该字段
- 为该字段定义稳定、可测试的语义和校验规则
- 在 speculative decode 公共路径中识别并透传该字段
- 对未实现 tree execution 的平台或后端显式报错

第一阶段不包含：

- CUDA / CPU 通用 tree attention 执行实现
- Ascend 下游兼容实现
- 为所有 speculative 方法启用 tree 模式
- 新增顶层 CLI 参数 `--speculative-token-tree`

## 范围

第一阶段只允许 `speculative_token_tree` 用于以下 speculative 方法：

- `eagle`
- `eagle3`
- `mtp`
- `dflash`

以下方法在第一阶段显式不支持该字段，传入时应报错：

- `draft_model`
- `medusa`
- `ngram`
- `ngram_gpu`
- `suffix`
- `extract_hidden_states`
- `custom_class`

其他 speculative 方法未来是否需要支持 `speculative_token_tree`，后续单独评估。

## 设计原则

- 最小改动：优先复用现有 `SpeculativeConfig`、`EngineArgs` 和 proposer 主干路径
- 明确边界：第一阶段只做公共接口与公共框架支持，不假装已经具备通用 tree backend
- 不静默降级：当前 backend 未实现 tree execution 时必须显式失败
- 兼容下游：让下游 Ascend 后续只需补 proposer / attention backend 侧实现，而不需要重新发明配置语义

## 字段定义

新增字段：

```python
speculative_token_tree: str | None = None
```

该字段只通过 `--speculative-config` 子字段传入，不新增顶层 CLI 快捷参数。

## 字段语义

`speculative_token_tree` 的外部类型保持 `str | None`，内部语义定义为：

- 它表示一棵 speculative draft tree 的节点路径列表
- 每个元素表示一个节点从根出发的路径
- 每条路径是一个可取 `len()` 的非空序列
- 整棵树是这些路径组成的列表或可迭代

示例：

```python
"[(0,), (0, 0), (0, 1)]"
```

表示根下先扩出路径 `(0,)`，再扩出其两个子路径 `(0, 0)` 和 `(0, 1)`。

为避免对外接口不稳定，配置对象对外仍保留原始字符串；内部增加规范化 helper，供 proposer 和 backend 消费。

## 校验规则

建议在 `SpeculativeConfig` 内新增统一解析与校验逻辑，规则如下：

1. 字段为 `None` 时，视为未启用 tree 模式
2. 非 `None` 时，必须能被 `ast.literal_eval` 成功解析
3. 解析结果必须是非字符串的可迭代
4. 每个元素都必须是非字符串的、可取 `len()` 的非空序列
5. 每条路径必须唯一
6. 每条长度大于 1 的路径，其父路径 `path[:-1]` 必须存在
7. 所有路径必须可比较，便于规范化和稳定排序
8. 第一阶段不强制路径元素必须为 `int`，只要求它们是 `literal_eval` 后可比较的字面量值

建议新增内部 helper：

- `parsed_speculative_token_tree`
  - 返回规范化后的 `tuple[tuple[Any, ...], ...]`
- `use_speculative_token_tree() -> bool`
  - 判断当前是否启用 tree 模式

## 与 num_speculative_tokens 的关系

建议统一规则如下：

- 若只给出 `speculative_token_tree`，则自动推导
  - `num_speculative_tokens = len(parsed_speculative_token_tree)`
- 若同时给出 `speculative_token_tree` 和 `num_speculative_tokens`
  - 两者必须一致，否则报错
- 若两者都未给出
  - 保持当前错误逻辑不变
- 若只给出 `num_speculative_tokens`
  - 保持当前非 tree 路径行为不变

该设计保证 tree 模式下 token 数与 tree 结构保持单一真源，同时不破坏现有非 tree speculative decode 使用方式。

## 公共框架接入点

第一阶段的上游支持，应至少覆盖以下层面。

### 1. 配置层

文件：

- `vllm/config/speculative.py`

职责：

- 新增 `speculative_token_tree` 字段
- 实现解析、规范化和校验
- 实现与 `num_speculative_tokens` 的联动
- 约束只有 `eagle/eagle3/mtp/dflash` 可使用该字段
- 将 tree 配置纳入 `compute_hash()`，因为它会影响 speculative 路径的计算形态

### 2. 参数构造层

文件：

- `vllm/engine/arg_utils.py`

职责：

- 保持现有 `--speculative-config` 字典入口不变
- 不新增顶层 `--speculative-token-tree`
- 通过现有 `SpeculativeConfig(**self.speculative_config)` 路径自然接入新字段

本设计假设该层不需要额外复杂改动，只需要测试确认新字段能正确流入配置对象。

### 3. proposer 公共基类

文件：

- `vllm/v1/spec_decode/llm_base_proposer.py`

职责：

- 作为 tree 配置进入 proposer 的公共接入点
- 在基类中统一持有规范化后的 tree 结构
- 提供默认的“tree execution 尚未实现”显式报错逻辑
- 为后续下游或上游具体 proposer 覆盖该行为提供稳定扩展点

### 4. speculative 方法分发层

文件：

- `vllm/v1/worker/gpu_model_runner.py`
- `vllm/v1/worker/cpu_model_runner.py`

职责：

- 保持现有 proposer 分发逻辑基本不变
- 在 tree 模式下，对不支持的方法或不支持的平台给出明确错误
- 第一阶段 CPU 路径明确拒绝 tree execution
- GPU 路径仅保证公共接口已识别该字段，不承诺当前上游 backend 已具备通用 tree execution 能力

## 方法适配策略

第一阶段不为每个方法单独实现 tree execution。策略如下：

- `eagle/eagle3/mtp/dflash`
  - 允许进入 tree 模式
  - 可消费 tree 配置
  - 若当前 backend 未实现 tree execution，则显式报错
- 其他方法
  - 构造 `SpeculativeConfig` 阶段直接报错

这样可以先把上游公共契约立住，再由后续实现补齐具体平台能力。

## 错误行为

以下情况都应明确抛出异常，而不是静默忽略或隐式降级：

- `speculative_token_tree` 解析失败
- tree 结构不合法
- tree 与 `num_speculative_tokens` 不一致
- 不支持该字段的方法试图使用 tree
- 当前平台或当前 attention backend 尚未实现 tree execution

错误信息应尽量直接指出：

- 字段已经被识别
- 当前失败原因是方法限制、结构非法，还是 backend 未实现

## 测试策略

第一阶段新增自动化测试，以接口契约和拒绝行为为主，不以真实 tree execution 为目标。

### 配置层测试

- `SpeculativeConfig` 能接受合法 `speculative_token_tree`
- 非法字符串、空路径、重复路径、缺父路径时明确报错
- 只给 tree 时自动推导 `num_speculative_tokens`
- 同时给出 tree 和 `num_speculative_tokens` 且不一致时报错

### 参数构造测试

- `--speculative-config='{\"method\":\"eagle\", ...}'` 能正确传入 `speculative_token_tree`
- 不新增顶层 `--speculative-token-tree`

### 方法边界测试

- `eagle/eagle3/mtp/dflash` 允许带 tree 字段进入配置
- 不支持的方法带 tree 字段时明确报错

### 运行期拒绝测试

- 当前未实现 tree backend 的 CPU / GPU 路径在 tree 模式下应明确失败
- 错误信息应说明是 backend 或 execution 能力未实现

### 回归测试

- 不传 `speculative_token_tree` 时，现有 speculative decode 行为不变
- 现有 `eagle/dflash/mtp` 相关测试不应被破坏

## 验收标准

满足以下条件即视为第一阶段完成：

- `SpeculativeConfig` 正式支持 `speculative_token_tree`
- 该字段具备明确且可测试的语义与校验规则
- 该字段只对 `eagle/eagle3/mtp/dflash` 开口
- `--speculative-config` 能正确传入该字段
- 公共 speculative decode 路径能识别并透传该字段
- 未实现 tree execution 的 backend 会显式失败
- 文档中明确声明：
  - 第一阶段只完成上游公共接口与公共框架支持
  - Ascend 下游兼容属于下一阶段
  - 其他 speculative 方法是否支持，后续再评估

## 后续阶段

第二阶段再考虑：

- 下游 `vllm-ascend` 的最小兼容实现
- Ascend proposer / attention backend 对 tree execution 的真实支持
- 真实 tree execution 的功能测试
- 其他 speculative 方法是否需要支持该字段
