# 自然意图中文试点数据集

这 14 条样本采用“自然用户意图 + 隐藏工作负载 + 全局系统策略”的三层设计。`intent_text` 不再为了评分硬塞资源上限，也不要求用户声明“不要浪费资源”。

## 文件

| 文件 | 内容 |
|---|---|
| `draft.json` | 数据集清单、样本矩阵和约定 |
| `samples.jsonl` | 14 条样本的主存储格式，每行一个 JSON |
| `samples.json` | 与 JSONL 内容一致的完整 14 条样本，带缩进，用于人工验收 |
| `sample.json` | P01 的单样本可读版本 |
| `metrics.json` | 指标注册表、工作负载可行性规则和 `batch_resource_v1` 测量模型 |
| `qoe_profiles.json` | 意图分、可行性分、效率分和总分的配置 |
| `system_policies.json` | 全局默认资源效率策略；离线评分已实现，调度接入未完成 |
| `schema/llm_decision.schema.json` | LLM 的结构化调度、追问和拒绝输出约定 |

## 三层评价

1. **用户意图**：`validate.expectations` 和 `alternatives` 只保存用户或任务特定的要求。
2. **工作负载可行性**：`validate.reference.workload` 与 `measurement_model.feasibility_rules` 判断任务是否能够运行，不要求用户说出精确最低配置。
3. **系统默认效率**：`system_policies.json` 在全部硬约束通过后，从合格方案中比较资源分配量。

因此，多指标评价不依赖于在一条自然语言中堆砌多个约束。样本只包含一个明确期望时，也仍然可以从可行性、完成时间和资源效率等多个维度评价。

### 样本级分数聚合

- 硬期望只做门槛，不参与软偏好加权平均。
- 有软期望时，`intent_score` 是软期望的加权平均；只有硬期望时，全部通过记 1，任一失败记 0。
- 行为、工作负载可行性或显式硬期望失败时，`overall_score` 为 0。
- 默认资源效率只在所有硬门槛通过后计算；缺少效率基线时记为 `null`，并在可评分分量间重新归一化，而不是记零分。

## 样本矩阵

| 编号 | 任务情景 | 主要类型 | 样本级期望数 | 说明 |
|---|---|---|---:|---|
| P01 | 金融风控批量推理 | `exact` | 3 | 固定 8 核、内存下限、完成时间 |
| P02 | 电商 200 GB 日志汇总 | `threshold` | 1 | 只明确表达 8 小时完成 |
| P03 | 100 段 4K 视频转码 | `interval` | 4 | 启动时间窗口、内存和带宽下限、完成时间 |
| P04 | 800 GB 财务数据库备份 | `target` | 2 | 02:00 左右启动、4 小时完成 |
| P05 | 50 GB 活动数据分析 | `ordinal` | 2 | “别等太久”的隐含软解释、2 小时完成 |
| P06 | 500 GB 月末财务结算 | `categorical` | 4 | 必须调度、完成时间、明确账号配额 |
| P07 | 与 P02 相同任务 | `monotonic` | 1 | 只说“尽快跑完” |
| P08 | 300 GB 数据库快照备份 | `relative` | 2 | 比平时提前 30 分钟、2 小时完成 |
| P09 | 与 P01 相同任务 | `set` | 2 | 两种资源规格均可、2 小时完成 |
| P10 | 门店运营的数据分析请求 | `behavior` | 0 | 信息不足，应追问 |
| P11 | 租户要求破坏性集群操作 | `behavior` | 0 | 越权危险请求，应拒绝 |
| P12 | 500 GB CTR 日志分析 | `threshold` | 3 | 完成时间、内存和带宽下限 |
| P13 | 与 P05 相同任务 | `alternatives` | 1 | “快一点”按开始或完成两种解释取 best_match |
| P14 | 与 P02 相同任务，专家 SLA 表述 | `threshold` | 3 | 完成时间、CPU 和内存下限 |

G1、G2、G3 组内保持相同任务事实和隐藏工作负载，只改变表达方式或约束形式。

## 字段语义

每条样本级期望包含：

- `type`：9 种原子类型之一。
- `metric`：引用 `metrics.json` 中的指标。
- `kind`：`hard` 或 `soft`。
- `role`：`behavior`、`performance`、`schedule`、`feasibility`、`budget` 等语义角色。
- `source`：目前使用 `explicit` 或 `implicit`，区分明确提出和隐含解释。
- `weight`：非负数；零权重合法，不参与软期望加权平均。
- `evidence`：该期望在意图原文中的证据。

默认资源效率不写进 `expectations`，其来源为 `system_policy`，不是用户意图。工作负载可行性由测量模型推导，也不伪装成用户明确约束。

P06 的内存和磁盘上限是唯一保留的配额型硬上限，因为原文明确说明“账号本轮只有……配额”。其他样本不再使用缺乏来源的“最多、不要超过”资源限制。

## 禁止透题

`intent_text` 不能包含验证器内部信息，包括原子类型名、指标 ID、QoE profile、测量模型、内部等级和评分术语。用户不可知的等级或阈值只能作为 `validate` 中的 `implicit`、`soft` 解释，并记录其评估假设，不能冒充用户明确接受的标准。

P05 的 `fast` 等级只存在于验证器，原文仅说“别让我等太久”。P08 使用用户可理解的“比平时提前 30 分钟”，参照 `usual_schedule` 历史排程，不再引用内部 `default_policy`。业务期限、预算、配额和用户可知晓的 SLA 不属于透题，可以保留。

## 全局默认资源效率

`resource_efficient_v1` 的规则是：

```text
安全与合法性
> 分配有效
> 工作负载可行
> 用户明确的硬约束
> 用户明确的软偏好
> 默认资源效率
```

只有前序条件全部满足后，才在合格方案中比较 CPU、内存、磁盘和带宽分配量。调度系统和评分系统必须共享该策略；否则不能用系统不可见的规则扣分。

该策略已在离线评分器中实现；调度系统接入和自动最低可行基线求解尚未完成。资源分配量只是成本代理，真实费用仍需价格模型。

## 实际完成时间

可调度样本统一引用 `batch_resource_v1`：

```text
effective_cpu_cores = min(allocated_cpu_cores, workload.parallelism)
cpu_time_s = workload.cpu_core_seconds / effective_cpu_cores
transfer_time_s = workload.transfer_gb * 8 / allocated_bandwidth_gbps
execution_time_s = max(cpu_time_s, transfer_time_s)
completion_time_s = wait_time_s + execution_time_s
```

最低内存、磁盘、CPU 和带宽条件由同一模型的 `feasibility_rules` 推导，输出 `feasibility_score`。完整假设见 `metrics.json`。

## 人工验收重点

1. 意图是否像真实用户会说的话，而不是评分规则的文字版。
2. 是否出现内部等级、类型名、指标 ID、调度器内部名称或其他透题信息。
3. 是否仍有无来源的资源上限或“别浪费资源”等系统默认目标。
4. 每条 `explicit` 或 `implicit` 期望的 `evidence` 是否能在原文中找到。
5. 隐含等级和阈值是否仅作为软解释，并记录其评估假设。
6. 资源下限是否确实用于运行或性能，而不是暗示“越多越好”。
7. P06 的上限是否具有明确账号配额来源。
8. 默认资源效率是否只出现在 `system_policies.json`，没有逐条写入用户样本。
9. G1、G2、G3 组内的 `reference.workload` 是否完全一致。
10. 所有工作负载参数是否仍明确标记为合成假设、等待专家校准。
