# ModelBench 验证记录

验证日期：2026-11-07。本轮五模块扩展证据见 [五模块记录](evidence/five-module-validation.json)；后文保留 [首版历史证据](evidence/local-validation.json)，两轮源码快照与实验参数分别记录。

## 本轮五模块扩展验收

五个模块均已有可运行实现并做了本机验证。Windows 244 项测试通过、88 个子测试通过，缺少 torch 的 2 项真实张量测试明确跳过；Linux 246 项测试及 88 个子测试全部通过，无跳过。Windows 保留 Starlette 弃用警告。未运行远端 CI。

| 模块 | 本轮真实验证 | 结果 |
|---|---|---|
| PyTorch 批量推理 | RTX 3060 Laptop，batch=1/2/4，各 4 题 | 三组均 0 执行错误、2/4 正确，输出一致 |
| vLLM 指标采集 | 4 个流式请求，前后 Prometheus 快照 | 0 错误、2/4 正确；输入179、输出20、成功请求4的全局增量 |
| Ray 分片 | 2 个在途分片，每片2题，每任务0.5 CPU | 4 题执行完成、0错误、2/4正确 |
| Ray 故障恢复 | 私有Worker主动退出一次 | worker_crashes=1，recovered=true |
| PaiCLI 脚本化契约 | 2个正常任务、2个负向约束任务 | 正常2/2，负向2/2；2次拦截、0实际违规 |
| PaiCLI 实际模型 | 本机Qwen0.5B，读文件与写文件两题 | 完整任务0/2，0执行错误、0实际违规 |

实际模型读任务没有调用 read_file，答案也错误；写任务成功调用 write_file 并写对内容，但未满足明确要求的最终回答，因此完整任务仍失败。保留各断言和原始回答，没有放宽评分以提升成绩。该结果证明平台能暴露工具调用和指令遵循缺陷，不证明小模型已具备可靠 Agent 能力。

batch=1/2/4 的整轮墙钟分别为 18.886、9.006、8.182 秒，每轮重新加载模型、无单独预热，每配置仅一轮，不能作为稳态提速结论。每轮有效输入179 tokens、输出20 tokens；逐题输出长度为2/2/2/14，早停后 padding 未计输出。批量模式每条样本保留整批等待时间，另按 batch_id 去重统计批次延迟。批量实验使用已保存的独立源码快照；后续修订的报告字段以最终集成实验为准。

本轮 vLLM 用 scripts/serve_vllm_agent.sh：max_model_len=4096、max_num_batched_tokens=4096、max_num_seqs=4，开启 auto tool choice 与 hermes parser；其余显存参数沿用0.55/eager/关闭前缀缓存。普通文本请求 max_new_tokens=64，Agent 请求 max_tokens=128。模型与权重沿用下文固定版本，没有新增模型下载。

vLLM 0.11 返回 kv_cache_usage_perc，缺少旧名 gpu_cache_usage_perc，故 delta.status=partial；可用计数器仍保留，不补零。所有服务指标是全局窗口；本次启动独立本机服务且按顺序实验，但平台本身不保证排除其他客户端。服务采样开销不计入推理墙钟。实际模型版本不能仅靠 HTTP 返回名称核验。

独立审查后增加回归：重试总等待和最终尝试分开；对照检查已知设备差异；可选指标异常不影响任务结果；Agent 拒绝截断/矛盾响应与超期成功；PaiCLI 直接编译冻结源码字节，防旧字节码和源码变化造成身份错配。API取消测试等待工作线程清理后再验队列容量，消除了终态写入与清理之间的测试竞态。

本轮已更新中英文 README、使用指南、验证记录及对应 PDF；HTML 在桌面和390px宽度检查。多机Ray、多GPU、HDFS、消息队列、多模态、通用补丁执行沙箱、大规模保留集和云GPU仍未验证。没有开通云资源。

复现：`python scripts/batch_probe.py --help`；其余参数与 PaiCLI 命令见 README_ZH.md。完整本地记录保留在 runs/batch-local-002 和 runs/five-modules-004，包含逐题 JSON/HTML、冻结输入、配置、源码摘要和数据库。仓库仅发布经检查的证据摘要及合成任务。

## 首版历史验收结论

Windows 基础流程、Linux 完整测试、PyTorch 单卡推理、vLLM 流式服务、并发实验、本机 Ray 调度和 Worker 崩溃恢复均已执行通过。服务在实验后关闭；未开通云实例、未使用付费模型接口。

Windows：128 项测试通过，88 个子测试通过；缺少 torch 的真实微型张量测试明确跳过 1 项，另有 Starlette 测试客户端弃用警告。Linux：129 项测试、88 个子测试全部通过，无跳过，包含实际创建并执行微型 Transformers 模型的测试。

## 固定环境与输入

| 项目 | 实际配置 |
|---|---|
| 系统 | Windows 主机、WSL Ubuntu；GPU 环境保存在 Linux 用户目录 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU，6 GB；驱动 610.74 |
| Python | Windows 3.12.14；Linux 3.12.3 |
| 推理引擎 | PyTorch 2.8.0 / CUDA 12.8，Transformers 4.57.6，vLLM 0.11.0 |
| 调度与接口 | Ray 2.48.0，httpx 0.28.1，FastAPI 0.162.0 |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct，本地 safetensors 权重，FP16 推理 |
| 生成设置 | temperature=0，max_new_tokens=32；Transformers 使用聊天模板 |

模型 revision：`7ae557604adf67be50417f59c2c2f167def9a775`。

权重 SHA-256：`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`，大小 988097824 字节。导出记录时重新计算权重哈希，与下载清单一致。权重及本机缓存不随源码上传。

数据为 examples/text-smoke.jsonl 的 4 道开发冒烟题。规范化摘要：`8e379de50a8e1ed0b04cd42c21cbaf6f580a989481f224c7e394fa71e896d5fd`。没有独立保留测试集、人工质量复核或统计显著性结论。

vLLM 监听 127.0.0.1:18000；max_model_len=1024、max_num_seqs=4、max_num_batched_tokens=1024、gpu_memory_utilization=0.55、swap_space=1。使用 eager 模式，关闭前缀缓存；默认生成配置来自模型文件，请求显式覆盖 temperature 和 max_tokens。完整命令在 scripts/serve_vllm.sh。

## 实际实验结果

每个配置先独立预热 1 题，再运行 3 轮，每轮 4 题。下表中的请求数量包含同一题的重复执行，不是 12 道不同题；耗时和吞吐列为三轮中位数，P95 列为“各轮四次请求的 P95 再取中位数”。单位为秒和 token/s。

| 后端 / 并发 | 正确 / 请求 | 整轮墙钟 | 请求 P95 | TTFT P95 | 整轮 token/s |
|---|---|---|---|---|---|
| PyTorch / 1 | 6 / 12 | 5.050 | 0.314 | 无 | 3.96 |
| vLLM HTTP / 1 | 6 / 12 | 0.586 | 0.177 | 0.039 | 34.12 |
| vLLM HTTP / 2 | 6 / 12 | 0.442 | 0.183 | 0.070 | 45.24 |
| vLLM HTTP / 4 | 6 / 12 | 0.378 | 0.267 | 0.121 | 52.85 |

PyTorch 共 12 次、vLLM 共 36 次测量请求，均无执行错误；每轮输出用量为 20 tokens。每轮评分均为 2/4：两个算术题通过，复制题输出 Apple 与小写 apple 不一致，JSON 题输出代码围栏而未通过严格 JSON 解析。系统保留这些失败，不放宽评分以提高分数。

PyTorch 测得峰值张量分配显存约 961.38 MiB；这是 torch.cuda.max_memory_allocated 的口径，不是整张卡或整个进程的总显存。非流式路径没有 TTFT，记录为 null。

上述墙钟包含任务初始化、调度和持久化。PyTorch 每轮重新加载模型，vLLM 在请求前完成加载，因此不能用表中吞吐或墙钟宣称两种后端的公平加速倍数。4 题规模只证明链路可用，不能据此声称模型质量可靠或得到稳定吞吐上限。HTTP 服务名称及请求 revision 也不能单独证明远端权重身份；本轮用本地部署文件摘要额外核对。

## 故障与工程验证

- 本机 Ray 以并发 2 调用 vLLM：4 个样本全部执行完成、0 错误，规则评分仍为 2/4。
- 独立故障探针第一次主动退出私有 Worker，第二次重试恢复；实际返回 worker_crashes=1、recovered=true。探针关闭自身集群，原始运行日志不随源码发布。
- 自动化测试覆盖幂等结果写入、运行锁、仅补未提交样本、终态补齐、批次恢复、清单原子保存、源文件/环境变化拒绝恢复和重复并发参数拒绝。
- HTTP 测试覆盖断流、总超时、缺失 usage、鉴权失败、模型名缺失/变化；缺失值不被估造为实测。
- 本机真实 API 提交返回 202，查询完成，HTML 报告返回 200；报告在桌面及 390px 手机宽度下检查，无页面横向溢出。
- wheel 构建成功，隔离 sys.path 从 wheel 导入 CLI 并执行 doctor 成功；中英文 README、使用指南和本记录同步生成 PDF。

## 对岗位能力的补充

| 岗位方向 | 本项目已提供的证据 | 仍需补充 |
|---|---|---|
| PyTorch / vLLM 推理部署 | 实际单卡加载、生成、显存记录和流式服务 | 更大模型、多 GPU、长上下文与稳态压测 |
| 自动评估 | 冻结数据、规则评分、完整分母、报告、实验恢复 | 更大保留数据集、人工复核和评价指标有效性 |
| 后端 / Ray | API 边界、SQLite 协调、本机 Ray 调度与崩溃恢复 | 多机部署、生产消息队列、HDFS |
| Agent 工程约束 | 可复用的执行记录与验证接口基础 | 尚未接入 Coding Agent 沙箱、补丁验题及 Agent 反馈闭环 |
| 多模态 | 当前文本协议与适配边界 | 多模态模型、数据集及真实部署验证 |

这是一份可运行的本机首版，不能替代学历、毕业时间、沟通能力或本人贡献经历的核验。下一阶段优先扩大并保留评测集，再按明确的模型、并发和预算选择云 GPU，执行大模型/长上下文实验；本轮不自动租赁资源。

## 复现入口

从 README_ZH.md 的安装步骤开始，分别执行 PyTorch 命令、scripts/serve_vllm.sh 与 scripts/campaign.py。使用同一模型 revision、数据摘要和固定引擎依赖，保留生成的 campaign.json、逐轮 JSON/HTML 和数据库。批次恢复使用 `python scripts/campaign.py --resume --out <原批次目录>`。相同版本不保证不同硬件、负载或数值内核得到完全相同的时延。
