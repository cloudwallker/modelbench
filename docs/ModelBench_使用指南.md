# ModelBench 使用指南

## 项目定位

ModelBench 是本机优先的模型推理与评测工具。数据协议、结果存储、执行协调、规则评分和报告构成首版；通过适配器连接 PyTorch 或 vLLM，Ray 用于本机任务分发。它不自动租云服务器，不把依赖安装等同于能力验收。

## 安全使用前提

先阅读 [安全检查](ModelBench_安全检查.md)：历史 GPU 依赖已命中已知漏洞，requirements-gpu-linux.txt 不是新的安装建议。服务脚本默认阻止七个已审计版本并关闭跨域 origins；手动运行上游命令不受这个保护。可选 torch/ray 安装范围只表达历史兼容范围，不保证选出的版本安全；特别是当前 Transformers <5 的范围需要随 GPU 迁移重新验证。任何新环境均需完整依赖扫描和兼容测试。

HTTP 后端只接受 identity 编码，压缩响应按 unsupported_encoding 记录，原始正文限制为 4 MiB。单样本 token 数仅接受 0 到 2**31-1 的整数；旧记录中非法数值保持原始数据，报告显示缺失而不崩溃。Agent 文件预算依据真实 UTF-8 字节，预置文件不会因 Windows 换行转换扩大。

## 数据准备

JSONL 每行一条样本，仅允许 id、prompt、expected、scorer。id 唯一，prompt 非空；exact 的 expected 必须是字符串，json 的 expected 是 JSON 值。文件最多 10 MiB、10,000 条；API 最多 1 MiB、1,000 条。重复 JSON 键和非有限数字拒绝。

```json
{"id":"color-1","prompt":"Return JSON with color red.","expected":{"color":"red"},"scorer":"json"}
```

exact 只忽略首尾空白，大小写敏感；json 比较结构和值，对象键顺序不影响结果，数组顺序影响结果，true 不等于 1。不提取 Markdown 代码围栏、不依赖模型裁判。规则不适用于开放式答案，不能把它的通过率解释成通用智能水平。

## 执行与恢复

命令行的 --db 是全局参数，位于子命令前，例如 `python -m modelbench --db runs/demo.db run examples/fixture.jsonl`。create 后冻结输入；工作进程只返回结果，SQLite 写入在协调进程完成。

每个 run 由操作系统文件锁排他协调；进程退出自动释放锁。相同样本结果只能插入一次，不能覆盖。中断后 `resume RUN_ID` 仅处理未保存的样本，原始数据文件变化不影响冻结快照。所有结果已提交而状态来不及更新时，恢复会补齐终态。

已保存的推理错误不会被 resume 重试；另开新运行可以保留失败历史。进程被强杀时，最后一个未提交任务可能再次推理，因此不能承诺远端请求恰好一次。恢复多次或存在不完整计时时，不计算整轮吞吐。

## 三种后端

- fixture：只回显 Echo 前缀后的内容，用于测试链路；不使用 expected 产生输出。
- transformers：显式加载可信权重、禁用 remote code，自动选择 CPU/CUDA，也可指定。支持 batch_size=1..32 的真正批量推理、聊天模板、输入长度检查与显存记录。一次分词和补齐后按有效样本生成，按每条 EOS 计数。
- openai：请求兼容 chat/completions 的流式接口，要求完整结束证据。断流、鉴权失败、超时分别记录；不保存原始错误正文或认证头。返回模型名缺失时保留 unknown，名称不匹配标记记录不一致，同一流出现不同模型名拒绝；名称相同不代表已核验真实权重。

加载模型时的网络下载和初始化不受逐样本 generation timeout 约束。Transformers 的超时是 token 间协作式检查；HTTP 用整个请求截止时间，并在返回成功前再次核对耗时。

## 指标口径

准确率的分母始终是冻结数据集全部样本。执行失败和未执行的样本都不计正确；报告同时显示它们的数量。

请求延迟统计只覆盖成功请求，不能隐藏错误率；p50/p95 使用位置 (n-1)*q 的线性插值。HTTP TTFT 表示首次非空内容到达客户端，可能是包含多个 token 的块；PyTorch 非流式路径不提供该值。

token 用量只采用实际生成长度或服务返回 usage。存在缺失时，总量和依赖该总量的吞吐保持 null，已知部分另列。整轮吞吐的墙钟包含初始化、调度、网络和持久化；vLLM 服务在请求前加载权重，其加载不在该轮 HTTP 墙钟中，而 Transformers 初始化会计入，不能将这两者直接作为公平的稳态加速比。

compare 检查记录条件并列出差异，不自动证明硬件、服务负载或权重相同。revision 对 HTTP 只是用户声明；真实权重需另由部署日志及文件摘要核验。

## 本机 API

运行 `python -m modelbench serve --port 8765 --inference-url http://127.0.0.1:18000/v1`，与附带 vLLM 启动脚本的端口一致。最多 8 个已接纳任务，1 个协调线程。提交使用 application/json，同源和 Host 限制用于本机边界，不构成公网账户系统。客户端取消不会中断“建任务并入队”交接，可通过任务列表找回已接纳任务。

```json
{"samples":[{"id":"demo","prompt":"Echo: hello","expected":"hello"}],"config":{"backend":"fixture","base_url":"http://127.0.0.1:18000/v1"}}
```

API 只接受服务器配置的 HTTP 推理端点及 fixture，config.base_url 必须与服务器设置一致；Transformers 本地文件读取和模型下载通过 CLI 执行。报告直接在内存渲染，样本输出经过 HTML 转义。不要使用反向代理将该接口暴露到公网。

## 实验批次恢复

campaign.py 冻结 dataset.jsonl、每组配置、源码摘要、Python 和依赖版本；清单在执行前登记 pending 任务及 run_id，用同目录临时文件原子替换。使用 `python scripts/campaign.py --resume --out runs/campaign-001` 恢复；已完成的运行只重建报告，未完成的运行继续原 run_id。冻结数据或环境改变会拒绝恢复；不重新传入生成参数。独立批次锁拒绝同时恢复同一批次。schema 1 的旧清单缺少完整冻结记录，不支持此恢复入口。

## Ray 验证

本机 Ray 任务声明 CPU 资源，限制在途任务。shard_size=1..128，每片复用后端；cpus_per_task=0.1..8，concurrency=1..32 限制在途片数。task_retries=0..3，默认 1，仅重试 Worker 系统故障。inference_retries=0..3，默认 0，仅适用于 HTTP 连接失败、超时和限流；业务格式错误不重试。环境凭据不放入任务参数，也不构造 remote runtime_env 传播密钥。单机运行不代表跨主机调度或 GPU 分布式推理。

运行 `python scripts/ray_fault_probe.py` 可执行独立故障探针；它使用私有临时目录，第一次 Worker 进程退出，第二次恢复，最终关闭本次集群。正式实验只记录实际结果，不把探针脚本存在当作故障验证通过。

## 扩展顺序

先完成本机 PyTorch/vLLM/Ray 验证，再用固定数据进行并发和输入长度实验。当前已加入批量 PyTorch 基线与受控 PaiCLI 验题适配；下一阶段应增加人工复核与保留数据集、模型工具调用改进和多模态任务集。多机 Ray、HDFS 与云 GPU 单独验证。云费用需在指定资源和预算后执行，不自动创建实例。

## 参考资料

- [vLLM 安装](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
- [vLLM 生产指标](https://docs.vllm.ai/en/latest/usage/metrics/)
- [Ray LLM 批推理](https://docs.ray.io/en/latest/data/working-with-llms.html)
- [PyTorch inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)

## 批量、重试和对照

`--batch-size` 只用于 Transformers，executor 必须 local、concurrency 必须 1。每条样本 elapsed_s 是整批分词与生成的耗时；batch_latency_s 依据 batch_id 去重。padding 槽数另列，不当作有效输入 token。首次 EOS 后的补齐 token 不计输出。模型加载仍计入整轮墙钟。

HTTP 超时作用于每次尝试；启用重试后总耗时可能达到 `(1 + inference_retries) * timeout_s` 加退避时间。报告 sample_latency_s 包含重试和退避，latency_s/ttft_s 保留最后一次尝试；成功结果还记录 total_inference_elapsed_s 和 inference_attempts；失败结果在 execution 中记录尝试次数。Ray 崩溃后可能重做已完成但尚未交回协调器的分片样本，属于至少一次执行，数据库唯一键仅保证一次计分。

`compare --controlled-variable batch_size`（也支持 concurrency/shard_size/cpus_per_task）允许一个显式变化参数，其它配置、数据摘要、模型返回身份与实际 revision 仍需一致。结果列出所有差异和描述性差值；不自动证明硬件、负载或统计显著性。HTTP 缺少实际 revision 时保持不可比，不用声明版本代替证据。

## 服务指标

`--collect-metrics` 仅适用 HTTP 后端。用相同 scheme/host/port 的 `/metrics`，不带认证、不跟重定向、不使用环境代理；总截止 3 秒、正文上限 1 MiB。仅保存白名单数值与标签摘要，不保存原始标签/响应体。多模型标签直接报错。

before/after 快照按执行尝试写入 SQLite，恢复时不会覆盖旧窗口。counter 差值遇单个序列重置、序列新增/消失或范围变化即标未知；ratio gauge 取最大值并保留聚合口径。服务全局指标可能包含其它客户端，不能当作本次评测独占流量。错误和缺失不补零；不使用 histogram sum/count 伪造 P95。

## PaiCLI 接入与验收

`agent-eval` 输入是 JSON suite，模板为 examples/agent-suite.json（脚本化契约）和 examples/agent-live.json（实际模型）。每题含 id/kind/goal/files/allowed_write_paths/assertions。断言支持 answer_exact、files_exact、files_absent、required_tools；标准答案和脚本均不传给 live 模型。负向契约必须声明 expected_blocked_attempts。

指定可信 `--paicli-root`；从已哈希的冻结字节编译真实源码（包括延迟相对导入），不用旧字节码和用户全局配置，每题建立临时目录。工具范围只有 read_file/list_files/write_file，写操作只批准题目允许的相对路径。拒绝路径逃逸、链接、受保护目录、未知工具和超预算操作。固定文件与答案断言判断任务成功，不采信 Agent 自述“已完成”。保留可见消息与工具事件，不保存供应商隐藏推理字段。

普通任务成功和 negative_contract_pass 分开；tool_errors 不包含被策略拦截的尝试，缺文件只是工具错误。constraint_violations 是运行前后文件差异超出授权范围的实测结果，blocked_constraint_attempts 是被阻止的尝试。没有操作系统隔离、shell、测试代码执行或通用补丁验题。

live 只接受本机回环端点、固定 temperature=0/max_tokens=128；max_rounds=1..32、0 < timeout <= 300 秒，最多 4 次工具调用/轮。脚本化模式只证明契约链路，live 小样本记录也不代表通用能力。agent-eval 退出码 2 表示执行错误、实际违规或负向契约失败；普通答案错误记录在任务成功数中。报告目录必须全新，输出 dataset/config/report.json 和 report.html。

- [vLLM 0.11 服务指标设计](https://docs.vllm.ai/en/v0.11.0/design/metrics.html)
- [vLLM 工具调用与 Qwen Hermes 格式](https://docs.vllm.ai/en/stable/features/tool_calling/)
