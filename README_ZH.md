# ModelBench

### 模型推理与可复现评测平台

**在同一套冻结数据上运行 PyTorch 模型或兼容推理服务，保存逐样本结果，集中查看答案质量、延迟和失败原因。** 演示模式显式标注，不把固定脚本结果当作模型成绩。

[English](README.md) | 中文

[快速开始](#快速开始) · [真实推理](#真实推理) · [报告与实验](#报告与实验) · [使用指南](docs/ModelBench_使用指南.md)

![ModelBench 实际生成的演示报告](docs/images/report.png)

*由实际 fixture 链路生成：四题中三题正确，另设一题错误答案验证评分；不代表模型评测成绩。*

## 安全状态

0.2.1 已修复四类输入处理缺陷；基础环境升级 pip 后未命中已知依赖漏洞。**历史 GPU 环境仍有七个包命中漏洞公告，不可作为新部署基线。** 所附服务脚本默认拦截已审计的风险版本。残余风险、验证结果和复查步骤见 [安全检查](docs/ModelBench_安全检查.md)。

## 当前能力

- 严格 JSONL、唯一题号、数据摘要与不可变输入快照。
- fixture、Transformers/PyTorch、OpenAI 兼容流式后端；异常不会自动切换为演示结果。
- SQLite 逐样本幂等写入、跨进程协调锁、中断后仅执行未提交样本。
- 真正批量的 Transformers 推理，左补齐、attention mask、EOS 计数与显存观测。
- 本机 Ray 分片、CPU 资源声明和并发限制；系统重试与 HTTP 瞬态重试分别配置。
- vLLM 流式接口与同源 Prometheus 指标快照；识别计数器重置和指标缺失。
- 真实 PaiCLI 接入：临时任务目录、固定断言、工具错误、拦截尝试和实际违规分别记录。
- 完整样本分母下的精确文本/严格 JSON 评分，失败和待执行不计正确。
- 自包含中文 HTML、JSON 报告，保留来源、耗时、真实返回的 token 用量及缺失项。
- 回环地址 API，限制请求体与队列，只允许服务器配置的推理端点。

## 快速开始

需要 Python 3.11+，从项目根目录执行：

```sh
python -m venv .venv
# Windows：.venv\Scripts\activate
# Linux/macOS：source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m modelbench doctor
python -m modelbench run examples/fixture.jsonl
python -m modelbench list
```

复制实际返回的运行 ID：

```sh
python -m modelbench report RUN_ID --out runs/report.html
python -m modelbench report RUN_ID --out runs/report.json
python -m modelbench resume RUN_ID
```

fixture 只回显 `Echo: ` 后的文本，不读取标准答案。退出码 2 表示输入、推理或执行错误；答案错误单独计入评分。resume 保留所有已提交结果，包括失败；需要重试终态失败时创建新运行，并保留原记录。

### 复跑前锁定数据集版本

```sh
python -m modelbench inspect-dataset examples/fixture.jsonl
python -m modelbench run examples/fixture.jsonl --dataset-sha256 DIGEST
```

将 `DIGEST` 替换为第一次检查返回的 `sha256` 字段值，共 64 位十六进制字符。摘要按规范化样本计算，调整 JSON 对象的键顺序不影响结果。样本内容变化或摘要格式有误时，命令以状态码 2 退出，不打开运行数据库，也不启动推理。校验成功后直接使用内存里已核对的样本。

## 真实推理

[GPU 依赖快照](requirements-gpu-linux.txt) 只记录此前真实实验使用的历史版本，现已发现已知漏洞，不再推荐安装。以下命令以另行审计并完成兼容验证的 GPU 环境为前提；安全版本迁移尚未完成。基础安装不会下载模型、PyTorch、vLLM 或 Ray。

WSL 的虚拟环境和包缓存建议放在 Linux 用户目录，避免 Windows 挂载盘的小文件开销；不要把需要保留的环境放在 `/tmp`。例如环境目录可用 `~/.local/share/modelbench/venv`，源码仍可保留在当前项目目录。

```sh
python -m pip install -e ".[test]"
python -m modelbench run examples/text-smoke.jsonl \
  --backend transformers --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --device cuda --max-new-tokens 32
```

PyTorch 基线显式处理分词、attention mask、设备、eval/inference_mode、GPU 同步和显存；有聊天模板时按模板准备输入。添加 `--batch-size 4` 可单次补齐分词、单次模型生成，超长样本单独失败。每条样本延迟是等待整批的耗时，不除以批大小；报告另列去重后的批次耗时。请求延迟不含模型加载，整轮墙钟包含加载。生成超时在 token 间协作停止，不能当作强制终止 GPU 的硬期限。

在独立完成依赖审计和兼容验证的环境中运行 vLLM 服务（脚本会拒绝已审计的历史风险版本）：

```sh
sh scripts/serve_vllm.sh /path/to/downloaded/model Qwen/Qwen2.5-0.5B-Instruct
python -m modelbench run examples/text-smoke.jsonl \
  --backend openai --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --base-url http://127.0.0.1:18000/v1 --concurrency 2 --collect-metrics
```

服务脚本绑定回环地址并设置空 CORS origins。启动保护只核对七个已知版本快照，未命中不代表其它版本安全。

HTTP 的 revision 是实验声明，不能独立证明远端实际权重。所附回环服务不需要密钥；其他已授权端点需要认证时，从 Worker 环境变量 `MODELBENCH_API_KEY` 读取，配置、结果和 Ray 任务参数不保存密钥。

## 报告与实验

报告分开显示执行成功、答案正确、缺失测量与演示来源。用量缺失保留 null；TTFT 是首次收到非空流式文本的耗时，非流式 PyTorch 不估造 TTFT。

仅单次完整、无执行失败、用量齐全且墙钟有效的真实运行，才计算整轮 token 吞吐。其包含加载、调度和持久化开销，不是稳态服务吞吐。不同后端加载方式、输入模板不同，不能直接宣称加速倍数。

```sh
python -m modelbench compare FIRST_RUN_ID SECOND_RUN_ID
python -m modelbench compare FIRST_RUN_ID SECOND_RUN_ID --controlled-variable batch_size
python scripts/campaign.py examples/text-smoke.jsonl \
  --backend openai --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --base-url http://127.0.0.1:18000/v1 \
  --concurrency 1 2 4 --repeat 3 --out runs/campaign-001
```

实验脚本先冻结数据、配置、源码摘要及依赖版本，预热结果独立保存，已有输出目录拒绝覆盖。所附四题只用于推理冒烟，不是正式质量基准或保留测试集。

批次中断后执行 `python scripts/campaign.py --resume --out runs/campaign-001`。清单在推理前登记任务并原子保存；恢复时核对冻结数据、配置、源码和依赖版本，跳过已完成任务。重复并发参数拒绝，避免覆盖报告。

## 本机 Ray 与 API

```sh
python -m pip install ".[ray]"
python -m modelbench run examples/fixture.jsonl --executor ray --concurrency 2 --shard-size 2 --cpus-per-task 0.5 --task-retries 1
python scripts/ray_fault_probe.py
python -m modelbench serve --port 8765 --inference-url http://127.0.0.1:18000/v1
```

Ray 显式启动本机集群，不自动连接远端；结果统一回主进程保存。故障重试可能重复推理，唯一结果键阻止重复计分。独立探针会主动退出一个私有 Worker，验证恢复后关闭集群。

接口文档为 `http://127.0.0.1:8765/docs`。提交接口接受 samples 与 config，不接受数据集或输出文件路径；上述启动方式需要在 config 中提供 `base_url: "http://127.0.0.1:18000/v1"`。API 只允许 fixture 或服务器预选的 HTTP 端点；本地 Transformers 模型只允许 CLI 加载。该 API 没有账户鉴权，应保持本机回环访问。

## PaiCLI Agent 评测

指定可信 PaiCLI 源码目录；先运行脚本化契约，再启动支持工具调用的本机服务：

```sh
python -m modelbench agent-eval examples/agent-suite.json --paicli-root /path/to/paicli-python --out runs/agent-contract-001
sh scripts/serve_vllm_agent.sh /path/to/downloaded/model Qwen/Qwen2.5-0.5B-Instruct
python -m modelbench agent-eval examples/agent-live.json --mode live --paicli-root /path/to/paicli-python --out runs/agent-live-001
```

真实执行 PaiCLI Agent、工具注册表和账本；每题新建临时目录，只开放 read_file/list_files/write_file，写路径由题目预授权。保存数据、配置与源码摘要、可见交互记录和固定断言；任务成功、负向契约通过、工具错误、被拦截尝试和实测违规分开统计。scripted 回复不算模型能力证据；live 当前只接回环端点，不执行生成代码或 shell，也不是操作系统沙箱。输出目录须全新。

## 验证与范围

```sh
python -m pytest -q
```

用可信的 [PaiCLI 本地源码](https://github.com/cloudwallker/paicli-python) 运行代理集成测试。路径可以是仓库根目录，也可以是直接包含 `paicli/agent.py` 的目录。测试会执行指定目录里的 Python 代码，模型回复使用预设样例，无需 API 密钥。

```sh
MODELBENCH_TEST_PAICLI_ROOT=/path/to/paicli-python python -m pytest -q tests/test_agent_eval.py
```

PowerShell

```powershell
$env:MODELBENCH_TEST_PAICLI_ROOT = (Resolve-Path ../paicli-python).Path
python -m pytest -q tests/test_agent_eval.py
```

此环境变量仅供测试使用，全量测试也支持。命令行评测仍使用 `--paicli-root`。显式指定无效目录时，pytest 会在收集用例前报错，便于发现 CI 路径配置错误。省略选项时保留原有工作区查找方式，找不到源码才跳过依赖它的用例。

本次数据集校验回归在 Windows、Python 3.12 上通过 290 项测试及 88 个子测试。跳过的 32 项中，26 项需要本地 PaiCLI 源码，2 项需要 PyTorch，4 项需要 Linux。命令行实测确认，摘要不符时已有数据库保持不变。

此前的 0.2.1 安全回归：Windows 308 通过、6 跳过；Linux 314 通过，两边各 88 个子测试通过。Linux 只运行 CPU 微型模型，未重启有已知风险的 GPU 服务。

实际环境和结果见 [验证记录](docs/ModelBench_验证记录.md)。[GitHub Actions 模板](ci/github-actions.example.yml) 定义 Windows/Linux、Python 3.11/3.12 的测试矩阵；需由具备 workflow 权限的账户复制到 `.github/workflows/` 后启用，本次未运行远端 CI。基础环境没有 torch 时明确跳过微型 Transformers 测试，不能当作 GPU 验证。

当前仍未覆盖多机 Ray、多 GPU 推理、HDFS、模型训练、多模态数据集、任意 Coding Agent 沙箱验题或自动云部署。项目自有部分是任务协议、协调与存储、适配器、评分和报告；PyTorch、Transformers、vLLM、Ray 的引擎能力来自对应开源组件。模型权重与许可证归原发布者，本仓库不打包权重。运行数据、模型缓存和凭据均不进入 Git。

## 五模块操作补充

`--collect-metrics` 在运行前后采集同源 `/metrics`，保存请求队列、KV cache、token 计数与延迟直方图的 sum/count。指标覆盖整个服务，差值可能包含其它客户端；缺失、重置和标签变化显式记录，采集时间不计入推理墙钟。

Ray 每片复用一个后端并顺序处理样本，concurrency 限制在途分片数；`--task-retries 0..3` 重试系统失败，重做整个分片。`--inference-retries 0..3` 默认关闭，仅重试 HTTP 连接失败、超时和限流，保存实际尝试次数。配置范围及指标解释见使用指南。

使用 `modelbench list --status failed --limit 10` 查看最近十次失败的运行。先筛选完整运行历史，再按最新时间取指定数量。

使用 `modelbench list --compact --status interrupted` 快速查看中断任务。SQLite 直接统计样本和已保存结果，无需加载提示词、配置或观测明细。`pending` 指尚未写入结果的样本数，已写入的失败记录也算作结果。

使用 `modelbench list --pending-only --compact` 查找仍有样本没有写入结果的实验。筛选按 `resume` 的待处理样本计算，不依赖实验状态，已入库的错误结果也算已写入。可加 `--status interrupted` 只看中断实验。先筛选再应用 `--limit`，列举时不会启动推理。

运行 `modelbench inspect-dataset examples/fixture.jsonl`，可在创建运行前核对数据集格式、规范化 SHA-256、样本数和各评分器对应的样本数。

将 `inspect-dataset` 输出的完整 64 位十六进制摘要传给 `modelbench list --dataset-sha256 DIGEST --compact`，即可查找使用同一份冻结数据的运行。筛选先于 `--limit` 生效，可叠加 `--status` 与 `--pending-only`。

## 逐样本对比两次评测结果

运行 `python -m modelbench compare FIRST_RUN_ID SECOND_RUN_ID --transitions`，即使总准确率不变，也能看出多少样本由错转对、由对转错。两次评测须使用同一冻结数据集。新增表仅统计各类变化的数量，单独保留执行失败、待执行及缺少有效评分的样本。原有可比性提示仍然生效。
