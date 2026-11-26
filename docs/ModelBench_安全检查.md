# ModelBench 安全检查

检查日期：2026-11-07。应用版本：0.2.1。本轮检查自有代码、实际安装依赖和 GitHub 发布内容；不启动云资源，不对外部服务做漏洞利用测试。

## 结论与适用范围

已修复四类可复现的输入处理问题，基础 Windows 环境升级 pip 后，28 个已安装第三方包的 pip-audit 复扫没有命中已知漏洞。这个结果仅对应本次版本快照和查询时的漏洞数据库，不是绝对安全证明。

历史 Linux GPU 环境仍有 **7 个包命中已知漏洞公告**，没有完成依赖迁移，不能用于新的服务部署。两个 vLLM 启动脚本默认阻止已审计的风险版本，并关闭浏览器跨域读取许可。该保护不覆盖手动启动上游服务，也不自动保护 Transformers、Ray 的其它入口；旧环境仍应停用，直到完成升级和兼容验证。

原始扫描日志、环境路径、真实运行数据和模型文件均不作为发布内容。脱敏的机器可读摘要见 [security-audit.json](evidence/security-audit.json)。此前 GPU 成绩属于历史实验记录，不能当作本轮安全验收。

## 本轮修复

| 问题 | 复现与影响 | 修复及验证边界 |
| --- | --- | --- |
| 压缩响应绕过限制 | HTTP 客户端先自动解压，再执行 4 MiB 判断；小型压缩输入可造成明显内存放大 | 请求 identity 编码，读取正文前拒绝其它 Content-Encoding；直接读取原始字节，保持总量上限 |
| SSE 解析耗时失控 | 对大量空行反复复制剩余缓冲区，1 秒请求期限可被同步解析拖过 | 分块、线性扫描，每行核对总截止时间；小流块不合并，保留首次输出计时 |
| 数值污染报告 | 极大的 usage 整数可使已完成运行的摘要持续抛出 OverflowError | 单样本 token 仅接受 0 到 2**31-1 的整数；旧记录中的非法测量标为缺失，派生溢出标为未知，原始结果不篡改 |
| Windows 文件预算偏差 | 预置文本的换行转换可能使实际文件大于按 UTF-8 验证的大小 | 预置文件按原始 UTF-8 字节写入；工具读取前、写入前和写入后检查实际 64 KiB 限额 |

新增回归用例覆盖压缩输入、密集换行、跨块 UTF-8、超量正文、异常用量、旧记录渲染、文件预算及服务启动保护。真实 PaiCLI 源码保持不变；本轮不增加任意代码执行能力。

API 边界复核还覆盖跨源及异端口 Origin、null Origin、外站 Host、简单表单类型、端点或凭据覆盖、API 加载本地模型、超大正文和重复 JSON 键；合成请求均被拒绝，未授权入队数为 0。Host/Origin 检查是本机使用边界，不是公网账户鉴权。

## 已安装依赖审计

使用 pip-audit 2.10.1 查询实际环境中的安装包；本地应用源码不在 PyPI 公告匹配范围，另行做代码审查。GPU 包的本地构建后缀被去除后匹配公告，例如 torch 的 CUDA 后缀；保留原版本字段供核验。扫描无跳过包。

| 环境 | 包数 | 结果 |
| --- | --- | --- |
| Windows 基础环境，升级后 | 28 | pip 从 25.0.1 升至 26.3；复扫 0 项已知漏洞命中 |
| Linux 历史 GPU 环境 | 161 | 7 个包、129 条原始命中、92 个不同公告 ID；仍待修复 |

129 条命中包含重复公告，不等于 129 个独立漏洞或 129 个已证实可利用问题。不同功能、配置和访问权限决定适用条件；本轮未执行上游漏洞利用。

| 包与审计版本 | 原始记录 | 不同公告 ID |
| --- | --- | --- |
| diskcache 5.6.3 | 2 | 1 |
| ray 2.48.0 | 11 | 6 |
| setuptools 79.0.1 | 3 | 2 |
| torch 2.8.0 | 9 | 9 |
| transformers 4.57.6 | 9 | 6 |
| vllm 0.11.0 | 93 | 67 |
| xgrammar 0.1.25 | 2 | 1 |

与当前使用方式相关的条件包括：

- vLLM 通配 CORS 允许网页读取未鉴权本机接口响应；仅绑定回环地址不足以处理这种浏览器访问。本轮启动脚本增加空 origins。见 [vLLM 安全公告](https://github.com/vllm-project/vllm/security/advisories/GHSA-vvpg-rrww-wpmh)。
- vLLM 的 prompt embeddings 入口涉及反序列化风险；客户端通常不发送该字段，不代表服务端入口不存在。见 [vLLM 安全公告](https://github.com/vllm-project/vllm/security/advisories/GHSA-mrw7-hf4f-83pf)。
- Transformers 在攻击者控制模型配置的条件下存在绕过远程代码信任限制的问题。应只加载已审查来源和固定版本；当前可信模型快照的实验不代表遭到利用。见 [Transformers 安全公告](https://github.com/advisories/GHSA-29pf-2h5f-8g72)。

requirements-gpu-linux.txt 只保留用于核验历史实验的直接依赖版本，不是新的安全安装基线。迁移需要重新选择兼容的上游版本、审计完整传递依赖、验证批量生成、流式响应、工具调用和 Ray 恢复；不能只按单个公告的首次修复版本升级后宣称全部问题已解决。diskcache 的本次公告没有提供修复版本，迁移时还需考虑替换或移除相关依赖。

## 启动保护及其限制

scripts/check_serving_safety.py 仅读取七个包的安装元数据，不导入推理引擎。任意已审计版本命中、vLLM 缺失或元数据读取异常时退出码为 2，两个 shell 脚本不会继续启动模型。已核对 vLLM 0.11.0 的参数解析接受 `--allowed-origins '[]'`。

只有显式设置 `MODELBENCH_ALLOW_LEGACY_GPU=1` 才可绕过已知版本拦截进行历史复现，仍打印风险提示；该开关不修复漏洞，不应作为新部署步骤。缺少 vLLM 或元数据读取异常不能通过该开关放行。未命中七个版本也不代表其它版本安全，仍需全量依赖扫描。

## 静态分析分诊

Bandit 1.9.4 扫描 src 与 scripts，保留 **15 条告警：7 中危、8 低危**，没有解析失败。没有用批量忽略规则把告警数字改成零。

| 规则 | 数量 | 分诊 |
| --- | --- | --- |
| B615 | 6 | 本项目的本地 JSONL load_dataset 同名函数被误识别为 Hugging Face 下载函数；这些位置不下载远端模型 |
| B102 | 1 | harness 编译执行用户明确选择的可信 PaiCLI 源码快照；是必要信任边界，不接受模型生成源码，不能用于不可信 checkout |
| B404/B603/B607 | 3 | 固定参数列表调用 nvidia-smi，无 shell，无模型输入；要求本机 PATH 与可执行文件可信 |
| B110 | 5 | 清理及可选遥测失败的隔离；不以吞掉异常伪装推理或任务成功 |

这些分诊不替代运行时测试，也不涵盖所有逻辑缺陷。回归测试的环境、通过数和跳过项保存在脱敏摘要中。Linux 测试禁用 CUDA，只运行 CPU 微型模型和合成边界测试；本轮没有重启有已知风险的 GPU 模型服务。远端 GitHub Actions 尚未启用。

## 隐私与发布边界

只发布源码、合成测试样本、产品截图和脱敏技术材料。真实运行目录、模型、虚拟环境、凭据、用户配置、Agent 私有状态、扫描原始日志均排除，并补充忽略规则。截图只含合成结果，PNG 不含 EXIF 或文本元数据。

上传流程对候选文件、实际暂存区和待推送完整提交历史分别运行 Gitleaks 与发布检查；同时人工检查个人路径、邮箱、手机号、聊天记录和图片。保留用户授权公开的 GitHub 用户名及已核验 noreply 贡献者身份。没有发现需要改写旧提交历史的个人信息或密钥；不执行历史重写。

## 复查方法

先在需要审计的目标环境中导出仅含包名和版本的清单，再使用独立审计环境查询，避免为扫描重新安装 GPU 依赖。

```sh
# 在目标环境运行；输出目录不入 Git
python scripts/dependency_inventory.py security-reports/installed.txt

# 在独立审计环境运行
python -m pip install --upgrade pip
python -m pip install -r requirements-security.txt
python -m pip_audit --disable-pip --no-deps \
  -r security-reports/installed.txt -f json \
  -o security-reports/dependencies.json
python -m bandit -r src scripts -f json \
  -o security-reports/bandit.json
python -m pytest -q
```

扫描退出码非零时应检查原因，不能当作通过；原始报告可能含外部公告作者信息或环境细节，不直接上传。

工具依据：[pip-audit](https://github.com/pypa/pip-audit)、[Bandit](https://bandit.readthedocs.io/en/latest/man/bandit.html)。
