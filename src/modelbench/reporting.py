"""Reproducible run summaries and dependency-free, escaped HTML reports."""
from collections import Counter
from copy import deepcopy
from html import escape
import json
import math
import os
from pathlib import Path
import tempfile
from .telemetry import metric_delta

MAX_MEASURED_TOKEN_COUNT = 2 ** 31 - 1


def _finite_nonnegative(value):
    try:
        return type(value) in (int, float) and value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


def _quantile(values, fraction):
    """Linear interpolation at (n - 1) * fraction, including singleton data."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _timing(generations, name):
    values = [g.get(name) for g in generations if _finite_nonnegative(g.get(name))]
    return {"p50": _quantile(values, 0.5), "p95": _quantile(values, 0.95),
            "measured_samples": len(values), "missing_samples": len(generations) - len(values)}


def _tokens(generations, name):
    # Apply the backend measurement contract to old persisted results as well.
    values = [g.get(name) for g in generations
              if type(g.get(name)) is int and 0 <= g[name] <= MAX_MEASURED_TOKEN_COUNT]
    complete = bool(generations) and len(values) == len(generations)
    return {"total": sum(values) if complete else None,
            "known_total": sum(values) if values else None,
            "measured_samples": len(values), "missing_samples": len(generations) - len(values)}


def _index_results(samples, results):
    ids = [sample["id"] for sample in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs in frozen dataset")
    allowed = set(ids)
    indexed = {}
    for result in results:
        sample_id = result.get("sample_id")
        if sample_id not in allowed or sample_id in indexed:
            raise ValueError("Result ID is unknown or duplicated")
        if result.get("status") not in {"success", "error"}:
            raise ValueError("Result status must be success or error")
        indexed[sample_id] = result
    return indexed


def _evaluation_blockers(run, indexed):
    """Check stored evidence consistency, not the truth of a remote model claim."""
    blockers = []
    config = run["config"]
    if config.get("backend") not in {"openai", "transformers"}:
        blockers.append("不是非 fixture 模型后端")
    if not run["samples"]:
        blockers.append("冻结数据集为空")
    if run.get("status") != "completed":
        blockers.append("任务状态尚未完成")
    if len(indexed) != len(run["samples"]):
        blockers.append("存在待执行样本")
    for row in indexed.values():
        prefix = f"样本 {row['sample_id']}："
        if row["status"] != "success":
            blockers.append(prefix + "执行失败")
            continue
        generation = row.get("generation") or {}
        metadata = generation.get("metadata") or {}
        if metadata.get("fixture") is not False:
            blockers.append(prefix + "缺少明确的非 fixture 来源记录")
        if (not generation.get("model") or generation.get("model") == "unknown"
                or generation.get("model") != config.get("model")
                or metadata.get("model_identity_verified") is False):
            blockers.append(prefix + "模型身份记录缺失、不一致或核验失败")
        if (not isinstance(generation.get("text"), str)
                or generation["text"] != row.get("output")
                or not _finite_nonnegative(generation.get("elapsed_s"))):
            blockers.append(prefix + "生成文本、保存输出或耗时记录不完整")
        if type((row.get("score") or {}).get("passed")) is not bool:
            blockers.append(prefix + "缺少有效规则评分")
    return blockers


def _throughput(run, total, succeeded, errors, output_tokens):
    """Use one observed end-to-end attempt, never sum request-level rates."""
    attempts = deepcopy(run.get("attempts") or [])
    walltime = None
    reasons = []
    if run["config"].get("backend") == "fixture":
        reasons.append("fixture 演示不能提供真实模型吞吐")
    if run.get("status") != "completed":
        reasons.append("任务未完成")
    if not total:
        reasons.append("冻结数据集为空")
    if errors:
        reasons.append("存在执行失败样本")
    if succeeded + errors != total:
        reasons.append("存在待执行样本")
    if len(attempts) != 1:
        reasons.append("缺少唯一一次完整执行尝试；缺失或多次恢复记录不能推算整轮墙钟")
    else:
        attempt = attempts[0]
        if _finite_nonnegative(attempt.get("elapsed_s")):
            walltime = attempt["elapsed_s"]
        if walltime is None or walltime <= 0:
            reasons.append("缺少有效的正数墙钟耗时")
        if attempt.get("status") != "completed":
            reasons.append("执行尝试未完成")
        if type(attempt.get("initial_pending")) is not int or attempt["initial_pending"] != total:
            reasons.append("本次执行尝试未覆盖完整冻结数据集")
    if output_tokens is None:
        reasons.append("输出 token 用量缺失，不能估算总量")
    throughput = None
    if not reasons:
        throughput = output_tokens / walltime
        if not _finite_nonnegative(throughput):
            throughput = None
            reasons.append("吞吐计算超出有限数值范围")
    return {
        "attempts": attempts,
        "overall_walltime_s": walltime,
        "overall_throughput_tokens_per_s": throughput,
        "throughput_unavailable_reason": "；".join(reasons) + "。" if reasons else None,
        "throughput_scope": "end_to_end_single_attempt_including_initialization_scheduling_and_persistence",
        "throughput_scope_note": "端到端整轮吞吐，包含本次后端初始化、模型加载、调度与结果持久化开销，非稳态服务吞吐。不同后端的加载位置和开销不同：Transformers 包含本机模型加载，HTTP 包含客户端初始化与远端请求，不包含请求前已经完成的远端服务模型加载。",
    }


def summarize(run: dict, results: list[dict]) -> dict:
    """Summarize persisted terminal results against the complete frozen dataset.

    Accuracy always uses every frozen sample. Timing/token statistics describe
    successful requests only; missing measurements never become zeros. Overall
    throughput requires exactly one completed full-dataset attempt and uses its
    end-to-end wall clock including initialization, scheduling and persistence.
    """
    samples = run["samples"]
    indexed = _index_results(samples, results)
    successful = [row for row in indexed.values() if row["status"] == "success"]
    failures = [row for row in indexed.values() if row["status"] == "error"]
    generations = [row.get("generation") or {} for row in successful]
    correct = sum((row.get("score") or {}).get("passed") is True for row in successful)
    config = deepcopy(run["config"])
    fixture = config.get("backend") == "fixture"
    notice = ("FIXTURE 演示模式：仅验证评测流程，非模型质量成绩；演示耗时不代表真实推理性能。"
              if fixture else "规则评分结果；正确率以冻结数据集全部样本为分母，执行失败与待执行均不计正确。")
    total = len(samples)
    evaluation_blockers = _evaluation_blockers(run, indexed)
    tokens = {"input": _tokens(generations, "input_tokens"), "output": _tokens(generations, "output_tokens")}
    resolved = [(g.get("metadata") or {}).get("resolved_revision") for g in generations]
    resolved = [value for value in resolved if isinstance(value, str) and value.strip()]
    observations = deepcopy(run.get('observations', []))
    by_attempt = ({attempt['id']: {} for attempt in run.get('attempts', [])}
                  if config.get('collect_metrics') else {})
    for observation in observations:
        by_attempt.setdefault(observation['attempt_id'], {})[observation['phase']] = observation['snapshot']
    metric_windows = [{'attempt_id': key, 'before': value.get('before'), 'after': value.get('after'),
        'status': 'available' if all(value.get(p, {}).get('status') in {'ok', 'partial'} for p in ('before','after')) else 'unavailable',
        'delta': metric_delta(value['before'], value['after']) if 'before' in value and 'after' in value else None}
        for key, value in sorted(by_attempt.items())]
    batches = {}
    for generation in generations:
        metadata = generation.get('metadata') or {}
        if metadata.get('batch_id'):
            batches[metadata['batch_id']] = {'elapsed_s': metadata.get('batch_latency_s')}
    return {
        "schema_version": 1,
        "run_id": run["id"], "status": run.get("status"), "created_at": run.get("created_at"),
        "config": config, "dataset_sha256": run.get("dataset_sha256"),
        "samples": deepcopy(samples),
        "model": {"requested": config.get("model"), "revision": config.get("revision"),
                  "resolved_revisions": sorted(set(resolved)),
                  "resolved_revision_missing_samples": len(generations) - len(resolved),
                  "reported": sorted({g["model"] for g in generations
                                      if isinstance(g.get("model"), str) and g["model"]})},
        "execution_devices": sorted({str(g['metadata']['device']) for g in generations
                                     if (g.get('metadata') or {}).get('device')}),
        "fixture_mode": fixture, "notice": notice,
        "evaluation_complete": not evaluation_blockers,
        "evaluation_blockers": evaluation_blockers,
        "evidence_notice": "记录完整仅表示非 fixture 来源、任务、输出和评分记录齐备且一致，不代表模型可靠性；远端模型身份和服务声明未独立核验。",
        "total": total, "completed": len(indexed), "succeeded": len(successful),
        "errors": len(failures), "pending": total - len(indexed), "correct": correct,
        "accuracy_all_samples": correct / total if total else None,
        "failure_rate_all_samples": len(failures) / total if total else None,
        "error_codes": dict(sorted(Counter(str(row.get("error_code") or "unknown")
                                            for row in failures).items())),
        "metrics_scope": "successful_requests",
        "latency_s": _timing(generations, "elapsed_s"), "ttft_s": _timing(generations, "ttft_s"),
        "sample_latency_s": _timing([{'elapsed_s': (g.get('metadata') or {}).get('total_inference_elapsed_s', g.get('elapsed_s'))}
                                    for g in generations], 'elapsed_s'),
        "latency_scope": "each_sample_waits_for_whole_batch" if config.get('batch_size', 1) > 1 else "request",
        "batch_latency_s": _timing(list(batches.values()), 'elapsed_s'),
        "server_metrics": {'scope': 'server_global', 'windows': metric_windows,
            'notice': '服务指标覆盖同一服务全部请求；前后差值不能排除其它客户端流量。采集开销不计入评测墙钟。'},
        "tokens": tokens,
        **_throughput(run, total, len(successful), len(failures), tokens["output"]["total"]),
        "provenance": {
            "dataset_source": "run.samples (frozen snapshot)",
            "measurements_source": "persisted result.generation; missing values are not estimated",
            "quantile_method": "linear interpolation at (n - 1) * quantile",
            "overall_walltime_source": "run.attempts[].elapsed_s (coordinator perf_counter; includes initialization, scheduling and persistence)",
            "generation_metadata": [{"sample_id": row["sample_id"],
                                     "metadata": deepcopy((row.get("generation") or {}).get("metadata", {}))}
                                    for row in successful],
        },
        "missing_fields": [key for key, value in
                           (("dataset_sha256", run.get("dataset_sha256")),
                            ("model.revision", config.get("revision")),
                            ("status", run.get("status")), ("created_at", run.get("created_at")))
                           if value is None or value == ""],
    }


def outcome_transitions(left, left_rows, right, right_rows):
    """Pair validated snapshot rows without exporting sample identifiers or text."""
    if (not left.get("dataset_sha256") or left["dataset_sha256"] != right.get("dataset_sha256")
            or left["total"] != right["total"]):
        raise ValueError("Paired outcomes require the same frozen dataset")

    def outcome(row):
        if row is None:
            return "pending"
        if row["status"] == "error":
            return "error"
        passed = (row.get("score") or {}).get("passed")
        if type(passed) is not bool:
            return "unscored"
        return "correct" if passed else "incorrect"

    old = {row["sample_id"]: row for row in left_rows}
    new = {row["sample_id"]: row for row in right_rows}
    seen = old.keys() | new.keys()
    remaining = left["total"] - len(seen)
    if remaining < 0:
        raise ValueError("Unexpected sample count")
    changes = Counter((outcome(old.get(key)), outcome(new.get(key))) for key in seen)
    if remaining:
        changes["pending", "pending"] = remaining
    return [{"left": a, "right": b, "samples": count} for (a, b), count in sorted(changes.items())]


def compare_summaries(a: dict, b: dict, controlled_variable=None) -> dict:
    """Check recorded conditions, without inferring statistical significance."""
    differences = []
    if controlled_variable not in {None, 'batch_size', 'concurrency', 'shard_size', 'cpus_per_task'}:
        raise ValueError('Unsupported controlled variable')
    if a.get("dataset_sha256") != b.get("dataset_sha256"):
        differences.append({"field": "dataset_sha256", "left": a.get("dataset_sha256"),
                            "right": b.get("dataset_sha256")})
    left_config, right_config = a.get("config", {}), b.get("config", {})
    if a.get('execution_devices') != b.get('execution_devices'):
        differences.append({'field': 'execution_devices', 'left': a.get('execution_devices'),
                            'right': b.get('execution_devices')})
    # Include future generation parameters, not merely today's named keys.
    for name in sorted(set(left_config) | set(right_config)):
        if left_config.get(name) != right_config.get(name):
            differences.append({"field": "config." + name,
                                "left": left_config.get(name), "right": right_config.get(name)})
    if a.get("model", {}).get("reported") != b.get("model", {}).get("reported"):
        differences.append({"field": "model.reported", "left": a.get("model", {}).get("reported"),
                            "right": b.get("model", {}).get("reported")})
    left_model, right_model = a.get("model", {}), b.get("model", {})
    left_resolved = left_model.get("resolved_revisions", [])
    right_resolved = right_model.get("resolved_revisions", [])
    if left_resolved != right_resolved:
        differences.append({"field": "model.resolved_revisions", "left": left_resolved, "right": right_resolved})
    reasons = []
    uncontrolled = [d for d in differences if d['field'] != 'config.' + str(controlled_variable)]
    if uncontrolled:
        reasons.append("数据指纹、模型或执行/生成参数不同")
    if a.get("fixture_mode") or b.get("fixture_mode"):
        reasons.append("包含 fixture 演示成绩")
    if not a.get("dataset_sha256") or not b.get("dataset_sha256"):
        reasons.append("缺少数据指纹")
    if not left_config.get("revision") or not right_config.get("revision"):
        reasons.append("模型 revision 未固定或未记录")
    if (len(left_resolved) != 1 or len(right_resolved) != 1
            or left_model.get("resolved_revision_missing_samples") != 0
            or right_model.get("resolved_revision_missing_samples") != 0):
        reasons.append("实际 revision 缺失或同一次评测包含多个实际 revision；请求分支名不能替代实际版本证据")
    if not a.get("total") or not b.get("total") or a.get("pending") or b.get("pending"):
        reasons.append("样本为空或存在待执行样本")
    if not a.get("evaluation_complete") or not b.get("evaluation_complete"):
        reasons.append("存在执行失败或非 fixture 评测证据不完整")
    comparable = not reasons
    notice = ("除声明的对照变量外记录条件一致，可比较描述性指标；硬件和服务负载仍需核验，本结果不证明统计显著差异。"
              if comparable else "不可作同条件性能结论：" + "；".join(reasons) + "。")
    deltas = {name: b[name] - a[name] if _finite_nonnegative(a.get(name)) and _finite_nonnegative(b.get(name)) else None
              for name in ['accuracy_all_samples', 'failure_rate_all_samples', 'overall_throughput_tokens_per_s']}
    return {"comparable": comparable, "controlled_variable": controlled_variable,
            "differences": differences, "reasons": reasons, "notice": notice,
            "descriptive_deltas_right_minus_left": deltas,
            "delta_notice": '差值仅描述所选记录；comparable=false 时不能据此归因性能变化。'}


def _text(value):
    """Escape all data before interpolation into HTML text nodes."""
    if value is None:
        value = "未知"
    elif isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    return escape(str(value), quote=True)


def _json_safe(value):
    """Represent unusable nonfinite numeric observations as JSON null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _number(value, suffix=""):
    return "未知" if value is None else _text(f"{value:.4g}{suffix}")


def _sample_details(sample, result):
    status = result.get("status") if result else "pending"
    score = (result.get("score") or {}) if result else {}
    label = ("待执行" if status == "pending" else "执行失败" if status == "error"
             else "答案正确" if score.get("passed") is True else "答案未通过")
    css = "pending" if status == "pending" else "error" if status == "error" else "success"
    fields = [("输入", sample.get("prompt")), ("标准答案", sample.get("expected")),
              ("评分器", sample.get("scorer"))]
    if result:
        generation = result.get("generation") or {}
        fields.extend([("模型输出", result.get("output")), ("评分详情", result.get("score")),
                       ("错误代码", result.get("error_code")), ("生成测量与来源", generation)])
    else:
        fields.append(("执行信息", "此样本尚未保存执行结果；计入正确率分母。"))
    content = "".join(f"<h4>{_text(name)}</h4><pre>{_text(value)}</pre>" for name, value in fields)
    return (f'<details class="sample"><summary><span class="badge {css}">{_text(label)}</span>'
            f'<strong>{_text(sample["id"])}</strong><span class="hint">展开输入、输出与测量</span>'
            f'</summary><div class="detail-body">{content}</div></details>')


_CSS = """
:root{color-scheme:light;--ink:#16243b;--muted:#56677c;--line:#dce4ee;--blue:#245cbb}
*{box-sizing:border-box}body{margin:0;background:#f4f7fb;color:var(--ink);font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:auto;padding:42px 24px 60px}h1{font-size:32px;line-height:1.2;margin:8px 0 16px}
h2{font-size:21px;margin:32px 0 14px}h3{font-size:17px}h4{font-size:14px;margin:16px 0 5px}
p{margin:8px 0}.eyebrow{color:var(--blue);font-size:12px;font-weight:700;letter-spacing:2px}
.subtle,.hint{color:var(--muted)}.notice{padding:16px 20px;border:1px solid #b9cceb;background:#e9f1ff;border-radius:10px}
.fixture{border:2px solid #ad5e0b;background:#fff0d6;color:#713c00;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:22px 0}
.card,.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:19px}
.card span{color:var(--muted);font-size:13px}.value{font-size:30px;font-weight:700;line-height:1.4}.card small{display:block;color:var(--muted)}
.metrics{width:100%;border-collapse:collapse}.metrics th,.metrics td{text-align:left;padding:12px;border-bottom:1px solid var(--line)}
.metrics th{font-size:13px;color:var(--muted)}.table-wrap{overflow-x:auto}.mono{font-family:ui-monospace,Consolas,monospace;overflow-wrap:anywhere}
details{background:#fff;border:1px solid var(--line);border-radius:10px;margin:10px 0}summary{cursor:pointer;padding:16px;overflow-wrap:anywhere}
summary strong{margin-left:12px}.hint{font-size:12px;margin-left:16px}.detail-body{padding:0 20px 20px}
.badge{font-size:12px;padding:4px 9px;border-radius:20px}.success{background:#e4f5ec;color:#17653d}.error{background:#ffe7e7;color:#942c2c}.pending{background:#edf0f4;color:#525e70}
pre{margin:0;padding:14px;background:#f5f7fa;border-radius:7px;white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.7 ui-monospace,Consolas,"Microsoft YaHei",monospace}
footer{font-size:12px;color:var(--muted);margin-top:28px}li{margin:6px 0}
@media(max-width:700px){main{padding:24px 14px}.cards{grid-template-columns:repeat(2,minmax(0,1fr))}.hint{display:none}h1{font-size:27px}.metrics th,.metrics td{padding:9px}}
@media print{body{background:white}main{padding:0}.card,.panel,details{break-inside:avoid}.hint{display:none}}
"""


def render_html(summary: dict, results: list[dict]) -> str:
    """Render a complete standalone document without touching the filesystem."""
    indexed = _index_results(summary["samples"], results)
    accuracy = summary["accuracy_all_samples"]
    cards = [
        ("完整样本正确率", "未知" if accuracy is None else f"{accuracy:.1%}",
         f"{summary['correct']} 正确 / {summary['total']} 全部样本"),
        ("已完成", summary["completed"], f"成功 {summary['succeeded']} · 失败 {summary['errors']}"),
        ("待执行", summary["pending"], "未执行样本仍计入分母"),
        ("样本等待延迟 P95", _number(summary["sample_latency_s"]["p95"], " s"), "包括启用的 HTTP 重试与退避；批量模式等待整批"),
    ]
    card_html = "".join(f'<div class="card"><span>{_text(label)}</span><div class="value">{_text(value)}</div>'
                        f'<small>{_text(note)}</small></div>' for label, value, note in cards)
    timing_rows = "".join(
        f'<tr><td>{label}</td><td>{_number(summary[key]["p50"], " s")}</td>'
        f'<td>{_number(summary[key]["p95"], " s")}</td><td>{_text(summary[key]["measured_samples"])}</td>'
        f'<td>{_text(summary[key]["missing_samples"])}</td></tr>'
        for label, key in (("最终尝试延迟", "latency_s"), ("样本完整等待", "sample_latency_s"), ("最终尝试首输出 TTFT", "ttft_s")))
    token_lines = "".join(
        f'<p>{label} token 总量：<strong>{_text(metric["total"])}</strong>；'
        f'已知部分：{_text(metric["known_total"])}；实测 {metric["measured_samples"]} / '
        f'缺失 {metric["missing_samples"]} 个成功请求。</p>'
        for label, metric in (("输入", summary["tokens"]["input"]), ("输出", summary["tokens"]["output"])))
    samples_html = "".join(_sample_details(sample, indexed.get(sample["id"])) for sample in summary["samples"])
    fixture_class = " fixture" if summary["fixture_mode"] else ""
    model = summary["model"]
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>ModelBench 评测报告 — {_text(summary["run_id"])}</title><style>{_CSS}</style></head>
<body><main><div class="eyebrow">MODELBENCH · 实验记录</div><h1>模型推理与评测报告</h1>
<p class="subtle">任务 {_text(summary["run_id"])} · 状态 {_text(summary["status"])} · 创建于 {_text(summary["created_at"])}</p>
<p class="notice{fixture_class}">{_text(summary["notice"])}</p>
<div class="cards">{card_html}</div>
<section><h2>测量与缺失项</h2><div class="panel"><div class="table-wrap"><table class="metrics">
<thead><tr><th>指标</th><th>P50</th><th>P95</th><th>实测样本</th><th>缺失样本</th></tr></thead>
<tbody>{timing_rows}</tbody></table></div><p class="subtle">耗时与 token 均仅统计成功请求；分位数采用线性插值，未知不补零。</p>
{token_lines}<p>单次执行尝试实测墙钟：<strong>{_number(summary["overall_walltime_s"], " s")}</strong>；
端到端整轮吞吐：<strong>{_number(summary["overall_throughput_tokens_per_s"], " tokens/s")}</strong>。</p>
<p class="subtle">{_text(summary["throughput_scope_note"])}</p>
{'<p>' + _text(summary["throughput_unavailable_reason"]) + '</p>' if summary["throughput_unavailable_reason"] else ''}
<details><summary>查看执行尝试与墙钟记录</summary><div class="detail-body"><pre>{_text(summary["attempts"])}</pre></div></details>
<p>执行错误分类：{_text(summary["error_codes"])}</p><p>缺失记录字段：{_text(summary["missing_fields"])}</p>
<p>完整样本失败率：{_number(summary.get('failure_rate_all_samples'))}；延迟口径：{_text(summary.get('latency_scope'))}。</p>
<details><summary>查看按批次去重的生成耗时</summary><div class="detail-body"><pre>{_text(summary.get('batch_latency_s'))}</pre></div></details>
<details><summary>查看 vLLM 服务指标与前后差值</summary><div class="detail-body"><pre>{_text(summary.get('server_metrics'))}</pre></div></details>
<p>非 fixture 评测记录：<strong>{'完整' if summary["evaluation_complete"] else '不完整'}</strong></p>
<p class="subtle">{_text(summary["evidence_notice"])}</p>
<details><summary>查看评测记录缺失或不一致项</summary><div class="detail-body"><pre>{_text(summary["evaluation_blockers"])}</pre></div></details>
</div></section>
<section><h2>实验条件与来源</h2><div class="panel"><p>请求模型：<strong>{_text(model["requested"])}</strong></p>
<p>请求模型 revision：{_text(model["revision"])}</p>
<p>实际解析 revision：{_text(model["resolved_revisions"] or None)}；缺失 {_text(model["resolved_revision_missing_samples"])} 个成功样本。</p>
<p>实际返回模型：{_text(model["reported"])}</p>
<p>数据 SHA-256：<span class="mono">{_text(summary["dataset_sha256"])}</span></p>
<p class="subtle">实际 revision 缺失、不一致，或数据指纹、生成参数不一致时，不可作同条件性能结论；相同请求分支名不能证明实际版本相同。硬件与服务负载也需独立核验。</p>
<details><summary>查看完整配置</summary><div class="detail-body"><pre>{_text(summary["config"])}</pre></div></details>
<details><summary>查看测量来源与模型元数据</summary><div class="detail-body"><pre>{_text(summary["provenance"])}</pre></div></details>
</div></section><section><h2>逐样本详情 · {_text(summary["total"])} 个</h2>
{samples_html or '<p class="panel">冻结数据集为空，暂无样本。</p>'}</section>
<footer>ModelBench 自包含报告 · 可离线查看 · 点击样本展开输出 · 规则评分不代表完整模型能力</footer>
</main></body></html>'''


def write_report(summary: dict, results: list[dict], path: Path) -> Path:
    """Write JSON or standalone HTML, choosing format by suffix."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".json", ".html"}:
        raise ValueError("Report path must end in .json or .html")
    if suffix == ".json":
        content = json.dumps(_json_safe({"summary": summary, "results": results}), ensure_ascii=False,
                             indent=2, allow_nan=False) + "\n"
    else:
        content = render_html(summary, results)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path
