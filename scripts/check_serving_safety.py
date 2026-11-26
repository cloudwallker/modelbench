"""Guard local model serving without importing inference packages."""
from collections.abc import Mapping
from importlib import metadata
import os
import sys
from typing import TextIO


# Exact installed versions from the repository's dependency audit. This is a
# snapshot gate, not a vulnerability database or a claim about other versions.
AUDITED_VERSIONS = {
    'vllm': '0.11.0',
    'torch': '2.8.0',
    'transformers': '4.57.6',
    'ray': '2.48.0',
    'setuptools': '79.0.1',
    'diskcache': '5.6.3',
    'xgrammar': '0.1.25',
}
GUIDE = 'docs/ModelBench_安全检查.md'


def check_serving_safety(
    versions: Mapping[str, str | None] | None = None,
    env: Mapping[str, str] | None = None,
    *,
    stderr: TextIO | None = None,
) -> int:
    """Return 2 to block serving, or 0 to continue with a stated limitation.

    Injected versions/environment support deterministic checks without reading
    installed packages or process environment. Only distribution metadata for
    the seven audited packages is inspected in the command-line entry point.
    """
    output = sys.stderr if stderr is None else stderr
    environment = os.environ if env is None else env
    if versions is None:
        installed = {}
        try:
            for package in AUDITED_VERSIONS:
                try:
                    installed[package] = metadata.version(package)
                except metadata.PackageNotFoundError:
                    installed[package] = None
        except Exception:
            print(f'无法读取 GPU 依赖版本，已阻止启动。请查看 {GUIDE}。', file=output)
            return 2
        versions = installed

    vllm_version = versions.get('vllm')
    if not isinstance(vllm_version, str) or not vllm_version.strip():
        print(f'未安装 vllm 或缺少其版本信息，已阻止启动。请查看 {GUIDE}。', file=output)
        return 2

    matches = []
    for package, audited_version in AUDITED_VERSIONS.items():
        version = versions.get(package)
        if isinstance(version, str) and version.strip().split('+', 1)[0] == audited_version:
            # Print only trusted package names and audited constants.
            matches.append(f'{package}=={audited_version}')
    if matches:
        matched = ', '.join(matches)
        if environment.get('MODELBENCH_ALLOW_LEGACY_GPU') == '1':
            print(f'已显式允许历史复现；仍存在已知风险：{matched}。'
                  f'此选项不会修复漏洞。请查看 {GUIDE}。', file=output)
            return 0
        print(f'检测到已审计的已知风险版本，默认阻止启动：{matched}。'
              '仅需历史复现时可显式设置 MODELBENCH_ALLOW_LEGACY_GPU=1；'
              f'此选项不会修复漏洞。请查看 {GUIDE}。', file=output)
        return 2

    print(f'未命中本次审计的七个版本；这不是安全证明。请查看 {GUIDE}。', file=output)
    return 0


if __name__ == '__main__':
    raise SystemExit(check_serving_safety())
